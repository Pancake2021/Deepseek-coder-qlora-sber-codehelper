import argparse
import json
import os
from pathlib import Path

from datasets import Dataset


def read_jsonl(path: Path) -> list[dict]:
    items = []
    with path.open('r', encoding='utf-8') as f:
        for line in f:
            line = line.strip()
            if line:
                items.append(json.loads(line))
    return items


def format_sample(sample: dict) -> str:
    return (
        '### Instruction\n'
        f"{sample['instruction']}\n\n"
        '### Context\n'
        f"{json.dumps(sample['context'], ensure_ascii=False)}\n\n"
        '### Response\n'
        f"{sample['target']}"
    )


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument('--base-model', default=os.getenv('TRAIN_BASE_MODEL', 'deepseek-ai/deepseek-coder-1.3b-instruct'))
    parser.add_argument('--train-file', default=os.getenv('TRAIN_DATA_DIR', 'training/datasets') + '/train.jsonl')
    parser.add_argument('--val-file', default=os.getenv('TRAIN_DATA_DIR', 'training/datasets') + '/val.jsonl')
    parser.add_argument('--output-dir', default=os.getenv('TRAIN_OUTPUT_DIR', 'training/artifacts'))
    parser.add_argument('--num-epochs', type=float, default=float(os.getenv('NUM_EPOCHS', '1')))
    parser.add_argument('--batch-size', type=int, default=int(os.getenv('TRAIN_BATCH_SIZE', '2')))
    parser.add_argument('--grad-accum', type=int, default=int(os.getenv('GRAD_ACCUM_STEPS', '8')))
    parser.add_argument('--learning-rate', type=float, default=float(os.getenv('LEARNING_RATE', '2e-4')))
    parser.add_argument('--max-seq-len', type=int, default=int(os.getenv('MAX_SEQ_LEN', '1024')))
    parser.add_argument('--eval-steps', type=int, default=int(os.getenv('EVAL_STEPS', '50')))
    parser.add_argument('--save-steps', type=int, default=int(os.getenv('SAVE_STEPS', '50')))
    parser.add_argument('--lora-r', type=int, default=int(os.getenv('LORA_R', '16')))
    parser.add_argument('--lora-alpha', type=int, default=int(os.getenv('LORA_ALPHA', '32')))
    parser.add_argument('--lora-dropout', type=float, default=float(os.getenv('LORA_DROPOUT', '0.05')))
    parser.add_argument('--load-in-4bit', action='store_true', default=os.getenv('LOAD_IN_4BIT', 'true').lower() == 'true')
    parser.add_argument('--target-modules', default='', help='Comma-separated LoRA target modules. Empty -> auto-detect.')
    parser.add_argument('--device', default='auto', choices=['auto', 'cpu', 'cuda', 'mps'])
    parser.add_argument('--use-wandb', action='store_true', default=os.getenv('USE_WANDB', 'true').lower() == 'true')
    parser.add_argument('--wandb-project', default=os.getenv('WANDB_PROJECT', 'audit-code-assistant'))
    parser.add_argument('--wandb-entity', default=os.getenv('WANDB_ENTITY', ''))
    parser.add_argument('--wandb-run-name', default=os.getenv('WANDB_RUN_NAME', ''))
    parser.add_argument('--wandb-tags', default=os.getenv('WANDB_TAGS', 'qlora,synthetic'))
    parser.add_argument('--use-mlflow', action='store_true', default=os.getenv('USE_MLFLOW', 'false').lower() == 'true')
    parser.add_argument('--mlflow-tracking-uri', default=os.getenv('MLFLOW_TRACKING_URI', ''))
    parser.add_argument('--mlflow-experiment-name', default=os.getenv('MLFLOW_EXPERIMENT_NAME', 'audit-code-assistant'))
    parser.add_argument('--mlflow-run-name', default=os.getenv('MLFLOW_RUN_NAME', ''))
    args = parser.parse_args()

    import torch
    from peft import LoraConfig, get_peft_model, prepare_model_for_kbit_training
    from transformers import (
        AutoModelForCausalLM,
        AutoTokenizer,
        DataCollatorForLanguageModeling,
        Trainer,
        TrainingArguments,
    )

    train_samples = [dict(text=format_sample(x)) for x in read_jsonl(Path(args.train_file))]
    val_samples = [dict(text=format_sample(x)) for x in read_jsonl(Path(args.val_file))]

    tokenizer = AutoTokenizer.from_pretrained(args.base_model, use_fast=True)
    tokenizer.pad_token = tokenizer.eos_token

    if args.device == 'auto':
        if torch.cuda.is_available():
            device = 'cuda'
        elif torch.backends.mps.is_available():
            device = 'mps'
        else:
            device = 'cpu'
    else:
        device = args.device

    quantization_config = None
    use_kbit = args.load_in_4bit and device == 'cuda'
    if use_kbit:
        from transformers import BitsAndBytesConfig

        quantization_config = BitsAndBytesConfig(
            load_in_4bit=True,
            bnb_4bit_compute_dtype=torch.float16,
            bnb_4bit_quant_type='nf4',
            bnb_4bit_use_double_quant=True,
        )

    model = AutoModelForCausalLM.from_pretrained(
        args.base_model,
        device_map='auto' if device == 'cuda' else None,
        quantization_config=quantization_config,
        trust_remote_code=True,
    )
    if not use_kbit and device in {'cpu', 'mps'}:
        model = model.to(device)
    if use_kbit:
        model = prepare_model_for_kbit_training(model)

    if args.target_modules.strip():
        target_modules = [x.strip() for x in args.target_modules.split(',') if x.strip()]
    else:
        known = ['q_proj', 'k_proj', 'v_proj', 'o_proj', 'c_attn', 'c_proj', 'query_key_value', 'dense']
        seen = set()
        for name, _ in model.named_modules():
            leaf = name.split('.')[-1]
            if leaf in known:
                seen.add(leaf)
        target_modules = sorted(seen) or ['c_attn', 'c_proj']

    lora_cfg = LoraConfig(
        r=args.lora_r,
        lora_alpha=args.lora_alpha,
        lora_dropout=args.lora_dropout,
        target_modules=target_modules,
        task_type='CAUSAL_LM',
    )
    model = get_peft_model(model, lora_cfg)

    def tokenize_fn(batch: dict) -> dict:
        return tokenizer(batch['text'], truncation=True, max_length=args.max_seq_len)

    train_ds = Dataset.from_list(train_samples).map(tokenize_fn, batched=True, remove_columns=['text'])
    val_ds = Dataset.from_list(val_samples).map(tokenize_fn, batched=True, remove_columns=['text'])

    report_to: list[str] = []
    run_name = None
    if args.use_wandb:
        if os.getenv('WANDB_API_KEY'):
            report_to.append('wandb')
            run_name = args.wandb_run_name or f"train-{Path(args.output_dir).name}"
            if args.wandb_project:
                os.environ['WANDB_PROJECT'] = args.wandb_project
            if args.wandb_entity:
                os.environ['WANDB_ENTITY'] = args.wandb_entity
            os.environ.setdefault('WANDB_TAGS', args.wandb_tags)
        else:
            print('WANDB_API_KEY is not set. Continue without wandb logging.')
    if args.use_mlflow:
        report_to.append('mlflow')
        if args.mlflow_tracking_uri:
            os.environ['MLFLOW_TRACKING_URI'] = args.mlflow_tracking_uri
        if args.mlflow_experiment_name:
            os.environ['MLFLOW_EXPERIMENT_NAME'] = args.mlflow_experiment_name
        if not run_name:
            run_name = args.mlflow_run_name or f"train-{Path(args.output_dir).name}"
        os.environ['MLFLOW_RUN_NAME'] = run_name

    training_args = TrainingArguments(
        output_dir=args.output_dir,
        per_device_train_batch_size=args.batch_size,
        per_device_eval_batch_size=args.batch_size,
        gradient_accumulation_steps=args.grad_accum,
        learning_rate=args.learning_rate,
        num_train_epochs=args.num_epochs,
        logging_steps=10,
        evaluation_strategy='steps',
        eval_steps=args.eval_steps,
        save_steps=args.save_steps,
        save_total_limit=2,
        bf16=False,
        fp16=device == 'cuda',
        report_to=report_to or 'none',
        run_name=run_name,
    )

    trainer = Trainer(
        model=model,
        args=training_args,
        train_dataset=train_ds,
        eval_dataset=val_ds,
        data_collator=DataCollatorForLanguageModeling(tokenizer=tokenizer, mlm=False),
    )

    output_dir = Path(args.output_dir)
    checkpoints = list(output_dir.glob('checkpoint-*')) if output_dir.exists() else []
    trainer.train(resume_from_checkpoint=True if checkpoints else None)
    model.save_pretrained(args.output_dir)
    tokenizer.save_pretrained(args.output_dir)
    print(f'Adapter checkpoint saved to {args.output_dir}')


if __name__ == '__main__':
    main()
