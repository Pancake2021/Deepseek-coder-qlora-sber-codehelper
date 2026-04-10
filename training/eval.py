import argparse
import json
import os
from pathlib import Path


def read_jsonl(path: Path) -> list[dict]:
    items = []
    with path.open('r', encoding='utf-8') as f:
        for line in f:
            line = line.strip()
            if line:
                items.append(json.loads(line))
    return items


def token_f1(pred: str, target: str) -> float:
    p = set(pred.lower().split())
    t = set(target.lower().split())
    if not p or not t:
        return 0.0
    common = len(p & t)
    precision = common / len(p)
    recall = common / len(t)
    if precision + recall == 0:
        return 0.0
    return 2 * precision * recall / (precision + recall)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument('--model-path', required=True, help='Path to merged model or adapter dir')
    parser.add_argument('--base-model', default='', help='Base model path/name when model-path is LoRA adapter')
    parser.add_argument('--test-file', default='training/datasets/test.jsonl')
    parser.add_argument('--out-dir', default='training/artifacts/eval')
    parser.add_argument('--max-new-tokens', type=int, default=256)
    parser.add_argument('--use-wandb', action='store_true', default=os.getenv('USE_WANDB', 'true').lower() == 'true')
    parser.add_argument('--wandb-project', default=os.getenv('WANDB_PROJECT', 'audit-code-assistant'))
    parser.add_argument('--wandb-entity', default=os.getenv('WANDB_ENTITY', ''))
    parser.add_argument('--wandb-run-name', default=os.getenv('WANDB_RUN_NAME', ''))
    parser.add_argument('--use-mlflow', action='store_true', default=os.getenv('USE_MLFLOW', 'false').lower() == 'true')
    parser.add_argument('--mlflow-tracking-uri', default=os.getenv('MLFLOW_TRACKING_URI', ''))
    parser.add_argument('--mlflow-experiment-name', default=os.getenv('MLFLOW_EXPERIMENT_NAME', 'audit-code-assistant'))
    parser.add_argument('--mlflow-run-name', default=os.getenv('MLFLOW_RUN_NAME', ''))
    args = parser.parse_args()

    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer

    test_data = read_jsonl(Path(args.test_file))
    if torch.cuda.is_available():
        device = 'cuda'
    elif torch.backends.mps.is_available():
        device = 'mps'
    else:
        device = 'cpu'

    if args.base_model:
        from peft import PeftModel

        tokenizer = AutoTokenizer.from_pretrained(args.base_model, use_fast=True)
        base = AutoModelForCausalLM.from_pretrained(args.base_model, trust_remote_code=True)
        model = PeftModel.from_pretrained(base, args.model_path)
    else:
        tokenizer = AutoTokenizer.from_pretrained(args.model_path, use_fast=True)
        model = AutoModelForCausalLM.from_pretrained(args.model_path, trust_remote_code=True)
    model = model.to(device)

    samples = []
    scores = []
    for item in test_data:
        prompt = (
            '### Instruction\n'
            f"{item['instruction']}\n\n"
            '### Context\n'
            f"{json.dumps(item['context'], ensure_ascii=False)}\n\n"
            '### Response\n'
        )
        inputs = tokenizer(prompt, return_tensors='pt').to(device)
        out = model.generate(**inputs, max_new_tokens=args.max_new_tokens)
        pred = tokenizer.decode(out[0], skip_special_tokens=True)
        pred = pred.split('### Response\n', 1)[-1].strip()
        target = item['target']
        score = token_f1(pred, target)
        scores.append(score)
        samples.append(
            {
                'id': item['id'],
                'mode': item['mode'],
                'instruction': item['instruction'],
                'prediction': pred,
                'target': target,
                'token_f1': score,
            }
        )

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    metrics = {
        'count': len(scores),
        'avg_token_f1': sum(scores) / len(scores) if scores else 0,
    }
    (out_dir / 'metrics.json').write_text(json.dumps(metrics, ensure_ascii=False, indent=2), encoding='utf-8')

    lines = ['# Evaluation Samples', '']
    for sample in samples[:20]:
        lines += [
            f"## {sample['id']} ({sample['mode']})",
            f"Instruction: {sample['instruction']}",
            f"Token F1: {sample['token_f1']:.3f}",
            'Prediction:',
            '```',
            sample['prediction'],
            '```',
            'Target:',
            '```',
            sample['target'],
            '```',
            '',
        ]
    (out_dir / 'samples.md').write_text('\n'.join(lines), encoding='utf-8')

    if args.use_wandb and os.getenv('WANDB_API_KEY'):
        import wandb

        run_name = args.wandb_run_name or f"eval-{Path(args.out_dir).name}"
        run = wandb.init(
            project=args.wandb_project,
            entity=args.wandb_entity or None,
            name=run_name,
            config={
                'model_path': args.model_path,
                'base_model': args.base_model,
                'test_file': args.test_file,
                'max_new_tokens': args.max_new_tokens,
            },
            job_type='eval',
        )
        wandb.log(metrics)
        table = wandb.Table(columns=['id', 'mode', 'instruction', 'token_f1'])
        for sample in samples[:50]:
            table.add_data(sample['id'], sample['mode'], sample['instruction'], sample['token_f1'])
        wandb.log({'eval_samples': table})
        run.finish()
    elif args.use_wandb:
        print('WANDB_API_KEY is not set. Eval metrics saved locally only.')

    if args.use_mlflow:
        import mlflow

        if args.mlflow_tracking_uri:
            mlflow.set_tracking_uri(args.mlflow_tracking_uri)
        mlflow.set_experiment(args.mlflow_experiment_name)
        run_name = args.mlflow_run_name or f"eval-{Path(args.out_dir).name}"
        with mlflow.start_run(run_name=run_name):
            mlflow.log_params(
                {
                    'model_path': args.model_path,
                    'base_model': args.base_model,
                    'test_file': args.test_file,
                    'max_new_tokens': args.max_new_tokens,
                    'device': device,
                }
            )
            mlflow.log_metrics(metrics)
            mlflow.log_artifact(str(out_dir / 'metrics.json'))
            mlflow.log_artifact(str(out_dir / 'samples.md'))

    print(f'Eval artifacts saved to {out_dir}')


if __name__ == '__main__':
    main()
