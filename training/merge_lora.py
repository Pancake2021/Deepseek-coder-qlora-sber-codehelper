import argparse
from pathlib import Path


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument('--base-model', required=True)
    parser.add_argument('--adapter-path', required=True)
    parser.add_argument('--output-path', required=True)
    args = parser.parse_args()

    from peft import PeftModel
    from transformers import AutoModelForCausalLM, AutoTokenizer

    model = AutoModelForCausalLM.from_pretrained(args.base_model, device_map='auto', trust_remote_code=True)
    model = PeftModel.from_pretrained(model, args.adapter_path)
    merged = model.merge_and_unload()

    out = Path(args.output_path)
    out.mkdir(parents=True, exist_ok=True)
    merged.save_pretrained(out)
    AutoTokenizer.from_pretrained(args.base_model, use_fast=True).save_pretrained(out)
    print(f'Merged checkpoint saved to {out}')


if __name__ == '__main__':
    main()
