"""Run the rescue-grid FM9G4B-V adapter on one unmarked image."""

import argparse
import json
from pathlib import Path

import torch
from PIL import Image
from peft import PeftModel
from transformers import AutoModel, AutoTokenizer


HERE = Path(__file__).resolve().parent


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--base", required=True, help="Directory containing the same FM9G4B-V base model")
    parser.add_argument("--image", required=True, help="Path to an unmarked grid image")
    parser.add_argument("--adapter", default=str(HERE / "adapter"))
    args = parser.parse_args()

    if not torch.cuda.is_available():
        raise RuntimeError("CUDA GPU is required")
    prompt = json.loads((HERE / "evaluation" / "dataset_summary.json").read_text(encoding="utf-8"))["prompt"]
    prompt = prompt.replace("<image>\n", "", 1)
    tokenizer = AutoTokenizer.from_pretrained(args.base, trust_remote_code=True)
    model = AutoModel.from_pretrained(
        args.base, trust_remote_code=True, attn_implementation="sdpa", torch_dtype=torch.bfloat16
    )
    model = PeftModel.from_pretrained(model, args.adapter).eval().cuda()
    with Image.open(args.image) as source:
        image = source.convert("RGB")
        with torch.inference_mode():
            response = model.chat(
                image=None,
                msgs=[{"role": "user", "content": [image, prompt]}],
                tokenizer=tokenizer,
                sampling=False,
            )
    print(response)


if __name__ == "__main__":
    main()
