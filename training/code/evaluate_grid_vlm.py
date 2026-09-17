"""Run the same held-out grid-map prompts on base or LoRA model."""

import argparse
import json
import re
import time
from pathlib import Path

import torch
from PIL import Image
from transformers import AutoModel, AutoTokenizer


def parse_boxes(text):
    match = re.search(r"\{[\s\S]*?\}", text)
    if not match:
        return None
    try:
        data = json.loads(match.group(0))
    except json.JSONDecodeError:
        return None
    parsed = {}
    for name in ("tank", "bunker1", "bunker2"):
        box = data.get(name)
        if not isinstance(box, list) or len(box) != 4:
            return None
        if not all(isinstance(x, (int, float)) and 0 <= x <= 100 for x in box):
            return None
        if not (box[0] < box[2] and box[1] < box[3]):
            return None
        parsed[name] = box
    return parsed


def iou(a, b):
    x0, y0 = max(a[0], b[0]), max(a[1], b[1])
    x1, y1 = min(a[2], b[2]), min(a[3], b[3])
    intersection = max(0, x1 - x0) * max(0, y1 - y0)
    area_a = (a[2] - a[0]) * (a[3] - a[1])
    area_b = (b[2] - b[0]) * (b[3] - b[1])
    return intersection / (area_a + area_b - intersection) if area_a + area_b > intersection else 0.0


def center_error(a, b):
    ax, ay = (a[0]+a[2])/2, (a[1]+a[3])/2
    bx, by = (b[0]+b[2])/2, (b[1]+b[3])/2
    return ((ax-bx)**2 + (ay-by)**2)**0.5


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", required=True)
    parser.add_argument("--adapter")
    parser.add_argument("--data", required=True)
    parser.add_argument("--output", required=True)
    parser.add_argument("--limit", type=int, default=0)
    args = parser.parse_args()
    records = json.loads(Path(args.data).read_text(encoding="utf-8"))
    if args.limit:
        records = records[:args.limit]
    tokenizer = AutoTokenizer.from_pretrained(args.model, trust_remote_code=True)
    model = AutoModel.from_pretrained(args.model, trust_remote_code=True,
                                      attn_implementation="sdpa", torch_dtype=torch.bfloat16)
    if args.adapter:
        from peft import PeftModel
        model = PeftModel.from_pretrained(model, args.adapter)
    model = model.eval().cuda()
    predictions = []
    for i, record in enumerate(records, 1):
        prompt = record["conversations"][0]["content"].replace("<image>\n", "", 1)
        expected = json.loads(record["conversations"][1]["content"])
        with Image.open(record["image"]) as raw:
            image = raw.convert("RGB")
            start = time.monotonic()
            with torch.inference_mode():
                reply = model.chat(image=None, msgs=[{"role": "user", "content": [image, prompt]}],
                                   tokenizer=tokenizer, sampling=False)
            duration = round(time.monotonic() - start, 2)
        actual = parse_boxes(str(reply))
        scores = {name: {"iou": round(iou(actual[name], expected[name]), 4),
                         "center_error_percent_points": round(center_error(actual[name], expected[name]), 2)}
                  for name in expected} if actual else None
        predictions.append({"id": record["id"], "expected": expected, "reply": str(reply),
                            "parsed": actual, "scores": scores, "seconds": duration})
        print(f"{i}/{len(records)} {record['id']} parsed={actual is not None} {duration}s", flush=True)
    output = Path(args.output)
    output.parent.mkdir(parents=True, exist_ok=True)
    output.with_suffix(".jsonl").write_text("\n".join(json.dumps(x, ensure_ascii=False) for x in predictions) + "\n", encoding="utf-8")
    parsed = [x for x in predictions if x["scores"]]
    metrics = {"model": args.model, "adapter": args.adapter, "data": args.data,
               "count": len(predictions), "parse_count": len(parsed),
               "parse_rate": len(parsed) / len(predictions),
               "mean_iou_all": sum(s["iou"] for x in parsed for s in x["scores"].values()) / (3 * len(predictions)),
               "mean_iou_parsed": (sum(s["iou"] for x in parsed for s in x["scores"].values()) / (3 * len(parsed)) if parsed else None),
               "mean_center_error_percent_points_parsed": (sum(s["center_error_percent_points"] for x in parsed for s in x["scores"].values()) / (3 * len(parsed)) if parsed else None),
               "mean_seconds": sum(x["seconds"] for x in predictions) / len(predictions)}
    output.write_text(json.dumps(metrics, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(metrics, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
