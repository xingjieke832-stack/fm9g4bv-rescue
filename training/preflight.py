"""Validate the FM9G4B-V single-GPU LoRA training inputs before loading the model."""

import argparse
import json
import shutil
from pathlib import Path

import torch
from PIL import Image


def validate_dataset(path: Path, name: str) -> tuple[int, set[str]]:
    if not path.is_file():
        raise ValueError(f"{name} JSON does not exist: {path}")
    with path.open("r", encoding="utf-8") as stream:
        records = json.load(stream)
    if not isinstance(records, list) or not records:
        raise ValueError(f"{name} must be a nonempty JSON array")

    image_paths: set[str] = set()
    record_ids: set[str] = set()
    for index, record in enumerate(records):
        prefix = f"{name}[{index}]"
        if not isinstance(record, dict):
            raise ValueError(f"{prefix} must be an object")
        record_id = str(record.get("id", ""))
        if not record_id or record_id in record_ids:
            raise ValueError(f"{prefix} has a missing or duplicate id: {record_id!r}")
        record_ids.add(record_id)

        images = record.get("image")
        if isinstance(images, str):
            image_map = {"<image>": images}
        elif isinstance(images, dict) and images:
            image_map = images
        else:
            raise ValueError(f"{prefix}.image must be a path or nonempty image map")
        messages = record.get("conversations")
        if not isinstance(messages, list) or len(messages) < 2:
            raise ValueError(f"{prefix}.conversations must have user and assistant messages")
        if not isinstance(messages[0], dict) or messages[0].get("role") != "user" or not any(
            isinstance(message, dict) and message.get("role") == "assistant"
            for message in messages
        ):
            raise ValueError(f"{prefix} needs a user message followed by an assistant answer")
        all_content = "\n".join(
            message.get("content", "") if isinstance(message, dict) else ""
            for message in messages
        )
        for message in messages:
            if not isinstance(message, dict) or message.get("role") not in {"user", "assistant"}:
                raise ValueError(f"{prefix} has an invalid conversation role")
            if not isinstance(message.get("content"), str) or not message["content"].strip():
                raise ValueError(f"{prefix} has an empty message")
        for token, raw_path in image_map.items():
            if not isinstance(token, str) or token not in all_content:
                raise ValueError(f"{prefix} is missing image token {token!r} in its conversation")
            if not isinstance(raw_path, str) or not Path(raw_path).is_absolute():
                raise ValueError(f"{prefix} image path must be absolute: {raw_path!r}")
            image_path = Path(raw_path)
            if not image_path.is_file():
                raise ValueError(f"{prefix} image does not exist: {image_path}")
            with Image.open(image_path) as image:
                image.verify()
            image_paths.add(str(image_path.resolve()))
    print(f"{name}: {len(records)} records, {len(image_paths)} images OK")
    return len(records), image_paths


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", type=Path, required=True)
    parser.add_argument("--train", type=Path, required=True)
    parser.add_argument("--val", type=Path, required=True)
    parser.add_argument("--workdir", type=Path, required=True)
    args = parser.parse_args()

    if not args.model.is_dir():
        raise ValueError(f"Model directory does not exist: {args.model}")
    if not (args.model / "config.json").is_file() or not any(
        next(args.model.glob(pattern), None)
        for pattern in ("pytorch_model*.bin", "model*.safetensors")
    ):
        raise ValueError(f"Model config or weight file is missing in {args.model}")
    if not torch.cuda.is_available() or not torch.cuda.is_bf16_supported():
        raise RuntimeError("A CUDA GPU with BF16 support is required")
    total_gb = torch.cuda.get_device_properties(0).total_memory / (1024**3)
    free_gb = torch.cuda.mem_get_info()[0] / (1024**3)
    if free_gb < 20:
        raise RuntimeError(f"Only {free_gb:.1f} GiB of GPU memory is free; need at least 20 GiB")
    disk_gb = shutil.disk_usage(args.workdir).free / (1024**3)
    if disk_gb < 8:
        raise RuntimeError(f"Only {disk_gb:.1f} GiB of data-disk space is free; need at least 8 GiB")
    if args.train.resolve() == args.val.resolve():
        raise ValueError("Training and validation JSON must be different files")
    train_count, train_images = validate_dataset(args.train, "train")
    val_count, val_images = validate_dataset(args.val, "val")
    overlap = train_images & val_images
    if overlap:
        raise ValueError(f"Training and validation share {len(overlap)} image(s); split the data first")
    print(f"GPU: {torch.cuda.get_device_name(0)}, {total_gb:.1f} GiB total, {free_gb:.1f} GiB free")
    print(f"Data disk: {disk_gb:.1f} GiB free")
    print(f"Ready: {train_count} train and {val_count} validation records")


if __name__ == "__main__":
    main()
