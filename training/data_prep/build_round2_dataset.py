"""Build a versioned second-round set from reviewed grid-map candidates."""

import hashlib
import json
import shutil
from pathlib import Path

import numpy as np
from PIL import Image


HERE = Path(__file__).resolve().parent
V1 = HERE / "dataset_work" / "fm9g4bv_rescue_v1"
V2 = HERE / "dataset_work" / "fm9g4bv_rescue_v2"
SOURCE = Path.home() / "Desktop" / "\u56fe\u50cf\u8bc6\u522b"
UNMARKED = SOURCE / "\u672a\u6807\u8bb0"
MARKED = SOURCE / "\u6709\u6807\u8bb0"
AUDIT = HERE / "dataset_work" / "round2_annotation_audit.json"
REMOTE_IMAGES = "/root/gpufree-data/fm9g4bv_train/data/rescue_v2/images"
PROMPT = json.loads((V1 / "summary.json").read_text(encoding="utf-8"))["prompt"]


def hash_file(path):
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        while block := stream.read(1024 * 1024):
            digest.update(block)
    return digest.hexdigest()


def group_box(components):
    return [min(item["x0"] for item in components),
            min(item["y0"] for item in components) + 15,
            max(item["x1"] for item in components),
            max(item["y1"] for item in components)]


def normalized(box, width, height):
    x0, y0, x1, y1 = box
    result = [round(100*x0/width), round(100*y0/height),
              round(100*x1/width), round(100*y1/height)]
    if not (0 <= result[0] < result[2] <= 100 and 0 <= result[1] < result[3] <= 100):
        raise ValueError(f"Invalid normalized box: {box} -> {result}")
    return result


def copy_verified(source, target):
    target.parent.mkdir(parents=True, exist_ok=True)
    if target.exists():
        if hash_file(source) != hash_file(target):
            raise RuntimeError(f"Refusing to overwrite differing file: {target}")
    else:
        shutil.copy2(source, target)
    return hash_file(target)


def make_record(record_id, answer):
    return {"id": record_id, "image": f"{REMOTE_IMAGES}/{record_id}.png",
            "conversations": [{"role": "user", "content": PROMPT},
                              {"role": "assistant", "content": json.dumps(answer, ensure_ascii=False, separators=(",", ":"))}]}


def old_records(name, allowed):
    records = json.loads((V1 / name).read_text(encoding="utf-8"))
    return [record for record in records if allowed(record)]


def main():
    audited = json.loads(AUDIT.read_text(encoding="utf-8"))
    selected = []
    excluded_reasons = {}
    for item in audited:
        record_id = item["id"]
        components = item["components"]
        red = components["red"]
        upper = [part for part in components["blue"] if (part["y0"] + part["y1"]) / 2 < 140]
        lower = [part for part in components["blue"] if (part["y0"] + part["y1"]) / 2 >= 140]
        reason = None
        if not red or not upper or not lower:
            reason = "one_or_more_targets_missing"
        else:
            boxes = {"tank": group_box(red), "bunker1": group_box(upper), "bunker2": group_box(lower)}
            tank, bunker1, bunker2 = boxes["tank"], boxes["bunker1"], boxes["bunker2"]
            if not bunker1[1] < tank[1] < bunker2[1]:
                reason = "incorrect_vertical_order"
            elif max(0, bunker1[3] - tank[1], tank[3] - bunker2[1]) > 15:
                reason = "strong_target_overlap"
            else:
                with Image.open(UNMARKED / f"{record_id}.png") as image:
                    source = np.asarray(image.convert("L"))
                features = {}
                for name in ("bunker1", "bunker2"):
                    x0, y0, x1, y1 = boxes[name]
                    crop = source[y0:y1, x0:x1] < 100
                    height, width = crop.shape
                    if width < 65 or height < 65:
                        reason = "bunker_box_too_small"
                        break
                    top = float(crop[:height//3].mean())
                    bottom = float(crop[2*height//3:].mean())
                    left = float(crop[:, :width//3].mean())
                    features[name] = {"top_dark_fraction": round(top, 4),
                                      "bottom_dark_fraction": round(bottom, 4),
                                      "left_dark_fraction": round(left, 4)}
                    if top < 0.12 or bottom < 0.15 or left < 0.15:
                        reason = "bunker_shape_incomplete"
                        break
        if reason:
            excluded_reasons[record_id] = reason
            continue
        with Image.open(UNMARKED / f"{record_id}.png") as image:
            width, height = image.size
        answer = {name: normalized(boxes[name], width, height)
                  for name in ("tank", "bunker1", "bunker2")}
        selected.append({"id": record_id, "boxes_px": boxes, "answer": answer,
                         "shape_checks": features,
                         "overlap_px": max(0, bunker1[3]-tank[1], tank[3]-bunker2[1])})

    if len(selected) != 95:
        raise RuntimeError(f"Expected 95 selected images from fixed audit rules, got {len(selected)}")
    V2.mkdir(parents=True, exist_ok=True)
    splits = {"train": [], "val": [], "test_new": [], "regression_v1": []}
    manifest = []
    old_parts = [
        ("train", old_records("train.json", lambda record: "_dx" not in record["id"])),
        ("val", old_records("val.json", lambda record: True)),
        ("regression_v1", old_records("test.json", lambda record: True)),
    ]
    for split, records in old_parts:
        for record in records:
            record_id = record["id"]
            source = V1 / "images" / f"{record_id}.png"
            image_hash = copy_verified(source, V2 / "images" / f"{record_id}.png")
            answer = json.loads(record["conversations"][1]["content"])
            splits[split].append(make_record(record_id, answer))
            manifest.append({"id": record_id, "split": split, "source": "round1_original",
                             "image_sha256": image_hash, "answer": answer})
    for item in selected:
        number = int(item["id"])
        split = "train" if number <= 446 else "val" if number <= 497 else "test_new"
        source = UNMARKED / f"{item['id']}.png"
        marked = MARKED / f"{item['id']}.png"
        image_hash = copy_verified(source, V2 / "images" / f"{item['id']}.png")
        splits[split].append(make_record(item["id"], item["answer"]))
        manifest.append({**item, "split": split, "source": "color_box_extraction",
                         "image_sha256": image_hash, "marked_sha256": hash_file(marked)})
    counts = {split: len(records) for split, records in splits.items()}
    if counts != {"train": 91, "val": 18, "test_new": 11, "regression_v1": 30}:
        raise RuntimeError(f"Unexpected split counts: {counts}")
    all_ids = [record["id"] for records in splits.values() for record in records]
    if len(all_ids) != len(set(all_ids)):
        raise RuntimeError("Duplicate ID across splits")
    for split, records in splits.items():
        (V2 / f"{split}.json").write_text(json.dumps(records, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    (V2 / "manifest.json").write_text(json.dumps(manifest, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    summary = {"counts": counts, "new_selected": len(selected), "old_originals": 55,
               "new_screened": len(audited), "new_excluded": len(excluded_reasons),
               "exclusion_reasons": excluded_reasons,
               "split_rule": "old v1 originals retain their role; new IDs 296-446 train, 450-497 val, 509-564 test",
               "label_method": "colored rectangle extraction + geometric and object-shape filters; visual spot check only",
               "limitations": "The 95 new images are generated variants with similar backgrounds. Boxes are automatically derived from visual annotations and are not all individually human-reviewed. Old v1 regression images have been evaluated before and are not a fresh test set."}
    (V2 / "summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({"counts": counts, "new_selected": len(selected),
                      "new_excluded": len(excluded_reasons)}, indent=2))


if __name__ == "__main__":
    main()
