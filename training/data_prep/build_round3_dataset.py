"""Build a third-round set from visually reviewed, previously excluded maps.

The old validation and test records keep their roles. The mirror-generated map
used for diagnosis is never copied into this dataset.
"""

import hashlib
import json
import shutil
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageOps

from build_round2_dataset import group_box, normalized


HERE = Path(__file__).resolve().parent
V2 = HERE / "dataset_work" / "fm9g4bv_rescue_v2"
V3 = HERE / "dataset_work" / "fm9g4bv_rescue_v3"
AUDIT = HERE / "dataset_work" / "round2_annotation_audit.json"
SOURCE = Path.home() / "Desktop" / "图像识别"
UNMARKED = SOURCE / "未标记"
MARKED = SOURCE / "有标记"
REMOTE_IMAGES = "/root/gpufree-data/fm9g4bv_train/data/rescue_v3/images"
# These five have complete C shapes after inspection of both marked and raw
# images. Four additional non-colliding candidates failed the shape check.
RECOVERED_IDS = ("0377", "0404", "0412", "0432", "0437")


def sha256(path):
    digest = hashlib.sha256()
    with path.open("rb") as source:
        for chunk in iter(lambda: source.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def verified_copy(source, target):
    target.parent.mkdir(parents=True, exist_ok=True)
    if target.exists():
        if sha256(source) != sha256(target):
            raise RuntimeError(f"Refusing to replace different image: {target}")
    else:
        shutil.copy2(source, target)
    return sha256(target)


def overlap_area(a, b):
    return max(0, min(a[2], b[2]) - max(a[0], b[0])) * max(0, min(a[3], b[3]) - max(a[1], b[1]))


def recovered_record(record, exclusion_reason, prompt):
    red = record["components"]["red"]
    blue = record["components"]["blue"]
    if len(red) != 1 or len(blue) != 2:
        raise ValueError(f"Ambiguous colored target outlines: {record['id']}")
    upper, lower = sorted(blue, key=lambda part: (part["y0"] + part["y1"]) / 2)
    boxes = {
        "tank": group_box(red),
        "bunker1": group_box([upper]),
        "bunker2": group_box([lower]),
    }
    tank, bunker1, bunker2 = (boxes[name] for name in ("tank", "bunker1", "bunker2"))
    centers_y = [(box[1] + box[3]) / 2 for box in (bunker1, tank, bunker2)]
    if not centers_y[0] < centers_y[1] < centers_y[2]:
        raise ValueError(f"Wrong target order: {record['id']}")
    if overlap_area(tank, bunker1) or overlap_area(tank, bunker2):
        raise ValueError(f"Actual box collision: {record['id']}")
    source = UNMARKED / f"{record['id']}.png"
    marked = MARKED / f"{record['id']}.png"
    with Image.open(source) as raw, Image.open(marked) as annotations:
        if raw.size != annotations.size or raw.size != (465, 286):
            raise ValueError(f"Image size mismatch: {record['id']}")
        width, height = raw.size
        grayscale = np.asarray(raw.convert("L"))
    for name in ("bunker1", "bunker2"):
        x0, y0, x1, y1 = boxes[name]
        crop = grayscale[y0:y1, x0:x1] < 100
        crop_h, crop_w = crop.shape
        top = float(crop[:crop_h // 3].mean())
        bottom = float(crop[2 * crop_h // 3:].mean())
        left = float(crop[:, :crop_w // 3].mean())
        if top < 0.12 or bottom < 0.15 or left < 0.15:
            raise ValueError(f"Incomplete C shape in {record['id']} {name}")
    answer = {name: normalized(boxes[name], width, height)
              for name in ("tank", "bunker1", "bunker2")}
    image_hash = verified_copy(source, V3 / "images" / source.name)
    conversation = [{"role": "user", "content": prompt},
                    {"role": "assistant", "content": json.dumps(answer, ensure_ascii=False, separators=(",", ":"))}]
    data = {"id": record["id"], "image": f"{REMOTE_IMAGES}/{source.name}",
            "conversations": conversation}
    provenance = {"id": record["id"], "split": "train", "source": "recovered_round2_exclusion",
                  "previous_exclusion_reason": exclusion_reason, "image_sha256": image_hash,
                  "marked_sha256": sha256(marked), "boxes_px": boxes, "answer": answer}
    return data, provenance


def make_review_sheet(provenance):
    cols, tile_w, tile_h = 3, 480, 310
    rows = (len(provenance) + cols - 1) // cols
    canvas = Image.new("RGB", (cols * tile_w, rows * tile_h), "#eeeeee")
    draw = ImageDraw.Draw(canvas)
    for index, item in enumerate(provenance):
        with Image.open(V3 / "images" / f"{item['id']}.png") as raw:
            source = raw.convert("RGB")
        view = source.copy()
        box_draw = ImageDraw.Draw(view)
        for name, box in item["boxes_px"].items():
            box_draw.rectangle(box, outline="red" if name == "tank" else "blue", width=3)
        thumb = ImageOps.contain(view, (tile_w - 8, tile_h - 25))
        x, y = (index % cols) * tile_w, (index // cols) * tile_h
        canvas.paste(thumb, (x + (tile_w - thumb.width) // 2, y + 24))
        draw.text((x + 5, y + 5), item["id"], fill="black")
    canvas.save(V3 / "recovered_review.png")


def main():
    V3.mkdir(parents=True, exist_ok=True)
    manifest_v2 = json.loads((V2 / "manifest.json").read_text(encoding="utf-8"))
    summary_v2 = json.loads((V2 / "summary.json").read_text(encoding="utf-8"))
    audited = {item["id"]: item for item in json.loads(AUDIT.read_text(encoding="utf-8"))}
    prompt = json.loads((V2 / "train.json").read_text(encoding="utf-8"))[0]["conversations"][0]["content"]
    splits = {}
    for split in ("train", "val", "test_new", "regression_v1"):
        records = json.loads((V2 / f"{split}.json").read_text(encoding="utf-8"))
        for record in records:
            name = Path(record["image"]).name
            verified_copy(V2 / "images" / name, V3 / "images" / name)
            record["image"] = f"{REMOTE_IMAGES}/{name}"
        splits[split] = records
    recovered = []
    for record_id in RECOVERED_IDS:
        if record_id in {item["id"] for item in manifest_v2}:
            raise ValueError(f"Already used in round two: {record_id}")
        reason = summary_v2["exclusion_reasons"].get(record_id)
        if reason not in {"strong_target_overlap", "bunker_box_too_small"}:
            raise ValueError(f"Unexpected previous exclusion: {record_id}: {reason}")
        data, provenance = recovered_record(audited[record_id], reason, prompt)
        splits["train"].append(data)
        recovered.append(provenance)
    manifest = manifest_v2 + recovered
    counts = {split: len(records) for split, records in splits.items()}
    if counts != {"train": 96, "val": 18, "test_new": 11, "regression_v1": 30}:
        raise ValueError(f"Wrong split counts: {counts}")
    if len({item["id"] for item in manifest}) != 155:
        raise ValueError("Duplicate source ID")
    if len({item["image_sha256"] for item in manifest}) != 155:
        raise ValueError("Duplicate image pixels")
    for split, records in splits.items():
        (V3 / f"{split}.json").write_text(json.dumps(records, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    (V3 / "manifest.json").write_text(json.dumps(manifest, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    summary = {"counts": counts, "unique_original_images": len(manifest),
               "recovered_ids": list(RECOVERED_IDS),
               "recovery_rule": "previously excluded left-position images, one tank + two blue boxes, correct center order, zero 2D box collision, complete C-shape pixel check, visual review of contact sheets",
               "excluded_real_map_sha256": "d82f568c19d495f34ac56d11f88d491d68fc4007f2470166817c3ae585dc324f",
               "limitations": "Recovered images are generated variants of the same template; labels come from colored boxes and visual review, not independent real captures. Old held-out sets are unchanged."}
    (V3 / "summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    make_review_sheet(recovered)
    print(json.dumps(summary, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
