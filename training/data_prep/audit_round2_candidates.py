"""Read colored annotation rectangles to identify round-two candidates.

This is an audit, not a claim that automatically extracted labels are reviewed.
"""

import json
from collections import Counter
from pathlib import Path

import numpy as np
from PIL import Image


SOURCE = Path.home() / "Desktop" / "\u56fe\u50cf\u8bc6\u522b"
UNMARKED = SOURCE / "\u672a\u6807\u8bb0"
MARKED = SOURCE / "\u6709\u6807\u8bb0"
OUTPUT = Path(__file__).resolve().parent / "dataset_work" / "round2_annotation_audit.json"


def longest_run(row):
    padded = np.pad(row.astype(np.int8), (1, 1))
    changes = np.diff(padded)
    starts = np.flatnonzero(changes == 1)
    ends = np.flatnonzero(changes == -1)
    if not len(starts):
        return None
    index = int(np.argmax(ends - starts))
    return int(starts[index]), int(ends[index]), int(ends[index] - starts[index])


def line_groups(mask, min_width):
    rows = []
    for y in range(mask.shape[0]):
        run = longest_run(mask[y])
        if run and run[2] >= min_width:
            rows.append((y, *run))
    groups = []
    for row in rows:
        if not groups or row[0] > groups[-1][-1][0] + 1:
            groups.append([])
        groups[-1].append(row)
    return [
        {"y0": group[0][0], "y1": group[-1][0] + 1,
         "x0": best[1], "x1": best[2], "width": best[3]}
        for group in groups
        for best in [max(group, key=lambda row: row[3])]
    ]


def pair_lines(top, bottom):
    height = bottom["y1"] - top["y0"]
    if not 24 <= height <= 145:
        return None
    if abs(top["x0"] - bottom["x0"]) > 10 or abs(top["x1"] - bottom["x1"]) > 10:
        return None
    return [round((top["x0"] + bottom["x0"]) / 2), top["y0"],
            round((top["x1"] + bottom["x1"]) / 2), bottom["y1"]]


def components(mask):
    height, width = mask.shape
    visited = np.zeros_like(mask, dtype=np.bool_)
    found = []
    for initial_y, initial_x in np.argwhere(mask):
        if visited[initial_y, initial_x]:
            continue
        stack = [(int(initial_y), int(initial_x))]
        visited[initial_y, initial_x] = True
        x0 = x1 = int(initial_x)
        y0 = y1 = int(initial_y)
        count = 0
        while stack:
            y, x = stack.pop()
            count += 1
            x0, x1 = min(x0, x), max(x1, x)
            y0, y1 = min(y0, y), max(y1, y)
            for ny, nx in ((y-1, x), (y+1, x), (y, x-1), (y, x+1)):
                if 0 <= ny < height and 0 <= nx < width and mask[ny, nx] and not visited[ny, nx]:
                    visited[ny, nx] = True
                    stack.append((ny, nx))
        if count >= 50:
            found.append({"x0": x0, "y0": y0, "x1": x1 + 1, "y1": y1 + 1, "pixels": count})
    return sorted(found, key=lambda component: component["pixels"], reverse=True)


def audit(number):
    name = f"{number:04d}.png"
    original_path = UNMARKED / name
    marked_path = MARKED / name
    result = {"id": f"{number:04d}", "unmarked": str(original_path),
              "marked": str(marked_path), "status": "excluded"}
    if not original_path.is_file() or not marked_path.is_file():
        result["reason"] = "missing_pair"
        return result
    with Image.open(original_path) as original, Image.open(marked_path) as marked:
        if original.size != (465, 286) or marked.size != original.size:
            result["reason"] = "wrong_size"
            return result
        source = np.asarray(original.convert("RGB"), dtype=np.int16)
        annotated = np.asarray(marked.convert("RGB"), dtype=np.int16)
    if (source.max(axis=2) - source.min(axis=2) > 40).sum() > 100:
        result["reason"] = "source_not_monochrome"
        return result
    red = ((annotated[:, :, 0] > 130) &
           (annotated[:, :, 0] > 1.6 * annotated[:, :, 1]) &
           (annotated[:, :, 0] > 1.5 * annotated[:, :, 2]))
    blue = ((annotated[:, :, 2] > 130) &
            (annotated[:, :, 2] > 1.6 * annotated[:, :, 0]) &
            (annotated[:, :, 2] > 1.2 * annotated[:, :, 1]))
    red_lines = line_groups(red, 55)
    blue_lines = line_groups(blue, 75)
    result["line_groups"] = {"red": red_lines, "blue": blue_lines}
    result["components"] = {"red": components(red), "blue": components(blue)}
    if len(red_lines) != 2 or len(blue_lines) != 4:
        result["reason"] = "missing_or_ambiguous_boxes"
        return result
    tank = pair_lines(*red_lines)
    upper = pair_lines(*blue_lines[:2])
    lower = pair_lines(*blue_lines[2:])
    if not tank or not upper or not lower:
        result["reason"] = "broken_rectangle"
        return result
    boxes = {"tank": tank, "bunker1": upper, "bunker2": lower}
    result["boxes"] = boxes
    if not (upper[3] + 2 <= tank[1] and tank[3] + 2 <= lower[1]):
        result["reason"] = "overlap_or_wrong_vertical_order"
        return result
    if any(box[0] < 180 or box[2] > 450 for box in boxes.values()):
        result["reason"] = "object_outside_expected_area"
        return result
    for box in boxes.values():
        x0, y0, x1, y1 = box
        dark_fraction = float((source[y0+3:y1-3, x0+3:x1-3].mean(axis=2) < 100).mean())
        if not 0.04 <= dark_fraction <= 0.65:
            result["reason"] = "object_visibility_uncertain"
            return result
    result["status"] = "candidate"
    result["reason"] = "all_automatic_checks_passed_pending_visual_review"
    return result


def main():
    records = [audit(number) for number in range(296, 571)]
    OUTPUT.parent.mkdir(parents=True, exist_ok=True)
    OUTPUT.write_text(json.dumps(records, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(Counter(record["reason"] for record in records))
    print("candidates", sum(record["status"] == "candidate" for record in records))
    print("candidate IDs", [record["id"] for record in records if record["status"] == "candidate"])


if __name__ == "__main__":
    main()
