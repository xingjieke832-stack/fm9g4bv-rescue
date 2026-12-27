"""Draw the two saved model outputs over the unmodified competition map."""

import json
from pathlib import Path

from PIL import Image, ImageDraw, ImageFont


HERE = Path(__file__).resolve().parent
SOURCE = HERE / "new_best.pgm"
PREDICTIONS = {
    "round1": HERE / "new_best_round1_prediction.json",
    "round2": HERE / "new_best_prediction.json",
    "round3_baseline": HERE / "round3_baseline_prediction.json",
    "round3_geometry": HERE / "round3_geometry_prediction.json",
    "round3_stepwise": HERE / "round3_stepwise_prediction.json",
}
COLORS = {"tank": "#e31a1c", "bunker1": "#1558d6", "bunker2": "#1558d6"}


def main():
    for round_name, prediction_path in PREDICTIONS.items():
        if not prediction_path.is_file():
            continue
        prediction = json.loads(prediction_path.read_text(encoding="utf-8"))
        if prediction.get("boxes") is None:
            print(f"Skipped invalid box output: {round_name}")
            continue
        with Image.open(SOURCE) as raw:
            canvas = raw.convert("RGB")
        width, height = canvas.size
        draw = ImageDraw.Draw(canvas)
        for name, box in prediction["boxes"].items():
            xyxy = [
                round(box[0] * width / 100),
                round(box[1] * height / 100),
                round(box[2] * width / 100),
                round(box[3] * height / 100),
            ]
            color = COLORS[name]
            draw.rectangle(xyxy, outline=color, width=4)
            label_y = max(0, xyxy[1] - 24)
            draw.text((xyxy[0], label_y), name, fill=color)
        output = HERE / f"{round_name}_overlay.png"
        canvas.save(output)
        print(output)


if __name__ == "__main__":
    main()
