"""Extract six random minion boxes from the 2-class backup and save crops to
`src/debug_crops/` for a quick visual check of allied/enemy classification.
"""
import random
from pathlib import Path

import cv2

PROJECT_ROOT = Path(__file__).resolve().parents[1]
DATA = PROJECT_ROOT / "lol" / "data" / "data"
OUT = Path(__file__).resolve().parent / "debug_crops"
OUT.mkdir(exist_ok=True)

random.seed(42)

candidates = []
for split in ("train", "val"):
    backup = DATA / split / "labels.backup_2class"
    images = DATA / split / "images"
    for label_path in backup.glob("*.txt"):
        for line in label_path.read_text().splitlines():
            parts = line.split()
            if parts and parts[0] == "0":
                image_path = None
                for ext in (".jpg", ".png"):
                    candidate = images / (label_path.stem + ext)
                    if candidate.exists():
                        image_path = candidate
                        break
                if image_path:
                    candidates.append((image_path, [float(value) for value in parts[1:5]]))

print(f"Found {len(candidates)} minion boxes in the backups")

sample = random.sample(candidates, min(6, len(candidates)))
for index, (image_path, (cx, cy, width, height)) in enumerate(sample):
    image = cv2.imread(str(image_path))
    image_height, image_width = image.shape[:2]
    x1 = int((cx - width / 2) * image_width)
    y1 = int((cy - height / 2) * image_height)
    x2 = int((cx + width / 2) * image_width)
    y2 = int((cy + height / 2) * image_height)
    crop = image[max(0, y1):min(image_height, y2), max(0, x1):min(image_width, x2)]
    if crop.size == 0:
        continue
    # Enlarge each crop 4x for easier inspection.
    crop_large = cv2.resize(crop, (crop.shape[1] * 4, crop.shape[0] * 4), interpolation=cv2.INTER_NEAREST)
    # Mark the top 25%, where the health bar is usually located.
    health_bar_y = int(crop_large.shape[0] * 0.25)
    cv2.line(crop_large, (0, health_bar_y), (crop_large.shape[1], health_bar_y), (0, 255, 255), 1)
    output_path = OUT / f"sample_{index}_{image_path.stem[:20]}.png"
    cv2.imwrite(str(output_path), crop_large)
    print(f"{output_path.name}  shape={crop.shape}")

print(f"\nDone: {OUT}")
