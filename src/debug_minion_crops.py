"""Wyciąga 6 losowych minion-bboxów (z backupu 2-class) i zapisuje cropy do
src/debug_crops/ z naniesionym HP-bar regionem (top ~25% bboxa).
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
    for lbl in backup.glob("*.txt"):
        for line in lbl.read_text().splitlines():
            parts = line.split()
            if parts and parts[0] == "0":
                img_path = None
                for ext in (".jpg", ".png"):
                    cand = images / (lbl.stem + ext)
                    if cand.exists():
                        img_path = cand
                        break
                if img_path:
                    candidates.append((img_path, [float(p) for p in parts[1:5]]))

print(f"Znaleziono {len(candidates)} minion-bboxów w backupach")

sample = random.sample(candidates, min(6, len(candidates)))
for i, (img_path, (cx, cy, w, h)) in enumerate(sample):
    img = cv2.imread(str(img_path))
    ih, iw = img.shape[:2]
    x1 = int((cx - w / 2) * iw)
    y1 = int((cy - h / 2) * ih)
    x2 = int((cx + w / 2) * iw)
    y2 = int((cy + h / 2) * ih)
    crop = img[max(0, y1):min(ih, y2), max(0, x1):min(iw, x2)]
    if crop.size == 0:
        continue
    # Większy crop x4 dla podglądu
    crop_big = cv2.resize(crop, (crop.shape[1] * 4, crop.shape[0] * 4), interpolation=cv2.INTER_NEAREST)
    # Zaznacz top 25% (typowa lokalizacja HP bara)
    hp_y = int(crop_big.shape[0] * 0.25)
    cv2.line(crop_big, (0, hp_y), (crop_big.shape[1], hp_y), (0, 255, 255), 1)
    out_path = OUT / f"sample_{i}_{img_path.stem[:20]}.png"
    cv2.imwrite(str(out_path), crop_big)
    print(f"{out_path.name}  shape={crop.shape}")

print(f"\nGotowe: {OUT}")
