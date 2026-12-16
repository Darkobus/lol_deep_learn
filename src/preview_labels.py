"""Podgląd losowych obrazów z naniesionymi bboxami (sanity check labelek YOLO).

Klasy 3-class:
  0 = minion_allied  (niebieski)
  1 = minion_enemy   (czerwony)
  2 = champion       (żółty)

Sterowanie w oknie: dowolny klawisz = następny obraz, q = wyjście.
"""
import argparse
import logging
import random
from pathlib import Path

import cv2

COLORS = {
    0: (255, 200, 0),    # minion_allied  -> niebieski (BGR)
    1: (0, 0, 255),      # minion_enemy   -> czerwony
    2: (0, 255, 255),    # champion       -> żółty
}
NAMES = {0: "minion_allied", 1: "minion_enemy", 2: "champion"}

logger = logging.getLogger(__name__)


def draw_labels(image_path: Path, label_path: Path):
    img = cv2.imread(str(image_path))
    if img is None:
        return None
    h, w = img.shape[:2]

    if label_path.exists():
        for line in label_path.read_text().strip().splitlines():
            parts = line.split()
            if len(parts) < 5:
                continue
            cls = int(parts[0])
            cx, cy, bw, bh = map(float, parts[1:5])
            x1 = int((cx - bw / 2) * w)
            y1 = int((cy - bh / 2) * h)
            x2 = int((cx + bw / 2) * w)
            y2 = int((cy + bh / 2) * h)
            color = COLORS.get(cls, (255, 255, 255))
            cv2.rectangle(img, (x1, y1), (x2, y2), color, 2)
            cv2.putText(img, NAMES.get(cls, str(cls)), (x1, y1 - 5),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.5, color, 1)
    return img


def preview(images_dir: Path, labels_dir: Path, n: int = 20) -> None:
    image_files = list(images_dir.glob("*.jpg")) + list(images_dir.glob("*.png"))
    if not image_files:
        logger.warning("Brak obrazów w %s", images_dir)
        return
    sample = random.sample(image_files, min(n, len(image_files)))
    logger.info("Pokazuję %d obrazów z %s", len(sample), images_dir)

    for img_path in sample:
        label_path = labels_dir / (img_path.stem + ".txt")
        img = draw_labels(img_path, label_path)
        if img is None:
            continue
        cv2.imshow("Preview (klawisz=nast, q=wyjdz)", cv2.resize(img, (1280, 720)))
        if cv2.waitKey(0) == ord("q"):
            break

    cv2.destroyAllWindows()


def main():
    PROJECT_ROOT = Path(__file__).resolve().parents[1]
    default_images = PROJECT_ROOT / "lol" / "data" / "data_practice" / "images"
    default_labels = PROJECT_ROOT / "lol" / "data" / "data_practice" / "labels"

    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--images", type=Path, default=default_images)
    p.add_argument("--labels", type=Path, default=default_labels)
    p.add_argument("-n", type=int, default=20, help="Liczba próbek do pokazania")
    args = p.parse_args()

    preview(args.images, args.labels, args.n)


if __name__ == "__main__":
    from log_setup import setup_logging
    setup_logging()
    main()
