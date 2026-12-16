"""Migracja labelek z taxonomii 2-class (minion, champion) na 3-class
(minion_allied, minion_enemy, champion).

Mapowanie:
  stary 0 (minion)   -> nowy 0 (allied) lub 1 (enemy) na podstawie heurystyki HSV
  stary 1 (champion) -> nowy 2 (champion)

Blue health bars and outlines indicate allied minions; red indicates enemy minions.
Backups of the original labels are stored in `labels.backup_2class/` next to each split.
"""
import logging
import shutil
from pathlib import Path

import cv2
import numpy as np

logger = logging.getLogger(__name__)


def classify_minion_team(image_bgr, cx, cy, w, h) -> int:
    """Return 0 for allied (blue dominates) or 1 for enemy (red dominates)."""
    ih, iw = image_bgr.shape[:2]
    x1 = max(0, int((cx - w / 2) * iw))
    y1 = max(0, int((cy - h / 2) * ih))
    x2 = min(iw, int((cx + w / 2) * iw))
    y2 = min(ih, int((cy + h / 2) * ih))
    if x2 <= x1 or y2 <= y1:
        return 0

    crop = image_bgr[y1:y2, x1:x2]
    hsv = cv2.cvtColor(crop, cv2.COLOR_BGR2HSV)

    # Keep only saturated, bright pixels such as health bars and outlines, not terrain.
    mask = (hsv[..., 1] > 80) & (hsv[..., 2] > 60)
    hues = hsv[..., 0][mask]
    if hues.size == 0:
        return 0  # Fall back to allied when no colored pixels are available.

    blue_count = int(np.sum((hues >= 95) & (hues <= 135)))
    red_count = int(np.sum((hues <= 10) | (hues >= 165)))

    if blue_count == 0 and red_count == 0:
        return 0
    return 0 if blue_count >= red_count else 1


def migrate_split(images_dir: Path, labels_dir: Path, backup_dir: Path) -> dict:
    if backup_dir.exists():
        raise SystemExit(f"Backup already exists: {backup_dir}. Remove it before rerunning this migration.")

    shutil.copytree(labels_dir, backup_dir)
    logger.info("Backup: %s -> %s", labels_dir, backup_dir)

    label_files = list(labels_dir.glob("*.txt"))
    stats = {"allied_from_minion": 0, "enemy_from_minion": 0, "champion": 0, "skipped_lines": 0, "missing_image": 0}

    for lbl_path in label_files:
        text = lbl_path.read_text().strip()
        if not text:
            continue

        img_path = None
        for ext in (".jpg", ".png", ".jpeg"):
            cand = images_dir / (lbl_path.stem + ext)
            if cand.exists():
                img_path = cand
                break

        img = None
        if img_path is None:
            stats["missing_image"] += 1
            logger.warning("Image is missing for %s", lbl_path.name)

        new_lines = []
        for line in text.splitlines():
            parts = line.split()
            if len(parts) < 5:
                stats["skipped_lines"] += 1
                continue
            cls = int(parts[0])
            cx, cy, w, h = map(float, parts[1:5])

            if cls == 0:
                if img is None and img_path is not None:
                    img = cv2.imread(str(img_path))
                if img is None:
                    new_cls = 0  # fallback bez obrazu
                else:
                    new_cls = classify_minion_team(img, cx, cy, w, h)
                if new_cls == 0:
                    stats["allied_from_minion"] += 1
                else:
                    stats["enemy_from_minion"] += 1
            elif cls == 1:
                new_cls = 2
                stats["champion"] += 1
            else:
                stats["skipped_lines"] += 1
                continue

            new_lines.append(f"{new_cls} {cx:.6f} {cy:.6f} {w:.6f} {h:.6f}")

        lbl_path.write_text("\n".join(new_lines))

    logger.info("Migration completed for %s: %s", labels_dir.parent.name, stats)
    return stats


def main():
    PROJECT_ROOT = Path(__file__).resolve().parents[1]
    DATA = PROJECT_ROOT / "lol" / "data" / "data"

    totals = {"allied_from_minion": 0, "enemy_from_minion": 0, "champion": 0, "skipped_lines": 0, "missing_image": 0}
    for split in ("train", "val"):
        stats = migrate_split(
            images_dir=DATA / split / "images",
            labels_dir=DATA / split / "labels",
            backup_dir=DATA / split / "labels.backup_2class",
        )
        for k, v in stats.items():
            totals[k] += v

    logger.info("=== TOTAL: %s ===", totals)


if __name__ == "__main__":
    from log_setup import setup_logging
    setup_logging()
    main()
