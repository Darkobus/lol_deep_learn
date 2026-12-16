"""Import paczki YOLO 1.1 z CVAT do `lol/data/data_practice/`.

CVAT taxonomy (w projekcie user'a, 5 klas):
  0: allied_minion
  1: champion
  2: small_raptor   (puste - ignorujemy)
  3: raptor         (puste - ignorujemy)
  4: enemy_minion

Nasza taxonomy w data.yaml (3 klasy):
  0: minion_allied
  1: minion_enemy
  2: champion

Remap przy imporcie:
  CVAT 0 -> 0  (allied_minion -> minion_allied)
  CVAT 1 -> 2  (champion -> champion)
  CVAT 4 -> 1  (enemy_minion -> minion_enemy)
  CVAT 2,3 -> drop
"""
import logging
import shutil
import tempfile
import zipfile
from pathlib import Path

logger = logging.getLogger(__name__)

EXPECTED_CVAT_CLASSES = ["allied_minion", "champion", "small_raptor", "raptor", "enemy_minion"]

CLASS_REMAP = {
    0: 0,  # allied_minion -> minion_allied
    1: 2,  # champion      -> champion
    4: 1,  # enemy_minion  -> minion_enemy
    # 2, 3 (small_raptor, raptor) -> drop
}


def _find_in_zip(zf: zipfile.ZipFile, lower_target: str):
    """Case-insensitive search w zipie. Zwraca pierwszą nazwę pasującą."""
    for n in zf.namelist():
        if n.lower().endswith(lower_target.lower()):
            return n
    return None


def _verify_classes(zf: zipfile.ZipFile) -> list:
    obj_names = _find_in_zip(zf, "obj.names")
    if obj_names is None:
        raise SystemExit("Brak obj.names w zipie — to nie YOLO 1.1.")
    found = [line.strip() for line in zf.read(obj_names).decode("utf-8").splitlines() if line.strip()]
    if found != EXPECTED_CVAT_CLASSES:
        logger.warning("Klasy CVAT inne niż oczekiwane!")
        logger.warning("  oczekiwane: %s", EXPECTED_CVAT_CLASSES)
        logger.warning("  znalezione: %s", found)
        logger.warning("Remap może nie działać poprawnie. Sprawdź ręcznie kolejność w CVAT.")
    else:
        logger.info("Klasy CVAT OK: %s", found)
    return found


def _remap_label_text(text: str, dropped_counter: dict) -> str:
    out_lines = []
    for line in text.strip().splitlines():
        parts = line.split()
        if len(parts) < 5:
            continue
        cvat_cls = int(parts[0])
        if cvat_cls not in CLASS_REMAP:
            dropped_counter[cvat_cls] = dropped_counter.get(cvat_cls, 0) + 1
            continue
        new_cls = CLASS_REMAP[cvat_cls]
        out_lines.append(f"{new_cls} {parts[1]} {parts[2]} {parts[3]} {parts[4]}")
    return "\n".join(out_lines)


def import_export(zip_path: Path, dest_dir: Path, copy_images: bool = True) -> dict:
    dest_images = dest_dir / "images"
    dest_labels = dest_dir / "labels"
    dest_images.mkdir(parents=True, exist_ok=True)
    dest_labels.mkdir(parents=True, exist_ok=True)

    if not zip_path.exists() or not zipfile.is_zipfile(zip_path):
        raise SystemExit(f"Nie zip: {zip_path}")

    stats = {"labels_written": 0, "labels_empty_skipped": 0, "images_copied": 0,
             "skipped_existing_labels": 0, "skipped_existing_images": 0}
    dropped_classes = {}

    with zipfile.ZipFile(zip_path) as zf:
        _verify_classes(zf)

        for name in zf.namelist():
            lower = name.lower()
            if "obj_train_data" not in lower:
                continue
            inner = name.split("/")[-1]
            stem, dot, ext = inner.rpartition(".")
            if not dot:
                continue
            ext = ext.lower()

            if ext == "txt":
                raw = zf.read(name).decode("utf-8", errors="ignore").strip()
                if not raw:
                    stats["labels_empty_skipped"] += 1
                    continue
                remapped = _remap_label_text(raw, dropped_classes)
                if not remapped:
                    stats["labels_empty_skipped"] += 1
                    continue
                target = dest_labels / f"{stem}.txt"
                if target.exists():
                    stats["skipped_existing_labels"] += 1
                else:
                    target.write_text(remapped)
                    stats["labels_written"] += 1

            elif copy_images and ext in ("jpg", "jpeg", "png"):
                target = dest_images / inner
                if target.exists():
                    stats["skipped_existing_images"] += 1
                else:
                    with zf.open(name) as src, open(target, "wb") as dst:
                        shutil.copyfileobj(src, dst)
                    stats["images_copied"] += 1

    logger.info("Import zakończony: %s", stats)
    if dropped_classes:
        logger.info("Dropped (klasy poza remapem): %s", dropped_classes)
    return stats


if __name__ == "__main__":
    import argparse
    from log_setup import setup_logging
    setup_logging()

    PROJECT_ROOT = Path(__file__).resolve().parents[1]
    DEFAULT_DEST = PROJECT_ROOT / "lol" / "data" / "data_practice"

    p = argparse.ArgumentParser()
    p.add_argument("zip_path", type=Path, help="Zip eksportu CVAT YOLO 1.1")
    p.add_argument("--dest", type=Path, default=DEFAULT_DEST)
    p.add_argument("--no-images", action="store_true", help="Nie kopiuj obrazów z zipa (masz je lokalnie)")
    args = p.parse_args()

    import_export(args.zip_path, args.dest, copy_images=not args.no_images)
