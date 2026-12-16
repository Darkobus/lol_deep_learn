"""Import CVAT YOLO 1.1 annotations into the project's three-class dataset."""
import argparse
import logging
import math
import shutil
import zipfile
from pathlib import Path

logger = logging.getLogger(__name__)
EXPECTED_CVAT_CLASSES = ["allied_minion", "champion", "small_raptor", "raptor", "enemy_minion"]
CLASS_REMAP = {0: 0, 1: 2, 4: 1}


def _find_in_zip(zf: zipfile.ZipFile, target: str):
    return next((name for name in zf.namelist() if name.lower().endswith(target.lower())), None)


def _verify_classes(zf: zipfile.ZipFile) -> list[str]:
    names_path = _find_in_zip(zf, "obj.names")
    if names_path is None:
        raise ValueError("Missing obj.names; expected a CVAT YOLO 1.1 export")
    names = [line.strip() for line in zf.read(names_path).decode("utf-8").splitlines() if line.strip()]
    if names != EXPECTED_CVAT_CLASSES:
        raise ValueError(f"Unexpected CVAT classes or order: {names}; expected: {EXPECTED_CVAT_CLASSES}")
    return names


def _remap_label_text(text: str, dropped_counter: dict) -> str:
    output = []
    for line_no, line in enumerate(text.splitlines(), start=1):
        if not line.strip():
            continue
        parts = line.split()
        if len(parts) != 5:
            raise ValueError(f"Line {line_no}: expected 5 fields, found {len(parts)}")
        try:
            cls_raw = float(parts[0])
            coords = [float(value) for value in parts[1:]]
        except ValueError:
            raise ValueError(f"Line {line_no}: invalid numeric value") from None
        if not cls_raw.is_integer() or int(cls_raw) not in range(len(EXPECTED_CVAT_CLASSES)):
            raise ValueError(f"Line {line_no}: unknown class ID {parts[0]}")
        if (any(not math.isfinite(value) or value < 0 or value > 1 for value in coords)
                or coords[2] <= 0 or coords[3] <= 0):
            raise ValueError(f"Line {line_no}: bounding box coordinates must be within [0, 1] and size must be positive")
        if (coords[0] - coords[2] / 2 < 0 or coords[0] + coords[2] / 2 > 1
                or coords[1] - coords[3] / 2 < 0 or coords[1] + coords[3] / 2 > 1):
            raise ValueError(f"Line {line_no}: bounding box extends beyond the image")
        cvat_cls = int(cls_raw)
        if cvat_cls not in CLASS_REMAP:
            dropped_counter[cvat_cls] = dropped_counter.get(cvat_cls, 0) + 1
            continue
        output.append(f"{CLASS_REMAP[cvat_cls]} " + " ".join(parts[1:]))
    return "\n".join(output)


def import_export(zip_path: Path, dest_dir: Path, copy_images: bool = True) -> dict:
    if not zip_path.exists() or not zipfile.is_zipfile(zip_path):
        raise ValueError(f"Invalid ZIP file: {zip_path}")
    stats = {"labels_written": 0, "empty_labels_written": 0, "images_copied": 0,
             "skipped_existing_labels": 0, "skipped_existing_images": 0}
    dropped_classes = {}
    label_outputs = {}
    image_entries = []

    # Validate the complete archive before modifying the destination.
    with zipfile.ZipFile(zip_path) as zf:
        _verify_classes(zf)
        for name in zf.namelist():
            if "obj_train_data" not in name.lower():
                continue
            inner = name.replace("\\", "/").split("/")[-1]
            stem, dot, ext = inner.rpartition(".")
            if not dot:
                continue
            ext = ext.lower()
            if ext == "txt":
                raw = zf.read(name).decode("utf-8", errors="strict")
                label_outputs[f"{stem}.txt"] = _remap_label_text(raw, dropped_classes)
            elif copy_images and ext in {"jpg", "jpeg", "png"}:
                image_entries.append((name, inner))

        images_dir, labels_dir = dest_dir / "images", dest_dir / "labels"
        images_dir.mkdir(parents=True, exist_ok=True)
        labels_dir.mkdir(parents=True, exist_ok=True)
        for filename, contents in label_outputs.items():
            target = labels_dir / filename
            if target.exists():
                stats["skipped_existing_labels"] += 1
                continue
            target.write_text(contents, encoding="utf-8")
            stats["labels_written"] += 1
            if not contents:
                stats["empty_labels_written"] += 1
        for member, filename in image_entries:
            target = images_dir / filename
            if target.exists():
                stats["skipped_existing_images"] += 1
                continue
            with zf.open(member) as src, target.open("wb") as dst:
                shutil.copyfileobj(src, dst)
            stats["images_copied"] += 1

    logger.info("Import finished: %s", stats)
    if dropped_classes:
        logger.info("Classes excluded from the model were dropped: %s", dropped_classes)
    return stats


if __name__ == "__main__":
    from log_setup import setup_logging
    setup_logging()
    project_root = Path(__file__).resolve().parents[1]
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("zip_path", type=Path, help="ZIP eksportu CVAT YOLO 1.1")
    parser.add_argument("--dest", type=Path, default=project_root / "lol" / "data" / "data_practice")
    parser.add_argument("--no-images", action="store_true", help="Images have already been extracted")
    args = parser.parse_args()
    import_export(args.zip_path, args.dest, copy_images=not args.no_images)
