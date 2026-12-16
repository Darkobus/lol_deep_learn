"""Validate YOLO detection image/label pairs before import or training."""
import argparse
import math
from pathlib import Path

IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png"}
CLASS_NAMES = {0: "minion_allied", 1: "minion_enemy", 2: "champion"}


def validate_yolo_label_file(path: Path, class_ids=CLASS_NAMES) -> list[str]:
    errors = []
    try:
        lines = path.read_text(encoding="utf-8").splitlines()
    except (OSError, UnicodeError) as exc:
        return [f"Could not read {path}: {exc}"]
    for line_no, line in enumerate(lines, start=1):
        parts = line.split()
        if len(parts) != 5:
            errors.append(f"{path.name}:{line_no}: expected 5 fields, found {len(parts)}")
            continue
        try:
            cls_float = float(parts[0])
            coords = [float(value) for value in parts[1:]]
        except ValueError:
            errors.append(f"{path.name}:{line_no}: invalid numeric value")
            continue
        if not math.isfinite(cls_float) or not cls_float.is_integer() or int(cls_float) not in class_ids:
            errors.append(f"{path.name}:{line_no}: unknown class ID {parts[0]}")
        if any(not math.isfinite(value) or value < 0 or value > 1 for value in coords):
            errors.append(f"{path.name}:{line_no}: coordinates must be finite and within [0, 1]")
        elif coords[2] == 0 or coords[3] == 0:
            errors.append(f"{path.name}:{line_no}: bounding-box width and height must be positive")
        elif (coords[0] - coords[2] / 2 < 0 or coords[0] + coords[2] / 2 > 1
              or coords[1] - coords[3] / 2 < 0 or coords[1] + coords[3] / 2 > 1):
            errors.append(f"{path.name}:{line_no}: bounding box extends beyond the image")
    return errors


def validate_dataset(images_dir: Path, labels_dir: Path) -> list[str]:
    errors = []
    if not images_dir.is_dir():
        return [f"Image directory does not exist: {images_dir}"]
    if not labels_dir.is_dir():
        return [f"Label directory does not exist: {labels_dir}"]
    images = {p.stem: p for p in images_dir.iterdir()
              if p.is_file() and p.suffix.lower() in IMAGE_EXTENSIONS}
    labels = {p.stem: p for p in labels_dir.iterdir()
              if p.is_file() and p.suffix.lower() == ".txt"}
    for stem in sorted(images.keys() - labels.keys()):
        errors.append(f"Missing label for image {images[stem].name} (use an empty .txt file for a negative example)")
    for stem in sorted(labels.keys() - images.keys()):
        errors.append(f"Label has no matching image: {labels[stem].name}")
    if not images:
        errors.append(f"No images found in {images_dir}")
    for label in labels.values():
        errors.extend(validate_yolo_label_file(label))
    return errors


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("images", type=Path, help="Directory containing images")
    parser.add_argument("labels", type=Path, help="Directory containing YOLO .txt labels")
    args = parser.parse_args()
    errors = validate_dataset(args.images, args.labels)
    if errors:
        print(f"Validation failed with {len(errors)} error(s)")
        for error in errors[:100]:
            print(f"- {error}")
        raise SystemExit(1)
    print("Validation passed")


if __name__ == "__main__":
    main()
