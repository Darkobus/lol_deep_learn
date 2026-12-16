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
        return [f"Nie można odczytać {path}: {exc}"]
    for line_no, line in enumerate(lines, start=1):
        parts = line.split()
        if len(parts) != 5:
            errors.append(f"{path.name}:{line_no}: oczekiwano 5 pól, jest {len(parts)}")
            continue
        try:
            cls_float = float(parts[0])
            coords = [float(value) for value in parts[1:]]
        except ValueError:
            errors.append(f"{path.name}:{line_no}: niepoprawne liczby")
            continue
        if not math.isfinite(cls_float) or not cls_float.is_integer() or int(cls_float) not in class_ids:
            errors.append(f"{path.name}:{line_no}: nieznana klasa {parts[0]}")
        if any(not math.isfinite(value) or value < 0 or value > 1 for value in coords):
            errors.append(f"{path.name}:{line_no}: współrzędne muszą być skończone i z zakresu [0, 1]")
        elif coords[2] == 0 or coords[3] == 0:
            errors.append(f"{path.name}:{line_no}: szerokość i wysokość bboxa muszą być dodatnie")
        elif (coords[0] - coords[2] / 2 < 0 or coords[0] + coords[2] / 2 > 1
              or coords[1] - coords[3] / 2 < 0 or coords[1] + coords[3] / 2 > 1):
            errors.append(f"{path.name}:{line_no}: bbox wychodzi poza granice obrazu")
    return errors


def validate_dataset(images_dir: Path, labels_dir: Path) -> list[str]:
    errors = []
    if not images_dir.is_dir():
        return [f"Brak katalogu obrazów: {images_dir}"]
    if not labels_dir.is_dir():
        return [f"Brak katalogu etykiet: {labels_dir}"]
    images = {p.stem: p for p in images_dir.iterdir()
              if p.is_file() and p.suffix.lower() in IMAGE_EXTENSIONS}
    labels = {p.stem: p for p in labels_dir.iterdir()
              if p.is_file() and p.suffix.lower() == ".txt"}
    for stem in sorted(images.keys() - labels.keys()):
        errors.append(f"Brak etykiety dla obrazu {images[stem].name} (pusty plik .txt oznacza negatywny przykład)")
    for stem in sorted(labels.keys() - images.keys()):
        errors.append(f"Etykieta bez obrazu: {labels[stem].name}")
    if not images:
        errors.append(f"Brak obrazów w {images_dir}")
    for label in labels.values():
        errors.extend(validate_yolo_label_file(label))
    return errors


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("images", type=Path, help="Folder z obrazami")
    parser.add_argument("labels", type=Path, help="Folder z etykietami YOLO .txt")
    args = parser.parse_args()
    errors = validate_dataset(args.images, args.labels)
    if errors:
        print(f"Walidacja nieudana: {len(errors)} błędów")
        for error in errors[:100]:
            print(f"- {error}")
        raise SystemExit(1)
    print("Walidacja OK")


if __name__ == "__main__":
    main()
