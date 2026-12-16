"""Package reviewed-model proposals as a CVAT YOLO 1.1 annotation archive.

The archive uses the five-class CVAT taxonomy currently expected by
import_cvat_export.py. Model classes 0,1,2 map to CVAT classes 0,4,1.
"""
import argparse
import zipfile
from pathlib import Path

from validate_dataset import IMAGE_EXTENSIONS, validate_dataset

CVAT_CLASS_NAMES = ["allied_minion", "champion", "small_raptor", "raptor", "enemy_minion"]
MODEL_TO_CVAT = {0: 0, 1: 4, 2: 1}


def export_preannotations(images_dir: Path, labels_dir: Path, output_zip: Path) -> int:
    errors = validate_dataset(images_dir, labels_dir)
    if errors:
        raise ValueError("Niepoprawny zestaw propozycji:\n" + "\n".join(errors[:20]))
    images = sorted(p for p in images_dir.iterdir()
                    if p.is_file() and p.suffix.lower() in IMAGE_EXTENSIONS)
    if not images:
        raise ValueError(f"No images found in {images_dir}")
    output_zip.parent.mkdir(parents=True, exist_ok=True)
    with zipfile.ZipFile(output_zip, "w", compression=zipfile.ZIP_DEFLATED) as archive:
        archive.writestr("obj.names", "\n".join(CVAT_CLASS_NAMES) + "\n")
        archive.writestr("obj.data", "classes = 5\ntrain = train.txt\nnames = obj.names\n")
        train_lines = []
        for image in images:
            rel_image = f"obj_train_data/{image.name}"
            train_lines.append(rel_image)
            archive.write(image, rel_image)
            source_label = labels_dir / f"{image.stem}.txt"
            lines = []
            if source_label.exists():
                for line in source_label.read_text(encoding="utf-8").splitlines():
                    if not line.strip():
                        continue
                    parts = line.split()
                    cls = int(parts[0])
                    if cls not in MODEL_TO_CVAT:
                        raise ValueError(f"Unsupported model class ID {cls} in {source_label}")
                    lines.append(" ".join([str(MODEL_TO_CVAT[cls]), *parts[1:]]))
            archive.writestr(f"obj_train_data/{image.stem}.txt", "\n".join(lines))
        archive.writestr("train.txt", "\n".join(train_lines) + "\n")
    return len(images)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--images", type=Path, required=True)
    parser.add_argument("--labels", type=Path, required=True, help="YOLO proposals from autolabel.py")
    parser.add_argument("--output", type=Path, required=True, help="Output .zip for CVAT")
    args = parser.parse_args()
    count = export_preannotations(args.images, args.labels, args.output)
    print(f"CVAT archive written: {args.output} ({count} images)")


if __name__ == "__main__":
    main()
