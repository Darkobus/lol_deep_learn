"""Generate YOLO-format labels for images using a trained model."""
import argparse
import logging
from pathlib import Path

from ultralytics import YOLO

PROJECT_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_MODEL_PATH = PROJECT_ROOT / "runs" / "detect" / "TrainLoL" / "v2_3class-4" / "weights" / "best.pt"

logger = logging.getLogger(__name__)


def autolabel(images_dir: Path, output_labels_dir: Path, conf: float = 0.4,
              model_path: Path = DEFAULT_MODEL_PATH, device: int | str = 0,
              overwrite: bool = False) -> None:
    images_dir = Path(images_dir)
    output_labels_dir = Path(output_labels_dir)
    output_labels_dir.mkdir(parents=True, exist_ok=True)

    logger.info("Loading model: %s", model_path)
    model = YOLO(str(model_path))

    image_files = sorted(path for path in images_dir.iterdir()
                         if path.is_file() and path.suffix.lower() in {".jpg", ".jpeg", ".png"})
    conflicts = [image.stem for image in image_files
                 if (output_labels_dir / f"{image.stem}.txt").exists()]
    if conflicts and not overwrite:
        raise FileExistsError(
            f"{len(conflicts)} label file(s) already exist in {output_labels_dir} (e.g. {conflicts[:3]}). "
            "Use an empty directory or pass --overwrite."
        )
    logger.info("Found %d images in %s (conf=%.2f)", len(image_files), images_dir, conf)

    total_detections = 0
    for idx, img_path in enumerate(image_files, start=1):
        results = model.predict(str(img_path), conf=conf, device=device, verbose=False)
        boxes = results[0].boxes

        lines = []
        if boxes is not None:
            for box in boxes:
                cls = int(box.cls.item())
                cx, cy, w, h = box.xywhn[0].tolist()
                lines.append(f"{cls} {cx:.6f} {cy:.6f} {w:.6f} {h:.6f}")

        (output_labels_dir / f"{img_path.stem}.txt").write_text("\n".join(lines))
        total_detections += len(lines)
        logger.debug("%s: %d detekcji", img_path.name, len(lines))

        if idx % 100 == 0:
            logger.info("Progress: %d/%d (total detections: %d)", idx, len(image_files), total_detections)

    logger.info("Finished: %d images, %d detections total. Output: %s",
                len(image_files), total_detections, output_labels_dir)


def main():
    p = argparse.ArgumentParser(description="Generate labels for images using a trained YOLO model")
    p.add_argument("--images", type=Path, required=True, help="Directory containing images")
    p.add_argument("--labels", type=Path, required=True, help="Output directory for label files")
    p.add_argument("--model", type=Path, default=DEFAULT_MODEL_PATH, help="Path to model weights (.pt)")
    p.add_argument("--conf", type=float, default=0.4)
    p.add_argument("--device", default="0")
    p.add_argument("--overwrite", action="store_true", help="Replace label files in the output directory")
    args = p.parse_args()

    autolabel(args.images, args.labels, conf=args.conf, model_path=args.model, device=args.device,
              overwrite=args.overwrite)


if __name__ == "__main__":
    from log_setup import setup_logging
    setup_logging()
    main()
