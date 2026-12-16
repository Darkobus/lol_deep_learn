"""Main entry point for the training pipeline.

Usage:
    python src/main.py train                    # Train from scratch (yolo11s.pt -> 100 epochs)
    python src/main.py train --epochs 50 --name v3
    python src/main.py train --weights runs/detect/TrainLoL/v2_3class-4/weights/best.pt --lr0 0.001
    python src/main.py merge                    # Merge data_practice -> data/train + val
"""
import argparse
import logging
from pathlib import Path

from data_split import splitting_annotated_data_in_folder_train_and_val
from detection.detect_yolo import basic_detection_train_lol_model
from log_setup import setup_logging
from validate_dataset import validate_dataset

PROJECT_ROOT = Path(__file__).resolve().parents[1]
LOL_DATA_DIR = PROJECT_ROOT / "lol" / "data"
DATA_DIR = LOL_DATA_DIR / "data"
DATA_YAML = LOL_DATA_DIR / "data.yaml"
DATA_PRACTICE_DIR = LOL_DATA_DIR / "data_practice"

PRODUCTION_MODEL = PROJECT_ROOT / "runs" / "detect" / "TrainLoL" / "v2_3class-4" / "weights" / "best.pt"

logger = logging.getLogger(__name__)


def cmd_train(args):
    validation_errors = []
    for split in ("train", "val"):
        validation_errors.extend(
            f"{split}: {error}"
            for error in validate_dataset(DATA_DIR / split / "images", DATA_DIR / split / "labels")
        )
    if validation_errors:
        raise SystemExit("Dataset validation failed:\n- " + "\n- ".join(validation_errors[:100]))
    logger.info("=== train: weights=%s name=%s epochs=%d lr0=%s ===",
                args.weights, args.name, args.epochs, args.lr0)
    basic_detection_train_lol_model(
        data_yaml=str(DATA_YAML),
        project_name="TrainLoL",
        model_name=args.name,
        weights=args.weights,
        epochs=args.epochs,
        lr0=args.lr0,
    )


def cmd_merge_practice(args):
    logger.info("=== merge practice -> data (prefix=%s) ===", args.prefix)
    labels = DATA_PRACTICE_DIR / "labels"
    if not labels.exists() or not any(labels.iterdir()):
        raise SystemExit(
            f"{labels} is empty — first run `python src/import_cvat_export.py <zip> --no-images`"
        )
    splitting_annotated_data_in_folder_train_and_val(
        input_folder=str(DATA_PRACTICE_DIR),
        output_folder=str(DATA_DIR),
        current_prefix=args.prefix,
    )
    logger.info("Merge complete. Next step: `python src/main.py train`")


def build_parser():
    p = argparse.ArgumentParser(description="LoL detection pipeline")
    sub = p.add_subparsers(dest="command", required=True)

    pt = sub.add_parser("train", help="Train the YOLO detector")
    pt.add_argument("--name", default="v2_3class", help="Nazwa runa w runs/detect/TrainLoL/")
    pt.add_argument("--weights", default="yolo11s.pt",
                    help="Initial weights (yolo11s.pt = from scratch, path to best.pt = fine-tuning)")
    pt.add_argument("--epochs", type=int, default=100)
    pt.add_argument("--lr0", type=float, default=0.01)
    pt.set_defaults(func=cmd_train)

    pm = sub.add_parser("merge", help="Merge data_practice -> data/train + val")
    pm.add_argument("--prefix", default="_p1", help="Prefix for incoming files")
    pm.set_defaults(func=cmd_merge_practice)

    return p


if __name__ == "__main__":
    setup_logging()
    args = build_parser().parse_args()
    args.func(args)
