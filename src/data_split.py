"""Utilities for preparing and safely merging paired YOLO images and labels."""
import logging
import os
import random
import shutil
from pathlib import Path

logger = logging.getLogger(__name__)
IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png"}


def _paired_files(folder_path: Path) -> list[tuple[Path, Path]]:
    images_dir = folder_path / "images"
    labels_dir = folder_path / "labels"
    if not images_dir.is_dir() or not labels_dir.is_dir():
        raise ValueError(f"Expected images/ and labels/ directories in {folder_path}")

    images = {p.stem: p for p in images_dir.iterdir()
              if p.is_file() and p.suffix.lower() in IMAGE_EXTENSIONS}
    labels = {p.stem: p for p in labels_dir.glob("*.txt") if p.is_file()}
    missing = sorted(images.keys() - labels.keys())
    orphaned = sorted(labels.keys() - images.keys())
    if missing or orphaned:
        details = []
        if missing:
            details.append(f"{len(missing)} images are missing labels (e.g. {missing[:3]})")
        if orphaned:
            details.append(f"{len(orphaned)} labels have no matching image (e.g. {orphaned[:3]})")
        raise ValueError(f"Invalid image-label pairs in {folder_path}: " + "; ".join(details))
    if not images:
        raise ValueError(f"No images found in {images_dir}")
    return [(images[stem], labels[stem]) for stem in sorted(images)]


def rename_current_labels_and_images_with_prefix(folder_path, prefix="v2_"):
    """Add prefix to each image and its matching label, after checking pairs/collisions."""
    folder = Path(folder_path)
    pairs = _paired_files(folder)
    renamed_pairs = []
    for image, label in pairs:
        if image.name.startswith(prefix):
            continue
        new_image = image.with_name(prefix + image.name)
        new_label = label.with_name(prefix + label.name)
        if new_image.exists() or new_label.exists():
            raise FileExistsError(f"Prefix '{prefix}' would overwrite an existing file for {image.name}")
        renamed_pairs.append((image, label, new_image, new_label))

    for image, label, new_image, new_label in renamed_pairs:
        image.rename(new_image)
        label.rename(new_label)
    logger.info("Added prefix '%s' to %d image-label pairs", prefix, len(renamed_pairs))


def _has_files_with_prefix(folder: str, prefix: str) -> bool:
    for split in ("train", "val"):
        images_dir = Path(folder) / split / "images"
        if images_dir.is_dir() and any(p.name.startswith(prefix) for p in images_dir.iterdir()):
            return True
    return False


def splitting_annotated_data_in_folder_train_and_val(input_folder, output_folder, current_prefix,
                                                      seed=123, train_ratio=0.8):
    """Merge paired data into train/val with one deterministic split per image-label pair."""
    source = Path(input_folder)
    output = Path(output_folder)
    if not 0 < train_ratio < 1:
        raise ValueError("train_ratio must be between 0 and 1")
    if _has_files_with_prefix(str(output), current_prefix):
        raise SystemExit(
            f"Files with prefix '{current_prefix}' already exist in {output}. "
            "This merge may already have been applied; choose a new prefix or remove the previous merge."
        )

    original_pairs = _paired_files(source)  # fail before renaming or writing anything
    if len(original_pairs) < 2:
        raise ValueError("At least two images are required to create train and validation splits")
    renamed_names = []
    for image, label in original_pairs:
        renamed_image = image if image.name.startswith(current_prefix) else image.with_name(current_prefix + image.name)
        renamed_label = label if label.name.startswith(current_prefix) else label.with_name(current_prefix + label.name)
        if renamed_image != image and renamed_image.exists():
            raise FileExistsError(f"Prefix '{current_prefix}' would overwrite {renamed_image}")
        if renamed_label != label and renamed_label.exists():
            raise FileExistsError(f"Prefix '{current_prefix}' would overwrite {renamed_label}")
        renamed_names.append((image, label, renamed_image, renamed_label))

    # Ensure no destination would collide before changing names in the source folder.
    prospective = [(new_image, new_label) for _, _, new_image, new_label in renamed_names]
    shuffled_indices = list(range(len(prospective)))
    random.Random(seed).shuffle(shuffled_indices)
    split_at = max(1, min(len(prospective) - 1, round(len(prospective) * train_ratio))) if len(prospective) > 1 else 1
    destinations = []
    for idx, pair_idx in enumerate(shuffled_indices):
        split = "train" if idx < split_at else "val"
        image, label = prospective[pair_idx]
        for source_file, subdir in ((image, "images"), (label, "labels")):
            target = output / split / subdir / source_file.name
            if target.exists():
                raise FileExistsError(f"Destination file already exists: {target}")
            destinations.append((source_file, target))

    for old_image, old_label, new_image, new_label in renamed_names:
        if old_image != new_image:
            old_image.rename(new_image)
            old_label.rename(new_label)
    for source_file, target in destinations:
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(source_file, target)
    logger.info("Added %d pairs: train=%d, val=%d", len(prospective), split_at, len(prospective) - split_at)


def splitting_video_into_frames(video_path, output_dir):
    import cv2

    os.makedirs(output_dir, exist_ok=True)
    cap = cv2.VideoCapture(video_path)
    frame_count = 0
    while cap.isOpened():
        ret, frame = cap.read()
        if not ret:
            break
        frame_name = f"frame_{frame_count:06d}.jpg"
        cv2.imwrite(os.path.join(output_dir, frame_name), frame)
        frame_count += 1
    cap.release()
