import os
import logging

import cv2
import splitfolders

logger = logging.getLogger(__name__)


def rename_current_labels_and_images_with_prefix(folder_path, prefix="v2_"):
    """Idempotent: pliki które już zaczynają się od prefixu są pomijane."""
    img_path = os.path.join(folder_path, 'images')
    lbl_path = os.path.join(folder_path, 'labels')

    files = [file for file in os.listdir(img_path) if file.endswith(('.jpg', '.png', '.jpeg'))]
    to_rename = [f for f in files if not f.startswith(prefix)]
    skipped = len(files) - len(to_rename)
    if skipped:
        logger.info("Skip rename: %d plików już ma prefix '%s'", skipped, prefix)

    for filename in to_rename:
        old_name_no_ext = os.path.splitext(filename)[0]

        new_img_name = f"{prefix}{filename}"
        new_lbl_name = f"{prefix}{old_name_no_ext}.txt"

        os.rename(os.path.join(img_path, filename),
                  os.path.join(img_path, new_img_name))

        old_lbl_full = os.path.join(lbl_path, f"{old_name_no_ext}.txt")
        if os.path.exists(old_lbl_full):
            os.rename(old_lbl_full, os.path.join(lbl_path, new_lbl_name))


def _has_files_with_prefix(folder: str, prefix: str) -> bool:
    for split in ("train", "val"):
        sub = os.path.join(folder, split, "images")
        if not os.path.isdir(sub):
            continue
        if any(name.startswith(prefix) for name in os.listdir(sub)):
            return True
    return False


def splitting_annotated_data_in_folder_train_and_val(input_folder, output_folder, current_prefix):
    """Prefiksuje pliki w input_folder i splituje 80/20 do output_folder/{train,val}.

    Guard: jeśli output_folder już zawiera pliki z `current_prefix`, przerywa —
    żeby nie zrobić podwójnego merge'a.
    """
    if _has_files_with_prefix(output_folder, current_prefix):
        raise SystemExit(
            f"W {output_folder} są już pliki z prefiksem '{current_prefix}'. "
            "Merge już został wykonany. Jeśli chcesz powtórzyć — najpierw usuń te pliki "
            "(np. przez cleanup_double_merge.py) lub użyj innego prefiksu."
        )

    rename_current_labels_and_images_with_prefix(input_folder, prefix=current_prefix)
    splitfolders.ratio(input_folder, output=output_folder, seed=123, ratio=(.8, .2))


def splitting_video_into_frames(video_path, output_dir):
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
