"""Extract source-video frames whose names match a CVAT YOLO 1.1 export.

Workflow when CVAT does not include images in the export:
1. Export YOLO 1.1 annotations without images.
2. Read frame indexes from the exported annotation filenames.
3. Extract the corresponding frames from the original MP4.
4. Import annotations with import_cvat_export.py --no-images.

If --step is omitted, the script estimates it from the MP4 frame count and
the highest CVAT frame index. It displays sample mappings before extraction;
confirm with --yes or pass --step explicitly.
"""
import argparse
import logging
import re
import zipfile
from pathlib import Path

import cv2

logger = logging.getLogger(__name__)


def parse_cvat_zip(zip_path: Path, include_empty: bool = False) -> tuple[dict, int]:
    """Return {cvat_index: target_filename} and the total indexed CVAT frames."""
    frame_map = {}
    all_indices = set()

    with zipfile.ZipFile(zip_path) as archive:
        names = archive.namelist()
        labels_by_stem = {}
        for name in names:
            if not name.lower().endswith(".txt") or "obj_train_data" not in name.lower():
                continue
            stem = Path(name).stem
            content = archive.read(name).decode("utf-8", errors="ignore").strip()
            labels_by_stem[stem] = (name, content == "")

        train_file = next((name for name in names if name.lower().endswith("train.txt")), None)
        train_lines = {}
        if train_file:
            for line in archive.read(train_file).decode("utf-8", errors="ignore").splitlines():
                line = line.strip()
                if not line:
                    continue
                filename = Path(line).name
                train_lines[Path(filename).stem] = filename

        for stem, (_, is_empty) in labels_by_stem.items():
            match = re.search(r"(\d+)", stem)
            if not match:
                continue
            frame_index = int(match.group(1))
            all_indices.add(frame_index)
            if is_empty and not include_empty:
                continue
            frame_map[frame_index] = train_lines.get(stem, f"{stem}.PNG")

    total_frames = max(all_indices) + 1 if all_indices else 0
    return frame_map, total_frames


def extract_specific_frames(video_path: Path, cvat_frame_to_name: dict, output_dir: Path, step: int) -> int:
    output_dir.mkdir(parents=True, exist_ok=True)
    capture = cv2.VideoCapture(str(video_path))
    if not capture.isOpened():
        raise SystemExit(f"Could not open video: {video_path}")

    total_mp4_frames = int(capture.get(cv2.CAP_PROP_FRAME_COUNT))
    fps = capture.get(cv2.CAP_PROP_FPS)
    logger.info("Video: %s (%d frames, %.1f fps)", video_path.name, total_mp4_frames, fps)

    saved = 0
    missed = 0
    for cvat_index in sorted(cvat_frame_to_name):
        mp4_index = cvat_index * step
        if mp4_index >= total_mp4_frames:
            logger.warning("CVAT index %d maps to out-of-range MP4 index %d (max %d); skipping",
                           cvat_index, mp4_index, total_mp4_frames - 1)
            missed += 1
            continue
        capture.set(cv2.CAP_PROP_POS_FRAMES, mp4_index)
        success, frame = capture.read()
        if not success:
            logger.warning("Could not read MP4 frame %d", mp4_index)
            missed += 1
            continue

        output_path = output_dir / cvat_frame_to_name[cvat_index]
        cv2.imwrite(str(output_path), frame)
        saved += 1
        if saved % 50 == 0:
            logger.info("Progress: %d/%d", saved, len(cvat_frame_to_name))

    capture.release()
    logger.info("Finished. Saved %d frames, skipped %d, output: %s", saved, missed, output_dir)
    return saved


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("zip_path", type=Path, help="CVAT YOLO 1.1 export ZIP without images")
    parser.add_argument("video_path", type=Path, help="Source MP4 video")
    parser.add_argument("--dest", type=Path, default=None, help="Output directory for extracted frames")
    parser.add_argument("--step", type=int, default=None,
                        help="MP4 sampling step used by CVAT; estimated when omitted")
    parser.add_argument("--include-empty", action="store_true",
                        help="Also extract frames with empty annotation files (omitted by default)")
    parser.add_argument("--yes", "-y", action="store_true", help="Skip the interactive confirmation")
    args = parser.parse_args()

    if not args.zip_path.exists():
        raise SystemExit(f"ZIP file does not exist: {args.zip_path}")
    if not args.video_path.exists():
        raise SystemExit(f"Video file does not exist: {args.video_path}")

    project_root = Path(__file__).resolve().parents[1]
    output_dir = args.dest or project_root / "lol" / "data" / "data_practice" / "images"

    frame_map, total_cvat_frames = parse_cvat_zip(args.zip_path, include_empty=args.include_empty)
    if not frame_map:
        raise SystemExit("No matching annotations found. Check the export or use --include-empty.")

    capture = cv2.VideoCapture(str(args.video_path))
    total_mp4_frames = int(capture.get(cv2.CAP_PROP_FRAME_COUNT))
    capture.release()

    if args.step:
        step = args.step
        logger.info("Using explicit sampling step: %d", step)
    else:
        step = max(1, round(total_mp4_frames / total_cvat_frames)) if total_cvat_frames else 1
        logger.info("Estimated sampling step: MP4=%d frames, CVAT=%d frames, step=%d",
                    total_mp4_frames, total_cvat_frames, step)

    samples = sorted(frame_map.items())
    sample = samples[:3] + samples[-3:]
    logger.info("Non-empty annotations: %d of %d CVAT frames", len(frame_map), total_cvat_frames)
    logger.info("Sample mapping: CVAT index -> MP4 index = CVAT index * step -> filename")
    for cvat_index, filename in sample:
        logger.info("  %d -> %d -> %s", cvat_index, cvat_index * step, filename)

    if not args.yes:
        answer = input("\nContinue? [y/N]: ").strip().lower()
        if answer != "y":
            logger.info("Cancelled.")
            return

    extract_specific_frames(args.video_path, frame_map, output_dir, step)


if __name__ == "__main__":
    from log_setup import setup_logging
    setup_logging()
    main()
