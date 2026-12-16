r"""Extract sampled frames from MP4 videos (without autolabeling to avoid stale model bias).

By default, scans videos/ in the project root and I:\Outplayed\League of Legends.
"""
import argparse
import logging
from pathlib import Path

import cv2

PROJECT_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_SOURCES = [
    PROJECT_ROOT / "videos",
    Path(r"I:\Outplayed\League of Legends"),
]
DEFAULT_OUTPUT = PROJECT_ROOT / "lol" / "data" / "data_practice" / "images"

logger = logging.getLogger(__name__)


def extract_frames(sources: list[Path], output_dir: Path, frame_step: int = 30) -> int:
    output_dir.mkdir(parents=True, exist_ok=True)

    video_files = []
    for source in sources:
        source = Path(source)
        if not source.exists():
            logger.warning("Source does not exist; skipping: %s", source)
            continue
        video_files += list(source.rglob("*.mp4"))
    logger.info("Found %d videos (frame_step=%d), output: %s",
                len(video_files), frame_step, output_dir)

    total = 0
    for video_path in video_files:
        cap = cv2.VideoCapture(str(video_path))
        if not cap.isOpened():
            logger.error("Could not open: %s", video_path)
            continue

        frame_idx = 0
        saved = 0
        stem = video_path.stem.replace(" ", "_")
        logger.info("Przetwarzam: %s", video_path.name)

        while cap.isOpened():
            ret, frame = cap.read()
            if not ret:
                break
            if frame_idx % frame_step == 0:
                cv2.imwrite(str(output_dir / f"{stem}_f{frame_idx:06d}.jpg"), frame)
                saved += 1
            frame_idx += 1

        cap.release()
        logger.info("%s: saved %d frames", video_path.name, saved)
        total += saved

    logger.info("Done. Saved %d frames total to %s", total, output_dir)
    return total


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--sources", type=Path, nargs="*", default=DEFAULT_SOURCES)
    p.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    p.add_argument("--step", type=int, default=30, help="Save every Nth frame")
    args = p.parse_args()
    extract_frames(args.sources, args.output, frame_step=args.step)


if __name__ == "__main__":
    from log_setup import setup_logging
    setup_logging()
    main()
