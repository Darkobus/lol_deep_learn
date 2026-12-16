"""Capture the primary screen and display YOLO inference in a small overlay window."""
import argparse
import logging
from pathlib import Path

import cv2
import numpy as np
from mss import mss
from ultralytics import YOLO

PROJECT_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_MODEL = PROJECT_ROOT / "runs" / "detect" / "TrainLoL" / "v2_3class-4" / "weights" / "best.pt"

WINDOW_NAME = "LOL"
LOG_EVERY_N_FRAMES = 60
TASKBAR_PX = 40

logger = logging.getLogger(__name__)


def corner_position(corner: str, screen_w: int, screen_h: int, win_w: int, win_h: int, margin: int):
    if corner == "top-left":
        return margin, margin
    if corner == "top-right":
        return screen_w - win_w - margin, margin
    if corner == "bottom-left":
        return margin, screen_h - win_h - margin - TASKBAR_PX
    if corner == "bottom-right":
        return screen_w - win_w - margin, screen_h - win_h - margin - TASKBAR_PX
    return margin, margin


def run_capture(model_path: Path, confidence: float, corner: str,
                win_w: int, win_h: int, imgsz: int, margin: int = 10) -> None:
    logger.info("Loading model: %s", model_path)
    model = YOLO(str(model_path))

    with mss() as sct:
        mon = sct.monitors[1]  # primary monitor
        screen_w, screen_h = mon["width"], mon["height"]
        monitor = {"top": mon["top"], "left": mon["left"], "width": screen_w, "height": screen_h}
        logger.info("Ekran: %dx%d", screen_w, screen_h)

        cv2.namedWindow(WINDOW_NAME, cv2.WINDOW_NORMAL)
        cv2.setWindowProperty(WINDOW_NAME, cv2.WND_PROP_TOPMOST, 1)
        cv2.resizeWindow(WINDOW_NAME, win_w, win_h)
        x, y = corner_position(corner, screen_w, screen_h, win_w, win_h, margin)
        cv2.moveWindow(WINDOW_NAME, x, y)
        logger.info("Window %dx%d at '%s' @ (%d,%d). Press 'q' to exit.", win_w, win_h, corner, x, y)

        frame_count = 0
        while True:
            frame = cv2.cvtColor(np.array(sct.grab(monitor)), cv2.COLOR_BGRA2BGR)
            results = model.predict(frame, conf=confidence, device=0, verbose=False, imgsz=imgsz)
            cv2.imshow(WINDOW_NAME, results[0].plot())

            frame_count += 1
            if frame_count % LOG_EVERY_N_FRAMES == 0:
                n = 0 if results[0].boxes is None else len(results[0].boxes)
                logger.info("Frame %d, detections: %d", frame_count, n)

            if cv2.waitKey(1) & 0xFF == ord("q"):
                logger.info("Stopped. Total frames: %d", frame_count)
                break

    cv2.destroyAllWindows()


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--model", type=Path, default=DEFAULT_MODEL)
    p.add_argument("--conf", type=float, default=0.5)
    p.add_argument("--corner", default="top-right",
                   choices=["top-left", "top-right", "bottom-left", "bottom-right"])
    p.add_argument("--width", type=int, default=640)
    p.add_argument("--height", type=int, default=360)
    p.add_argument("--imgsz", type=int, default=1280, help="Rozmiar inferencji YOLO")
    args = p.parse_args()

    run_capture(args.model, args.conf, args.corner, args.width, args.height, args.imgsz)


if __name__ == "__main__":
    from log_setup import setup_logging
    setup_logging()
    main()
