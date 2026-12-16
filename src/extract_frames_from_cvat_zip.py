"""Wyciąga klatki ze źródłowego mp4 tak, żeby nazwy zgadzały się z eksportem CVAT.

Workflow gdy CVAT wymaga subskrypcji na export-z-obrazami:
1. W CVAT eksportujesz tylko labelki (YOLO 1.1, save images = NO)
2. Ten skrypt:
   - filtruje labelki: bierze tylko te NIEPUSTE (z prawdziwymi bboxami)
   - czyta indeks klatki z nazwy (frame_000123.PNG -> 123)
   - opcjonalnie mnoży przez --step, jeśli CVAT robił upload mp4 z subsamplingiem
   - wyciąga z mp4 odpowiadające klatki pod identycznymi nazwami
3. Potem import_cvat_export.py --no-images dorzuca labelki

Wykrywanie stepa:
- jeśli --step nie podany, skrypt sam wylicza: step = round(total_mp4_frames / cvat_frame_count)
- pokazuje wynik PRZED ekstrakcją; potwierdź flagą --yes albo użyj --step explicit
"""
import argparse
import logging
import re
import zipfile
from pathlib import Path

import cv2

logger = logging.getLogger(__name__)


def parse_cvat_zip(zip_path: Path, include_empty: bool = False) -> tuple[dict, int]:
    """Zwraca:
      - frame_map: {cvat_index: target_filename} (tylko niepuste, chyba że include_empty=True)
      - total_cvat_frames: liczba wszystkich klatek w CVAT (po nazwach)
    """
    frame_map = {}
    all_indices = set()

    with zipfile.ZipFile(zip_path) as zf:
        names = zf.namelist()

        labels_by_stem = {}  # stem -> (zip_path, is_empty)
        for n in names:
            if not n.lower().endswith(".txt"):
                continue
            if "obj_train_data" not in n.lower():
                continue
            stem = Path(n).stem
            content = zf.read(n).decode("utf-8", errors="ignore").strip()
            labels_by_stem[stem] = (n, content == "")

        train_txt = next((n for n in names if n.lower().endswith("train.txt")), None)
        train_lines = {}
        if train_txt:
            for line in zf.read(train_txt).decode("utf-8", errors="ignore").splitlines():
                line = line.strip()
                if not line:
                    continue
                fname = Path(line).name
                train_lines[Path(fname).stem] = fname

        for stem, (_, is_empty) in labels_by_stem.items():
            m = re.search(r"(\d+)", stem)
            if not m:
                continue
            idx = int(m.group(1))
            all_indices.add(idx)
            if is_empty and not include_empty:
                continue
            target_fname = train_lines.get(stem, f"{stem}.PNG")
            frame_map[idx] = target_fname

    total = (max(all_indices) + 1) if all_indices else 0
    return frame_map, total


def extract_specific_frames(video_path: Path, cvat_frame_to_name: dict, output_dir: Path, step: int) -> int:
    output_dir.mkdir(parents=True, exist_ok=True)
    cap = cv2.VideoCapture(str(video_path))
    if not cap.isOpened():
        raise SystemExit(f"Nie udało się otworzyć: {video_path}")

    total_mp4 = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    fps = cap.get(cv2.CAP_PROP_FPS)
    logger.info("Video: %s (%d klatek mp4, %.1f fps)", video_path.name, total_mp4, fps)

    saved = 0
    missed = 0
    for cvat_idx in sorted(cvat_frame_to_name):
        mp4_idx = cvat_idx * step
        if mp4_idx >= total_mp4:
            logger.warning("CVAT idx %d -> mp4 idx %d poza zakresem (max %d), pomijam",
                           cvat_idx, mp4_idx, total_mp4 - 1)
            missed += 1
            continue
        cap.set(cv2.CAP_PROP_POS_FRAMES, mp4_idx)
        ret, frame = cap.read()
        if not ret:
            logger.warning("Nie odczytałem klatki mp4 %d", mp4_idx)
            missed += 1
            continue

        target_name = cvat_frame_to_name[cvat_idx]
        out_path = output_dir / target_name
        cv2.imwrite(str(out_path), frame)
        saved += 1
        if saved % 50 == 0:
            logger.info("Postęp: %d/%d", saved, len(cvat_frame_to_name))

    cap.release()
    logger.info("Zakończono. Zapisano %d klatek (pominięto %d) w %s", saved, missed, output_dir)
    return saved


def main():
    p = argparse.ArgumentParser()
    p.add_argument("zip_path", type=Path, help="Zip eksportu CVAT YOLO 1.1 (bez obrazów)")
    p.add_argument("video_path", type=Path, help="Źródłowe mp4")
    p.add_argument("--dest", type=Path, default=None, help="Folder docelowy na klatki")
    p.add_argument("--step", type=int, default=None,
                   help="Co którą klatkę mp4 brał CVAT (jeśli nie podane, auto-detect z total/cvat_count)")
    p.add_argument("--include-empty", action="store_true",
                   help="Ekstrahuj też klatki bez labelek (default: pomijaj puste .txt)")
    p.add_argument("--yes", "-y", action="store_true", help="Bez interaktywnego potwierdzenia")
    args = p.parse_args()

    if not args.zip_path.exists():
        raise SystemExit(f"Brak zipa: {args.zip_path}")
    if not args.video_path.exists():
        raise SystemExit(f"Brak video: {args.video_path}")

    PROJECT_ROOT = Path(__file__).resolve().parents[1]
    dest = args.dest or PROJECT_ROOT / "lol" / "data" / "data_practice" / "images"

    frame_map, total_cvat = parse_cvat_zip(args.zip_path, include_empty=args.include_empty)
    if not frame_map:
        raise SystemExit("Brak niepustych labelek w zipie (albo zły format). "
                         "Sprawdź eksport albo użyj --include-empty.")

    cap = cv2.VideoCapture(str(args.video_path))
    total_mp4 = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    cap.release()

    if args.step:
        step = args.step
        logger.info("Step podany jawnie: %d", step)
    else:
        step = max(1, round(total_mp4 / total_cvat)) if total_cvat else 1
        logger.info("Auto-step: mp4=%d klatek, cvat=%d klatek -> step=%d", total_mp4, total_cvat, step)

    sample = sorted(frame_map.items())[:3] + sorted(frame_map.items())[-3:]
    logger.info("Niepuste labelki: %d (na %d wszystkich w CVAT)", len(frame_map), total_cvat)
    logger.info("Próbka mapowania CVAT_idx -> filename (mp4_idx = cvat*step):")
    for cvat_idx, fname in sample:
        logger.info("  cvat=%d -> mp4=%d -> %s", cvat_idx, cvat_idx * step, fname)

    if not args.yes:
        ans = input("\nOK? [y/N]: ").strip().lower()
        if ans != "y":
            logger.info("Anulowane.")
            return

    extract_specific_frames(args.video_path, frame_map, dest, step)


if __name__ == "__main__":
    from log_setup import setup_logging
    setup_logging()
    main()
