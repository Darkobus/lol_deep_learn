"""Cleanup po wielokrotnym uruchomieniu merge_practice_into_main().

Każde uruchomienie:
1. Dodaje _p1 prefix do plików w data_practice (kumulatywnie -> _p1_p1, _p1_p1_p1)
2. Kopiuje je do data/train + data/val przez splitfolders

Efekt: train/val mają potrójne duplikaty pod różnymi nazwami.

Ten skrypt:
- usuwa wszystkie pliki z prefiksem _p1 (jakąkolwiek liczbą) z data/train + data/val
- renamuje pliki w data_practice usuwając cały łańcuch _p1 prefixów (frame_xxx zostaje frame_xxx)
- po nim odpal jeszcze RAZ merge_practice_into_main() i będzie czysto
"""
import logging
import re
from pathlib import Path

logger = logging.getLogger(__name__)

PREFIX_PATTERN = re.compile(r"^(_p1)+")


def cleanup_data_dir(data_dir: Path) -> int:
    deleted = 0
    for split in ("train", "val"):
        for sub in ("images", "labels"):
            d = data_dir / split / sub
            if not d.exists():
                continue
            for f in d.iterdir():
                if f.is_file() and PREFIX_PATTERN.match(f.name):
                    f.unlink()
                    deleted += 1
    logger.info("Usunięto %d plików z prefiksem _p1* z %s", deleted, data_dir)
    return deleted


def strip_prefix_in_practice(practice_dir: Path) -> int:
    renamed = 0
    for sub in ("images", "labels"):
        d = practice_dir / sub
        if not d.exists():
            continue
        for f in list(d.iterdir()):
            if not f.is_file():
                continue
            new_name = PREFIX_PATTERN.sub("", f.name)
            if new_name == f.name:
                continue
            target = d / new_name
            if target.exists():
                logger.warning("Cel istnieje, pomijam: %s -> %s", f.name, new_name)
                continue
            f.rename(target)
            renamed += 1
    logger.info("Zrenameowano %d plików w %s (usunięto prefix _p1*)", renamed, practice_dir)
    return renamed


def main():
    PROJECT_ROOT = Path(__file__).resolve().parents[1]
    DATA = PROJECT_ROOT / "lol" / "data" / "data"
    DATA_PRACTICE = PROJECT_ROOT / "lol" / "data" / "data_practice"

    cleanup_data_dir(DATA)
    strip_prefix_in_practice(DATA_PRACTICE)
    logger.info("Cleanup zakończony. Teraz odpal RAZ merge_practice_into_main() i będzie OK.")


if __name__ == "__main__":
    from log_setup import setup_logging
    setup_logging()
    main()
