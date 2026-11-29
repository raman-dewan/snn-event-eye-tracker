"""Fetch the 3ET+ (CVPR 2025 challenge) data from Kaggle into ./data/3et_plus (git-ignored).

This needs *your* Kaggle account: (1) join the competition and accept its rules at
https://www.kaggle.com/competitions/event-based-eye-tracking-cvpr-2025/rules , (2) create an API token
(Kaggle -> Settings -> "Create New Token") and save it as ~/.kaggle/kaggle.json with ``chmod 600``.
This script never asks for or prints credentials. The data is not redistributed by this repository.
"""

from __future__ import annotations

import os
import shutil
import subprocess
import sys
import zipfile
from pathlib import Path

COMPETITION = "event-based-eye-tracking-cvpr-2025"
ROOT = Path(__file__).resolve().parents[1]
DEST = ROOT / "data" / "3et_plus"

HELP = f"""
Kaggle credentials not found. Do this once (in your browser / terminal, not in chat):
  1. Log in at https://www.kaggle.com, open the competition page
       https://www.kaggle.com/competitions/{COMPETITION}
     click "Join" / "Late submission" and accept the rules.
  2. Kaggle -> Settings -> API -> "Create New Token" (downloads kaggle.json).
  3. mkdir -p ~/.kaggle && mv ~/Downloads/kaggle.json ~/.kaggle/ && chmod 600 ~/.kaggle/kaggle.json
  4. Re-run: python scripts/download_data.py
"""


def have_credentials() -> bool:
    """True if a Kaggle token file or the KAGGLE_USERNAME/KAGGLE_KEY variables exist."""
    return (Path.home() / ".kaggle" / "kaggle.json").exists() or (
        "KAGGLE_USERNAME" in os.environ and "KAGGLE_KEY" in os.environ
    )


def arrange(src: Path, dest: Path) -> None:
    """Place every recording folder (containing <name>.h5) under dest/train or dest/test."""
    for h5 in src.rglob("*.h5"):
        rec = h5.parent
        split = (
            "test"
            if "test" in [p.name.lower() for p in rec.parents]
            or "test" in str(rec).lower().split(os.sep)[-3:]
            else "train"
        )
        target = dest / split / rec.name
        if not target.exists():
            target.parent.mkdir(parents=True, exist_ok=True)
            shutil.move(str(rec), str(target))


def main() -> int:
    if (DEST / "train").exists() and any((DEST / "train").iterdir()):
        print(f"Data already present in {DEST}; nothing to do.")
        return 0
    if not have_credentials():
        print(HELP)
        return 1
    raw = ROOT / "data" / "_download"
    raw.mkdir(parents=True, exist_ok=True)
    subprocess.run(
        ["kaggle", "competitions", "download", "-c", COMPETITION, "-p", str(raw)], check=True
    )
    for z in raw.glob("*.zip"):
        with zipfile.ZipFile(z) as zf:
            zf.extractall(raw / "unzipped")
        z.unlink()
    arrange(raw / "unzipped", DEST)
    shutil.rmtree(raw, ignore_errors=True)
    n = {s: len(list((DEST / s).glob("*"))) for s in ("train", "test") if (DEST / s).exists()}
    print(f"Recordings per split: {n}. Verify against dataset/*_files.txt of the challenge repo.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
