"""Download the TMDB 5000 Movie Dataset (movies + credits) into data/raw/.

Supports two sources:
1. Official Kaggle API (if kaggle credentials are configured).
2. Public GitHub mirror URLs for zero-config setup.

Usage:
    python scripts/download_dataset.py
    python scripts/download_dataset.py --source kaggle
    python scripts/download_dataset.py --source mirror
"""

from __future__ import annotations

import argparse
import shutil
import subprocess
import sys
from pathlib import Path
from urllib.request import Request, urlopen

PROJECT_ROOT = Path(__file__).resolve().parent.parent
RAW_DIR = PROJECT_ROOT / "data" / "raw"

MIRROR_URLS = {
    "tmdb_5000_movies.csv": [
        "https://raw.githubusercontent.com/noahjett/Movie-Goodreads-Analysis/master/tmdb_5000_movies.csv",
        "https://raw.githubusercontent.com/rengalv/Movies-Data-Analysis-Grab-a-Popcorn/master/tmdb_5000_movies.csv",
    ],
    "tmdb_5000_credits.csv": [
        "https://raw.githubusercontent.com/noahjett/Movie-Goodreads-Analysis/master/tmdb_5000_credits.csv",
    ],
}


def download_file(url: str, destination: Path) -> None:
    """Stream a remote file to disk with a simple progress report."""
    req = Request(url, headers={"User-Agent": "movie-recommendation-system/1.0"})
    with urlopen(req, timeout=120) as response:
        total = response.headers.get("Content-Length")
        total_bytes = int(total) if total else None
        downloaded = 0
        temp_path = destination.with_suffix(destination.suffix + ".part")

        with open(temp_path, "wb") as out_file:
            while chunk := response.read(1024 * 256):
                out_file.write(chunk)
                downloaded += len(chunk)
                if total_bytes:
                    pct = downloaded / total_bytes * 100
                    print(f"\r  Downloading {destination.name}: {pct:5.1f}% ({downloaded / 1e6:.1f} MB)", end="", flush=True)
                else:
                    print(f"\r  Downloading {destination.name}: {downloaded / 1e6:.1f} MB", end="", flush=True)

        temp_path.replace(destination)
    print(f"\r  Saved {destination.name} ({destination.stat().st_size / 1e6:.2f} MB)          ")


def download_from_mirror(force: bool = False) -> bool:
    """Download both TMDB 5000 CSV files from public mirror URLs."""
    RAW_DIR.mkdir(parents=True, exist_ok=True)
    all_ok = True

    for filename, urls in MIRROR_URLS.items():
        dest = RAW_DIR / filename
        if dest.exists() and dest.stat().st_size > 100_000 and not force:
            print(f"  [skip] {filename} already exists ({dest.stat().st_size / 1e6:.2f} MB)")
            continue

        downloaded = False
        for url in urls:
            try:
                print(f"Trying {url}")
                download_file(url, dest)
                downloaded = True
                break
            except Exception as exc:
                print(f"\n  [warn] Failed from {url}: {exc}")

        if not downloaded:
            print(f"  [error] Could not download {filename} from any mirror.")
            all_ok = False

    return all_ok


def download_from_kaggle() -> bool:
    """Download dataset using the Kaggle CLI (`tmdb/tmdb-movie-metadata`)."""
    kaggle_bin = shutil.which("kaggle")
    if not kaggle_bin:
        print("  [error] `kaggle` CLI not found. Install with `pip install kaggle`.")
        return False

    RAW_DIR.mkdir(parents=True, exist_ok=True)
    cmd = [
        kaggle_bin,
        "datasets",
        "download",
        "-d",
        "tmdb/tmdb-movie-metadata",
        "-p",
        str(RAW_DIR),
        "--unzip",
    ]
    print("Running:", " ".join(cmd))
    result = subprocess.run(cmd, check=False)
    return result.returncode == 0


def main() -> int:
    parser = argparse.ArgumentParser(description="Download TMDB 5000 Movie Dataset.")
    parser.add_argument(
        "--source",
        choices=["auto", "mirror", "kaggle"],
        default="auto",
        help="Download source (default: auto).",
    )
    parser.add_argument("--force", action="store_true", help="Re-download existing files.")
    args = parser.parse_args()

    if args.source == "kaggle":
        ok = download_from_kaggle()
    elif args.source == "mirror":
        ok = download_from_mirror(force=args.force)
    else:
        ok = download_from_mirror(force=args.force)
        if not ok:
            print("\nFalling back to Kaggle CLI...")
            ok = download_from_kaggle()

    if ok:
        print("\nDataset ready in:", RAW_DIR)
        print("Next step: python scripts/train_model.py")
        return 0

    print("\nDataset download failed. Manual download link:")
    print("  https://www.kaggle.com/datasets/tmdb/tmdb-movie-metadata")
    print(f"Place tmdb_5000_movies.csv and tmdb_5000_credits.csv inside: {RAW_DIR}")
    return 1


if __name__ == "__main__":
    sys.exit(main())
