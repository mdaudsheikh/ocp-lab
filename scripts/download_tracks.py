#!/usr/bin/env python3
from __future__ import annotations

import argparse
import urllib.request
from pathlib import Path

TRACKS = [
    "Budapest.csv",
    "Monza.csv",
    "Silverstone.csv",
    "Spa.csv",
    "Spielberg.csv",
    "Austin.csv",
    "Catalunya.csv",
    "Suzuka.csv",
]

BASE_URL = "https://raw.githubusercontent.com/TUMFTM/racetrack-database/master/tracks"


def download_track(track_name: str, output_directory: Path, force: bool) -> Path:
    output_path = output_directory / track_name
    if output_path.exists() and not force:
        print(f"skip  {output_path} (exists)")
        return output_path
    url = f"{BASE_URL}/{track_name}"
    print(f"get   {url}")
    urllib.request.urlretrieve(url, output_path)
    return output_path


def main() -> None:
    parser = argparse.ArgumentParser(description="Download TUMFTM racetrack CSV files.")
    parser.add_argument("--output-dir", type=Path, default=Path("datasets/racetracks"))
    parser.add_argument("--force", action="store_true")
    parser.add_argument("--all", action="store_true", help="Download a default set of tracks")
    args = parser.parse_args()

    args.output_dir.mkdir(parents=True, exist_ok=True)
    for track_name in TRACKS:
        download_track(track_name, args.output_dir, args.force)

    print(f"done  {args.output_dir.resolve()}")


if __name__ == "__main__":
    main()
