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

BASE_URL = "https://raw.githubusercontent.com/TUMFTM/racetrack-database/master"


def download_file(url: str, output_path: Path, force: bool) -> Path:
    if output_path.exists() and not force:
        print(f"skip  {output_path} (exists)")
        return output_path
    output_path.parent.mkdir(parents=True, exist_ok=True)
    print(f"get   {url}")
    urllib.request.urlretrieve(url, output_path)
    return output_path


def main() -> None:
    parser = argparse.ArgumentParser(description="Download TUMFTM racetrack and raceline CSV files.")
    parser.add_argument("--output-dir", type=Path, default=Path("datasets"))
    parser.add_argument("--force", action="store_true")
    args = parser.parse_args()

    tracks_dir = args.output_dir / "racetracks"
    racelines_dir = args.output_dir / "racelines"
    tracks_dir.mkdir(parents=True, exist_ok=True)
    racelines_dir.mkdir(parents=True, exist_ok=True)

    for track_name in TRACKS:
        download_file(f"{BASE_URL}/tracks/{track_name}", tracks_dir / track_name, args.force)
        download_file(f"{BASE_URL}/racelines/{track_name}", racelines_dir / track_name, args.force)

    print(f"done  {args.output_dir.resolve()}")


if __name__ == "__main__":
    main()
