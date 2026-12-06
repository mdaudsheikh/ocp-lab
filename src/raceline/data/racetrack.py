from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd


@dataclass
class RaceTrack:
    """A racetrack centerline with left/right track widths.

    The underlying data is stored as a pandas DataFrame in ``.df`` with columns:
    - x_m: centerline x coordinate (meters)
    - y_m: centerline y coordinate (meters)
    - w_tr_right_m: distance from centerline to right track edge (meters)
    - w_tr_left_m: distance from centerline to left track edge (meters)

    Derived columns added by :meth:`from_csv`:
    - s_m: cumulative arc length along the centerline (meters)
    - ds_m: segment length to the next point (meters)
    """

    name: str
    source_path: Path
    df: pd.DataFrame

    @classmethod
    def from_csv(cls, csv_path: str | Path, name: str | None = None) -> "RaceTrack":
        path = Path(csv_path)
        track_name = name or path.stem

        df = pd.read_csv(path)
        # TUMFTM files use a header like "# x_m,y_m,w_tr_right_m,w_tr_left_m"
        df.columns = [column.replace("#", "").strip() for column in df.columns]

        required_columns = ["x_m", "y_m", "w_tr_right_m", "w_tr_left_m"]
        missing_columns = [column for column in required_columns if column not in df.columns]
        if missing_columns:
            raise ValueError(f"Missing required columns {missing_columns} in {path}")

        df = df[required_columns].astype(float).copy()

        # Arc-length parameterization along centerline (useful for optimization).
        dx = df["x_m"].diff().fillna(0.0)
        dy = df["y_m"].diff().fillna(0.0)
        segment_length_m = np.sqrt(dx**2 + dy**2)
        df["ds_m"] = segment_length_m
        df["s_m"] = segment_length_m.cumsum()

        return cls(name=track_name, source_path=path, df=df)

    @property
    def centerline_xy_m(self) -> np.ndarray:
        """Return centerline as an (N, 2) array of [x_m, y_m]."""
        return self.df[["x_m", "y_m"]].to_numpy(dtype=float)

    @property
    def track_width_m(self) -> np.ndarray:
        """Return total track width (left + right) per point."""
        return (self.df["w_tr_left_m"] + self.df["w_tr_right_m"]).to_numpy(dtype=float)

    @property
    def length_m(self) -> float:
        """Approximate centerline length in meters."""
        return float(self.df["s_m"].iloc[-1])

    def __len__(self) -> int:
        return len(self.df)
