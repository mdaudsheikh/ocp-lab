# %%
# ---
# jupyter:
#   jupytext:
#     text_representation:
#       extension: .py
#       format_name: percent
#       format_version: '1.3'
#   kernelspec:
#     display_name: Python 3
#     language: python
#     name: python3
# ---

# %% [markdown]
# # ocp-lab: F1TENTH Racetrack Dataset Demo
#
# This notebook loads the TUMFTM racetrack CSVs and makes interactive Plotly visualizations.
# It is intentionally light on logic: the goal is to understand the dataset and start building
# classes around the `.df` contract.

# %%
from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
import plotly.graph_objects as go
from plotly.subplots import make_subplots

from raceline.data import RaceTrack

# %%
# Resolve project root whether this is run from notebooks/ or project root.
NOTEBOOK_DIR = Path.cwd()
PROJECT_ROOT = NOTEBOOK_DIR.parent if NOTEBOOK_DIR.name == "notebooks" else NOTEBOOK_DIR
DATASET_DIR = PROJECT_ROOT / "datasets" / "racetracks"

print(f"Project root: {PROJECT_ROOT}")
print(f"Dataset dir:  {DATASET_DIR}")

# %% [markdown]
# ## Load one track
#
# Each CSV has centerline coordinates and left/right track widths:
# `x_m, y_m, w_tr_right_m, w_tr_left_m`.
# The `RaceTrack` class exposes the raw/derived table as `track.df`.

# %%
track = RaceTrack.from_csv(DATASET_DIR / "Monza.csv")
print(track.name)
print(f"points: {len(track)}")
print(f"length: {track.length_m:.1f} m")
track.df.head()

# %% [markdown]
# ## Quick schema / sanity checks

# %%
track.df.describe()

# %%
# Check that arc length is monotonic and widths are positive.
assert track.df["s_m"].is_monotonic_increasing
assert (track.df["w_tr_left_m"] > 0).all()
assert (track.df["w_tr_right_m"] > 0).all()
print("basic checks passed")

# %% [markdown]
# ## Build track boundaries (demo helper)
#
# We estimate the centerline normal from neighboring points, then offset by left/right widths.
# This is a demo helper; later it belongs in `raceline.geometry`.

# %%
def compute_track_boundaries(track_df: pd.DataFrame) -> pd.DataFrame:
    x = track_df["x_m"].to_numpy(dtype=float)
    y = track_df["y_m"].to_numpy(dtype=float)
    w_right = track_df["w_tr_right_m"].to_numpy(dtype=float)
    w_left = track_df["w_tr_left_m"].to_numpy(dtype=float)

    # Central differences for tangent direction.
    dx = np.gradient(x)
    dy = np.gradient(y)
    tangent_length = np.hypot(dx, dy)
    tangent_length = np.where(tangent_length == 0.0, 1.0, tangent_length)

    tx = dx / tangent_length
    ty = dy / tangent_length

    # Left normal in 2D is (-ty, tx). Right normal is (ty, -tx).
    nx_left = -ty
    ny_left = tx
    nx_right = ty
    ny_right = -tx

    boundaries_df = track_df.copy()
    boundaries_df["x_left_m"] = x + nx_left * w_left
    boundaries_df["y_left_m"] = y + ny_left * w_left
    boundaries_df["x_right_m"] = x + nx_right * w_right
    boundaries_df["y_right_m"] = y + ny_right * w_right
    return boundaries_df


boundaries_df = compute_track_boundaries(track.df)
boundaries_df.head()

# %% [markdown]
# ## Interactive track visualization
#
# Hover shows point index, coordinates, arc length, and widths.

# %%
def make_track_figure(track: RaceTrack) -> go.Figure:
    boundaries_df = compute_track_boundaries(track.df)

    fig = go.Figure()
    fig.add_trace(
        go.Scatter(
            x=boundaries_df["x_left_m"],
            y=boundaries_df["y_left_m"],
            mode="lines",
            name="left boundary",
            line=dict(color="#d62728", width=2),
            hoverinfo="skip",
        )
    )
    fig.add_trace(
        go.Scatter(
            x=boundaries_df["x_right_m"],
            y=boundaries_df["y_right_m"],
            mode="lines",
            name="right boundary",
            line=dict(color="#2ca02c", width=2),
            hoverinfo="skip",
        )
    )
    fig.add_trace(
        go.Scatter(
            x=boundaries_df["x_m"],
            y=boundaries_df["y_m"],
            mode="lines+markers",
            name="centerline",
            line=dict(color="#1f77b4", width=2),
            marker=dict(size=3),
            customdata=np.stack(
                [
                    boundaries_df.index.to_numpy(),
                    boundaries_df["s_m"].to_numpy(),
                    boundaries_df["w_tr_left_m"].to_numpy(),
                    boundaries_df["w_tr_right_m"].to_numpy(),
                ],
                axis=1,
            ),
            hovertemplate=(
                "idx=%{customdata[0]:.0f}<br>"
                "x=%{x:.2f} m<br>"
                "y=%{y:.2f} m<br>"
                "s=%{customdata[1]:.2f} m<br>"
                "w_left=%{customdata[2]:.2f} m<br>"
                "w_right=%{customdata[3]:.2f} m<br>"
                "<extra></extra>"
            ),
        )
    )

    fig.update_layout(
        title=f"{track.name} racetrack (centerline + boundaries)",
        xaxis_title="x [m]",
        yaxis_title="y [m]",
        yaxis_scaleanchor="x",
        yaxis_scaleratio=1,
        template="plotly_white",
        height=700,
        legend=dict(orientation="h"),
    )
    return fig


fig = make_track_figure(track)
fig.show()

# %% [markdown]
# ## Compare all downloaded tracks
#
# This gives a quick sense of scale/shape differences across tracks.

# %%
track_paths = sorted(DATASET_DIR.glob("*.csv"))
tracks = [RaceTrack.from_csv(path) for path in track_paths]
print(f"Loaded {len(tracks)} tracks")
tracks[:3]

# %%
summary_df = pd.DataFrame(
    [
        {
            "track": t.name,
            "points": len(t),
            "length_m": t.length_m,
            "mean_width_m": float(t.track_width_m.mean()),
            "min_width_m": float(t.track_width_m.min()),
            "max_width_m": float(t.track_width_m.max()),
        }
        for t in tracks
    ]
).sort_values("length_m", ascending=False)
summary_df

# %%
fig = make_subplots(rows=1, cols=1)
for t in tracks:
    fig.add_trace(
        go.Scatter(
            x=t.df["x_m"],
            y=t.df["y_m"],
            mode="lines",
            name=t.name,
            hovertemplate=f"{t.name}<br>x=%{{x:.1f}} m<br>y=%{{y:.1f}} m<extra></extra>",
        )
    )

fig.update_layout(
    title="All tracks (centerlines)",
    xaxis_title="x [m]",
    yaxis_title="y [m]",
    yaxis_scaleanchor="x",
    yaxis_scaleratio=1,
    template="plotly_white",
    height=750,
)
fig.show()

# %% [markdown]
# ## Track width profile
#
# Width is an important constraint input for raceline optimization.

# %%
selected_track = tracks[0]
width_fig = go.Figure()
width_fig.add_trace(
    go.Scatter(
        x=selected_track.df["s_m"],
        y=selected_track.df["w_tr_left_m"],
        mode="lines",
        name="left width [m]",
    )
)
width_fig.add_trace(
    go.Scatter(
        x=selected_track.df["s_m"],
        y=selected_track.df["w_tr_right_m"],
        mode="lines",
        name="right width [m]",
    )
)
width_fig.add_trace(
    go.Scatter(
        x=selected_track.df["s_m"],
        y=selected_track.track_width_m,
        mode="lines",
        name="total width [m]",
    )
)
width_fig.update_layout(
    title=f"{selected_track.name}: track width vs arc length",
    xaxis_title="arc length s [m]",
    yaxis_title="width [m]",
    template="plotly_white",
    height=450,
)
width_fig.show()

# %% [markdown]
# ## Next steps
#
# - Move boundary/normal computation into `src/raceline/geometry/`.
# - Add curvature estimation and a `RaceTrack` method that returns a richer geometry dataframe.
# - Define the raceline optimization decision variables in `architecture.md`.
# - Start with a tiny from-scratch QP/min-curvature solver in `src/raceline/micro_algorithms/`.
