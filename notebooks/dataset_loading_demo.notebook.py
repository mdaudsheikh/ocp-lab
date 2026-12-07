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
# # ocp-lab: Racetrack Trajectory Optimization
#
# This notebook introduces the dataset and the exact problem we are trying to solve.

# %% [markdown]
# ## The problem
#
# You are given a race track. The track is described by a **centerline** and a **track width**
# at every point along that centerline.
#
# Your job is to compute a **raceline**: a path a vehicle should follow through the track.
# A good raceline is not the centerline. It uses the full width of the track to make turns
# smoother and faster.
#
# There are two versions of this problem:
#
# 1. **Minimum-curvature raceline (geometric):**
#    Find a path inside the track boundaries whose curvature is as small as possible.
#    This is a geometry/optimization problem. It does not use a vehicle speed model.
#
# 2. **Minimum-lap-time trajectory (optimal control):**
#    Find a path and speed profile that minimize lap time while respecting vehicle limits
#    (acceleration/braking, tire friction, max speed, track boundaries).
#    This is a trajectory optimization / optimal control problem.
#
# The dataset gives you the track geometry. The benchmark gives you a reference
# minimum-curvature raceline to compare against.

# %% [markdown]
# ## What you are looking at
#
# Each track comes from the TUMFTM racetrack database. For each track we have two CSV files:
#
# **Track file** (`datasets/racetracks/<Track>.csv`)
# - `x_m`, `y_m`: centerline point coordinates in meters
# - `w_tr_right_m`: allowable distance from centerline to the right track edge (meters)
# - `w_tr_left_m`: allowable distance from centerline to the left track edge (meters)
#
# **Reference raceline file** (`datasets/racelines/<Track>.csv`)
# - `x_m`, `y_m`: a precomputed minimum-curvature raceline (reference benchmark)
#
# The centerline is a sequence of points. The track width tells you how far left/right a valid
# path may move away from that centerline. Any valid raceline must stay inside those bounds.

# %%
from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
import plotly.graph_objects as go
from plotly.subplots import make_subplots

from raceline.data.racetrack import RaceTrack

# %%
# Resolve project root whether this is run from notebooks/ or project root.
NOTEBOOK_DIR = Path.cwd()
PROJECT_ROOT = NOTEBOOK_DIR.parent if NOTEBOOK_DIR.name == "notebooks" else NOTEBOOK_DIR
DATASET_DIR = PROJECT_ROOT / "datasets" / "racetracks"
RACELINE_DIR = PROJECT_ROOT / "datasets" / "racelines"

print(f"Project root: {PROJECT_ROOT}")
print(f"Track dir:    {DATASET_DIR}")
print(f"Raceline dir: {RACELINE_DIR}")

# %% [markdown]
# ## Load one track
#
# `RaceTrack.from_csv(...)` loads the raw CSV into `track.df` and adds arc-length columns:
# - `s_m`: cumulative distance along the centerline
# - `ds_m`: distance between consecutive points
#
# `track.df` is the main data contract for the rest of the project.

# %%
track = RaceTrack.from_csv(DATASET_DIR / "Monza.csv")
print(track.name)
print(f"points: {len(track)}")
print(f"length: {track.length_m:.1f} m")
track.df.head()

# %% [markdown]
# ## Quick schema / sanity checks
#
# Before optimizing anything, the input data should be sane:
# - arc length increases monotonically
# - track widths are positive
# - coordinates/widths are finite

# %%
track.df.describe()

# %%
assert track.df["s_m"].is_monotonic_increasing
assert (track.df["w_tr_left_m"] > 0).all()
assert (track.df["w_tr_right_m"] > 0).all()
assert np.isfinite(track.df.to_numpy()).all()
print("basic checks passed")

# %% [markdown]
# ## Visualize the track
#
# The blue line is the centerline. Red/green lines are the left/right track boundaries.
# The boundaries define the **feasible region**: any valid raceline must stay between them.
#
# Hover over the centerline to inspect point index, arc length, and local widths.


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


def make_track_figure(track: RaceTrack, raceline_df: pd.DataFrame | None = None) -> go.Figure:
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

    if raceline_df is not None:
        fig.add_trace(
            go.Scatter(
                x=raceline_df["x_m"],
                y=raceline_df["y_m"],
                mode="lines",
                name="reference min-curvature raceline",
                line=dict(color="#ff7f0e", width=2, dash="dash"),
                hovertemplate="raceline<br>x=%{x:.2f} m<br>y=%{y:.2f} m<extra></extra>",
            )
        )

    fig.update_layout(
        title=f"{track.name} track",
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
# ## The optimization task (crystal clear)
#
# We choose a path by choosing how far to move from the centerline at each point.
#
# **Decision variables (geometric raceline):**
# - `n_i`: lateral offset at point `i` (meters), where `n_i = 0` means "stay on centerline"
#
# **Constraints:**
# - right boundary: `n_i <= w_tr_right_m(i)`
# - left boundary:  `n_i >= -w_tr_left_m(i)`
# - (later) smoothness / dynamics / friction constraints
#
# **Objective (minimum curvature):**
# - minimize total curvature (or squared curvature) of the resulting path
#
# In plain terms: *move the line left/right inside the track so corners become as gentle as possible.*
#
# For minimum lap time, we add speed/control variables:
# - variables: path offset `n_i`, speed `v_i`, acceleration `a_i` (and/or controls)
# - objective: minimize total time `sum(ds_i / v_i)`
# - constraints: track bounds + vehicle dynamics + traction/friction limits + speed limits
#
# In plain terms: *pick the fastest feasible path and speed profile without leaving the track
# or exceeding vehicle limits.*

# %% [markdown]
# ## Reference benchmark: minimum-curvature raceline
#
# The TUMFTM dataset includes a reference minimum-curvature raceline for each track.
# This is the baseline/benchmark to compare against for the geometric problem.


# %%
def load_raceline_csv(csv_path: str | Path) -> pd.DataFrame:
    path = Path(csv_path)
    raceline_df = pd.read_csv(path)
    raceline_df.columns = [column.replace("#", "").strip() for column in raceline_df.columns]
    return raceline_df[["x_m", "y_m"]].astype(float).copy()


raceline_df = load_raceline_csv(RACELINE_DIR / "Monza.csv")
raceline_df.head()

# %%
fig = make_track_figure(track, raceline_df=raceline_df)
fig.show()

# %% [markdown]
# ## Benchmarks (current targets to beat)
#
# The numbers below define what "good" means for this project.


# %%
def path_length_m(xy_m: np.ndarray) -> float:
    deltas = np.diff(xy_m, axis=0)
    return float(np.hypot(deltas[:, 0], deltas[:, 1]).sum())


def curvature_stats(xy_m: np.ndarray) -> dict[str, float]:
    # Simple discrete curvature estimate for benchmarking/visual checks.
    x = xy_m[:, 0]
    y = xy_m[:, 1]
    dx = np.gradient(x)
    dy = np.gradient(y)
    ddx = np.gradient(dx)
    ddy = np.gradient(dy)
    denom = (dx**2 + dy**2) ** 1.5
    denom = np.where(denom == 0.0, np.nan, denom)
    kappa = (dx * ddy - dy * ddx) / denom
    abs_kappa = np.abs(kappa)
    return {
        "mean_abs_curvature_1_per_m": float(np.nanmean(abs_kappa)),
        "p95_abs_curvature_1_per_m": float(np.nanquantile(abs_kappa, 0.95)),
        "max_abs_curvature_1_per_m": float(np.nanmax(abs_kappa)),
        "curvature_l2": float(np.sqrt(np.nansum(kappa**2))),
    }


centerline_xy = track.centerline_xy_m
raceline_xy = raceline_df[["x_m", "y_m"]].to_numpy(dtype=float)

benchmark_df = pd.DataFrame(
    [
        {
            "path": "centerline (baseline)",
            "length_m": path_length_m(centerline_xy),
            **curvature_stats(centerline_xy),
        },
        {
            "path": "reference min-curvature raceline",
            "length_m": path_length_m(raceline_xy),
            **curvature_stats(raceline_xy),
        },
    ]
)
benchmark_df

# %% [markdown]
# ### Benchmark levels
#
# **Level 1 — Feasible geometry (must pass)**
# - 0 boundary violations (raceline stays inside left/right limits)
# - No NaNs / broken points
# - Closed/smooth path (no jumps)
#
# **Level 2 — Match the reference (strong)**
# - Reproduce a minimum-curvature raceline close to the TUMFTM reference
# - Curvature L2 / p95 / max comparable to or better than reference (same discretization)
# - Path length and shape visually consistent on all tracks
#
# **Level 3 — Elite (beat it)**
# - Lower total curvature cost than the reference under the same constraints
# - Faster solve time with stable convergence across all 8 tracks
# - Extend to minimum-lap-time trajectory (speed profile + vehicle/friction constraints)
# - Beat min-curvature lap time with a feasible min-time solution
#
# The immediate target is **Level 2** on Monza, then generalize to all downloaded tracks.

# %% [markdown]
# ## Compare all downloaded tracks

# %%
track_paths = sorted(DATASET_DIR.glob("*.csv"))
tracks = [RaceTrack.from_csv(path) for path in track_paths]
print(f"Loaded {len(tracks)} tracks")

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
# Width is the constraint budget. Wider sections give the optimizer more room to cut corners;
# narrow sections force the path back toward the centerline.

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
# ## Animated benchmark (centerline vs reference raceline)
#
# This animation shows a simple "car" marker moving along two paths:
# - centerline (baseline)
# - reference minimum-curvature raceline (benchmark)
#
# To make the motion realistic, speed is limited by a simple model:
# - max speed limit
# - lateral acceleration limit in corners: `v <= sqrt(a_lat_max / |kappa|)`
# - simple forward/backward acceleration/brake limits
#
# This is not a full vehicle simulator. It is a clear benchmark visualization:
# if your trajectory is better, your car should complete a lap faster under the same model.

# %%
def estimate_curvature(xy_m: np.ndarray) -> np.ndarray:
    x = xy_m[:, 0]
    y = xy_m[:, 1]
    dx = np.gradient(x)
    dy = np.gradient(y)
    ddx = np.gradient(dx)
    ddy = np.gradient(dy)
    denom = (dx**2 + dy**2) ** 1.5
    denom = np.where(denom == 0.0, np.nan, denom)
    return (dx * ddy - dy * ddx) / denom


def cumulative_distance_m(xy_m: np.ndarray) -> np.ndarray:
    deltas = np.diff(xy_m, axis=0)
    seg = np.hypot(deltas[:, 0], deltas[:, 1])
    return np.concatenate([[0.0], np.cumsum(seg)])


def speed_profile_mps(
    xy_m: np.ndarray,
    v_max_mps: float = 80.0,
    a_lat_max_mps2: float = 12.0,
    a_accel_mps2: float = 5.0,
    a_brake_mps2: float = 8.0,
) -> np.ndarray:
    kappa = estimate_curvature(xy_m)
    radius_limit = np.sqrt(a_lat_max_mps2 / np.maximum(np.abs(kappa), 1e-6))
    v = np.minimum(v_max_mps, radius_limit)
    v = np.clip(v, 5.0, v_max_mps)

    ds = np.diff(cumulative_distance_m(xy_m))
    ds = np.where(ds == 0.0, 1e-6, ds)

    # Forward pass (acceleration limit)
    for i in range(len(v) - 1):
        v[i + 1] = min(v[i + 1], np.sqrt(max(v[i] ** 2 + 2 * a_accel_mps2 * ds[i], 0.0)))
    # Backward pass (braking limit)
    for i in range(len(v) - 2, -1, -1):
        v[i] = min(v[i], np.sqrt(max(v[i + 1] ** 2 + 2 * a_brake_mps2 * ds[i], 0.0)))
    return v


def travel_time_s(xy_m: np.ndarray, v_mps: np.ndarray) -> np.ndarray:
    s = cumulative_distance_m(xy_m)
    ds = np.diff(s)
    v_mid = np.maximum(0.5 * (v_mps[:-1] + v_mps[1:]), 1e-3)
    dt = ds / v_mid
    t = np.concatenate([[0.0], np.cumsum(dt)])
    return t


def interpolate_position(xy_m: np.ndarray, t_s: np.ndarray, t_query_s: float) -> np.ndarray:
    s = cumulative_distance_m(xy_m)
    s_query = np.interp(t_query_s, t_s, s)
    x = np.interp(s_query, s, xy_m[:, 0])
    y = np.interp(s_query, s, xy_m[:, 1])
    return np.array([x, y])


# Benchmark vehicle model (simple, transparent)
V_MAX_MPS = 80.0
A_LAT_MAX_MPS2 = 12.0
A_ACCEL_MPS2 = 5.0
A_BRAKE_MPS2 = 8.0

centerline_xy = track.centerline_xy_m
raceline_xy = raceline_df[["x_m", "y_m"]].to_numpy(dtype=float)

v_center = speed_profile_mps(centerline_xy, V_MAX_MPS, A_LAT_MAX_MPS2, A_ACCEL_MPS2, A_BRAKE_MPS2)
v_race = speed_profile_mps(raceline_xy, V_MAX_MPS, A_LAT_MAX_MPS2, A_ACCEL_MPS2, A_BRAKE_MPS2)
t_center = travel_time_s(centerline_xy, v_center)
t_race = travel_time_s(raceline_xy, v_race)

print(f"Centerline lap time (simple model): {t_center[-1]:.2f} s")
print(f"Reference raceline lap time (simple model): {t_race[-1]:.2f} s")
print(f"Delta: {t_center[-1] - t_race[-1]:.2f} s faster for reference raceline")

# %%
# Build animation frames (fixed time step)
boundaries_df = compute_track_boundaries(track.df)
lap_time_s = max(t_center[-1], t_race[-1])
dt_frame_s = 1.0  # 1 second per frame for smooth but lightweight playback
frame_times_s = np.arange(0.0, lap_time_s + dt_frame_s, dt_frame_s)

frames = []
for frame_time_s in frame_times_s:
    tc = min(float(frame_time_s), float(t_center[-1]))
    tr = min(float(frame_time_s), float(t_race[-1]))
    p_center = interpolate_position(centerline_xy, t_center, tc)
    p_race = interpolate_position(raceline_xy, t_race, tr)

    frames.append(
        go.Frame(
            name=f"{frame_time_s:.0f}",
            data=[
                go.Scatter(x=boundaries_df["x_left_m"], y=boundaries_df["y_left_m"], mode="lines", line=dict(color="#d62728", width=2), name="left boundary", hoverinfo="skip"),
                go.Scatter(x=boundaries_df["x_right_m"], y=boundaries_df["y_right_m"], mode="lines", line=dict(color="#2ca02c", width=2), name="right boundary", hoverinfo="skip"),
                go.Scatter(x=centerline_xy[:, 0], y=centerline_xy[:, 1], mode="lines", line=dict(color="#1f77b4", width=2), name="centerline", hoverinfo="skip"),
                go.Scatter(x=raceline_xy[:, 0], y=raceline_xy[:, 1], mode="lines", line=dict(color="#ff7f0e", width=2, dash="dash"), name="reference raceline", hoverinfo="skip"),
                go.Scatter(x=[p_center[0]], y=[p_center[1]], mode="markers+text", marker=dict(size=12, color="#1f77b4", symbol="circle"), text=["car (centerline)"], textposition="top center", name="car (centerline)"),
                go.Scatter(x=[p_race[0]], y=[p_race[1]], mode="markers+text", marker=dict(size=12, color="#ff7f0e", symbol="diamond"), text=["car (reference)"], textposition="bottom center", name="car (reference)"),
            ],
            layout=go.Layout(title_text=(
                f"{track.name} benchmark animation | "
                f"t={frame_time_s:>5.1f}s | "
                f"centerline={min(frame_time_s,t_center[-1]):.1f}s / {t_center[-1]:.1f}s | "
                f"reference={min(frame_time_s,t_race[-1]):.1f}s / {t_race[-1]:.1f}s"
            )),
        )
    )

fig = go.Figure(
    data=frames[0].data,
    frames=frames,
    layout=go.Layout(
        title=f"{track.name} benchmark animation",
        xaxis_title="x [m]",
        yaxis_title="y [m]",
        yaxis=dict(scaleanchor="x", scaleratio=1),
        template="plotly_white",
        height=760,
        legend=dict(orientation="h"),
        updatemenus=[
            dict(
                type="buttons",
                showactive=False,
                x=0.0,
                y=1.08,
                xanchor="left",
                yanchor="top",
                buttons=[
                    dict(label="Play", method="animate", args=[None, {"frame": {"duration": 40, "redraw": True}, "fromcurrent": True, "transition": {"duration": 0}}]),
                    dict(label="Pause", method="animate", args=[[None], {"frame": {"duration": 0, "redraw": False}, "mode": "immediate", "transition": {"duration": 0}}]),
                ],
            )
        ],
        sliders=[
            dict(
                steps=[
                    dict(method="animate", args=[[f.name], {"mode": "immediate", "frame": {"duration": 0, "redraw": True}, "transition": {"duration": 0}}], label=f.name)
                    for f in frames
                ],
                active=0,
                x=0.1,
                y=0,
                len=0.9,
            )
        ],
    ),
)
fig.show()

# %% [markdown]
# **How to read this:**
# - The two cars start at the same time.
# - If one car finishes earlier, that path is faster under this same vehicle model.
# - The reference raceline should beat the centerline. Your solution should aim to match or beat the reference.
