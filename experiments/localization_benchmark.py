"""Benchmark odometry, a classic EKF and a self-calibrating EKF on the PyBullet robot.

Writes figures, a CSV of every run and a Markdown summary to ``docs/``:

1. Nominal mission (two laps, 10 Hz LiDAR), five seeds, four localisation set-ups:
   ground truth (oracle), odometry only, classic 3-state EKF, self-calibrating 5-state EKF.
2. Consistency of the self-calibrating EKF: errors with +-3 sigma bounds and NEES.
3. LiDAR outage (no measurements for 10 s): classic vs self-calibrating EKF.
4. Learned encoder scale factors.
5. Scale-error sweep: classic vs self-calibrating EKF as the left/right encoder mismatch grows,
   with the same LiDAR outage, so the hypothesis is tested over a range, not at one point.
6. A 3D render of the scene from PyBullet.

Usage (from the repository root, inside the conda environment):
    python experiments/localization_benchmark.py
"""

from __future__ import annotations

import csv
import logging
import math
import statistics
import sys
from dataclasses import asdict, dataclass, replace
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from amr.geometry import Pose, normalize_angle  # noqa: E402
from amr.mission import (  # noqa: E402
    NEES_BOUNDS_3DOF_95,
    LocalizationMode,
    MissionConfig,
    MissionResult,
    run_mission,
    square_loop_path,
)
from amr.odometry import OdometryConfig  # noqa: E402
from amr.world import World, WorldConfig  # noqa: E402

LOG = logging.getLogger("localization_benchmark")
OUT_DIR = Path(__file__).resolve().parents[1] / "docs"
SEEDS = range(5)
OUTAGE = (20.0, 30.0)
SWEEP_MISMATCH = (0.0, 0.01, 0.02, 0.03, 0.04, 0.06)  # left/right encoder mismatch, split -e/2, +e/2

# Fixed categorical slots of the validated reference palette (light surface).
TRUTH, BLUE, ORANGE, AQUA = "#191919", "#257de0", "#f47230", "#00b894"
INK_2, GRID, REF, LANDMARK = "#666666", "#e6e6e6", "#9c9c9c", "#f2a600"


@dataclass(frozen=True)
class Setup:
    label: str
    mode: LocalizationMode
    calibrate: bool
    colour: str


SETUPS = (
    Setup("Ground truth (oracle)", LocalizationMode.GROUND_TRUTH, True, TRUTH),
    Setup("Odometry only", LocalizationMode.ODOMETRY, True, ORANGE),
    Setup("EKF, 3-state", LocalizationMode.EKF, False, AQUA),
    Setup("EKF, self-calibrating", LocalizationMode.EKF, True, BLUE),
)


def _style() -> None:
    plt.rcParams.update(
        {
            "figure.dpi": 110,
            "savefig.dpi": 140,
            "font.size": 10,
            "axes.edgecolor": INK_2,
            "axes.titlesize": 11,
            "axes.titleweight": "bold",
            "axes.grid": True,
            "grid.color": GRID,
            "grid.linewidth": 0.8,
            "axes.spines.top": False,
            "axes.spines.right": False,
            "xtick.color": INK_2,
            "ytick.color": INK_2,
            "lines.linewidth": 2.0,
            "legend.frameon": False,
        }
    )


def _save(fig, name: str) -> None:
    fig.tight_layout()
    fig.savefig(OUT_DIR / name, facecolor="white")
    plt.close(fig)
    LOG.info("wrote %s", OUT_DIR / name)


def _row(experiment: str, setup: Setup, seed: int, result: MissionResult) -> dict:
    """One CSV row; ``driving_error`` is the RMS error of the estimator that steers the robot."""
    m = result.metrics
    driving = {
        LocalizationMode.GROUND_TRUTH: 0.0,
        LocalizationMode.ODOMETRY: m.rms_position_error_odometry,
        LocalizationMode.EKF: m.rms_position_error_ekf,
    }[setup.mode]
    return {
        "experiment": experiment,
        "setup": setup.label,
        "seed": seed,
        "driving_error": driving,
        **asdict(m),
    }


def measure_rolling_factor() -> float:
    """Ground speed / encoder rim speed on a straight run: the simulator's physical rolling factor."""
    world = World(WorldConfig(room_half_size=20.0), Pose(0.0, 0.0, 0.0))
    try:
        world.drive(0.4, 0.4)
        world.step_for(1.0)
        start = world.true_pose()
        world.step_for(5.0)
        end = world.true_pose()
        left, right = world.wheel_speeds()
    finally:
        world.close()
    return math.hypot(end.x - start.x, end.y - start.y) / 5.0 / ((left + right) / 2)


def _run(setup: Setup, seed: int, **overrides) -> MissionResult:
    config = replace(MissionConfig(), estimate_wheel_scale=setup.calibrate, **overrides)
    return run_mission(config, setup.mode, seed)


# --------------------------------------------------------------------------- drawing helpers
def _draw_map(ax, config: MissionConfig) -> None:
    h = config.room_half_size
    ax.plot([-h, h, h, -h, -h], [-h, -h, h, h, -h], color=INK_2, lw=3)
    for x, y in config.landmarks:
        ax.add_patch(plt.Circle((x, y), 0.1, color=LANDMARK, zorder=3))
    path = square_loop_path(config.loop_half_size, 1)
    ax.plot(*zip(*path.points, strict=True), color=REF, lw=2.5, ls="--", label="Reference path")
    ax.set_aspect("equal")
    ax.set_xlim(-h - 0.2, h + 0.2)
    ax.set_ylim(-h - 0.2, h + 0.2)
    ax.set_xlabel("x (m)")


def _position_errors(xs, ys, result: MissionResult) -> list[float]:
    return [math.hypot(a - c, b - d) for a, b, c, d in zip(xs, ys, result.true_x, result.true_y, strict=True)]


# --------------------------------------------------------------------------- experiments
def experiment_nominal(rows: list[dict]) -> dict[str, MissionResult]:
    first: dict[str, MissionResult] = {}
    for setup in SETUPS:
        for seed in SEEDS:
            result = _run(setup, seed)
            rows.append(_row("nominal", setup, seed, result))
            first.setdefault(setup.label, result)
    config = MissionConfig()

    fig, axes = plt.subplots(1, 2, figsize=(12, 6))
    for ax, label, estimate in (
        (axes[0], "Odometry only", "odom"),
        (axes[1], "EKF, self-calibrating", "ekf"),
    ):
        r = first[label]
        _draw_map(ax, config)
        ax.plot(r.true_x, r.true_y, color=TRUTH, lw=1.6, label="True trajectory")
        ax.plot(
            getattr(r, f"{estimate}_x"),
            getattr(r, f"{estimate}_y"),
            color=BLUE,
            lw=1.6,
            ls=":",
            label="What the robot believes",
        )
        ax.set_title(f"Driven by: {label}", loc="left")
    axes[0].set_ylabel("y (m)")
    axes[0].legend(loc="upper left", fontsize=8)
    _save(fig, "trajectories.png")

    fig, ax = plt.subplots(figsize=(10, 4.2))
    odom = first["EKF, self-calibrating"]
    ax.semilogy(
        odom.time, _position_errors(odom.odom_x, odom.odom_y, odom), color=ORANGE, label="Odometry only"
    )
    for label, colour in (("EKF, 3-state", AQUA), ("EKF, self-calibrating", BLUE)):
        r = first[label]
        ax.semilogy(r.time, _position_errors(r.ekf_x, r.ekf_y, r), color=colour, label=label, lw=1.4)
    ax.set(xlabel="time (s)", ylabel="position error (m, log scale)")
    ax.set_title("Localisation error over two laps (same seed)", loc="left")
    ax.legend(fontsize=8)
    _save(fig, "position_error.png")
    return first


def experiment_consistency(result: MissionResult) -> None:
    t = result.time
    errors = (
        np.array(result.true_x) - np.array(result.ekf_x),
        np.array(result.true_y) - np.array(result.ekf_y),
        np.array([normalize_angle(a - b) for a, b in zip(result.true_theta, result.ekf_theta, strict=True)]),
    )
    sigma = np.array(result.ekf_std)
    fig, axes = plt.subplots(4, 1, figsize=(10, 9), sharex=True)
    for i, (ax, name, scale, unit) in enumerate(
        zip(axes[:3], ("x", "y", "θ"), (1000, 1000, 180 / math.pi), ("mm", "mm", "deg"), strict=True)
    ):
        ax.fill_between(
            t, -3 * sigma[:, i] * scale, 3 * sigma[:, i] * scale, color=GRID, label="±3σ (filter)"
        )
        ax.plot(t, errors[i] * scale, color=BLUE, lw=1.0, label="true error")
        ax.set_ylabel(f"{name} error ({unit})")
    axes[0].legend(loc="upper right", fontsize=8, ncol=2)
    axes[0].set_title("Self-calibrating EKF: estimation error inside its own ±3σ bounds", loc="left")
    low, high = NEES_BOUNDS_3DOF_95
    axes[3].semilogy(t, result.nees, color=BLUE, lw=0.8)
    axes[3].axhspan(low, high, color=GRID, zorder=0, label="95 % χ²(3) bounds")
    axes[3].axhline(3.0, color=INK_2, lw=1, ls="--", label="expected value 3")
    axes[3].set(xlabel="time (s)", ylabel="NEES")
    axes[3].legend(loc="upper right", fontsize=8, ncol=2)
    _save(fig, "consistency.png")


def experiment_outage(rows: list[dict]) -> None:
    fig, (ax_e, ax_s) = plt.subplots(1, 2, figsize=(12, 4.2))
    for setup in SETUPS[2:]:
        runs = [_run(setup, seed, lidar_outage=OUTAGE) for seed in SEEDS]
        for seed, run in zip(SEEDS, runs, strict=True):
            rows.append(_row("outage", setup, seed, run))
        r = runs[0]  # plotted
        ax_e.semilogy(r.time, _position_errors(r.ekf_x, r.ekf_y, r), color=setup.colour, label=setup.label)
        sigma = [math.hypot(sx, sy) for sx, sy, _ in r.ekf_std]
        ax_s.semilogy(r.time, sigma, color=setup.colour, label=setup.label)
    for ax in (ax_e, ax_s):
        ax.axvspan(*OUTAGE, color=GRID, zorder=0, label="LiDAR outage")
        ax.set_xlabel("time (s)")
    ax_e.set(ylabel="true position error (m)")
    ax_e.set_title("True error: the 3-state filter never recovers", loc="left")
    ax_s.set(ylabel="filter's own position σ (m)")
    ax_s.set_title("Claimed uncertainty", loc="left")
    ax_e.legend(fontsize=8)
    _save(fig, "outage.png")


def experiment_calibration(result: MissionResult, rolling: float) -> None:
    c_left = [c[0] for c in result.wheel_scale]
    c_right = [c[1] for c in result.wheel_scale]
    fig, ax = plt.subplots(figsize=(8, 3.8))
    ax.plot(result.time, c_left, color=BLUE, label="c_left (estimated)")
    ax.plot(result.time, c_right, color=ORANGE, label="c_right (estimated)")
    ax.axhline(rolling / 0.99, color=BLUE, lw=1, ls="--", label=f"expected: {rolling:.3f} / 0.99")
    ax.axhline(rolling / 1.02, color=ORANGE, lw=1, ls="--", label=f"expected: {rolling:.3f} / 1.02")
    ax.set(xlabel="time (s)", ylabel="scale factor")
    ax.set_title("Encoder scale factors learned online", loc="left")
    ax.legend(fontsize=8, ncol=2)
    _save(fig, "calibration.png")


def _sweep_odometry(mismatch: float) -> OdometryConfig:
    return replace(MissionConfig().odometry, left_scale_error=-mismatch / 2, right_scale_error=mismatch / 2)


def _peak_outage_error(result: MissionResult) -> float:
    """Largest true EKF position error from the start of the outage to 5 s after it."""
    errors = _position_errors(result.ekf_x, result.ekf_y, result)
    window = [e for t, e in zip(result.time, errors, strict=True) if OUTAGE[0] <= t <= OUTAGE[1] + 5.0]
    return max(window)


def experiment_scale_sweep(rows: list[dict]) -> None:
    stats: dict[str, dict[str, list[tuple[float, float]]]] = {}
    for setup in SETUPS[2:]:
        per_metric: dict[str, list[tuple[float, float]]] = {"peak": [], "anees": []}
        for mismatch in SWEEP_MISMATCH:
            runs = [
                _run(setup, seed, lidar_outage=OUTAGE, odometry=_sweep_odometry(mismatch)) for seed in SEEDS
            ]
            for seed, run in zip(SEEDS, runs, strict=True):
                row = _row(f"scale sweep {mismatch:.0%}", setup, seed, run)
                rows.append({**row, "peak_outage_error": _peak_outage_error(run)})
            peaks = [_peak_outage_error(r) for r in runs]
            anees = [r.metrics.anees for r in runs]
            per_metric["peak"].append((statistics.mean(peaks), statistics.stdev(peaks)))
            per_metric["anees"].append((statistics.mean(anees), statistics.stdev(anees)))
            LOG.info(
                "sweep %s %.0f%%: peak %.3f m, ANEES %.1f",
                setup.label,
                mismatch * 100,
                statistics.mean(peaks),
                statistics.mean(anees),
            )
        stats[setup.label] = per_metric

    x = [m * 100 for m in SWEEP_MISMATCH]
    fig, (ax_p, ax_n) = plt.subplots(1, 2, figsize=(12, 4.4))
    for setup in SETUPS[2:]:
        for ax, key in ((ax_p, "peak"), (ax_n, "anees")):
            means = [m for m, _ in stats[setup.label][key]]
            stds = [s for _, s in stats[setup.label][key]]
            ax.errorbar(
                x,
                means,
                yerr=stds,
                color=setup.colour,
                marker="o",
                markersize=7,
                capsize=3,
                label=setup.label,
            )
    ax_p.set_yscale("log")
    ax_p.set(xlabel="left/right encoder mismatch (%)", ylabel="peak true position error (m, log)")
    ax_p.set_title("Error during a 10 s LiDAR outage", loc="left")
    ax_n.set_yscale("log")
    ax_n.axhline(3.0, color=INK_2, lw=1, ls="--", label="consistent filter (ANEES = 3)")
    ax_n.set(xlabel="left/right encoder mismatch (%)", ylabel="ANEES (log)")
    ax_n.set_title("Consistency over the whole mission", loc="left")
    ax_n.legend(fontsize=8)
    fig.text(
        0.01,
        0.005,
        f"Mean ± std over {len(SEEDS)} seeds. Mismatch split as -e/2 (left), +e/2 (right).",
        fontsize=8,
        color=INK_2,
    )
    _save(fig, "scale_sweep.png")


def render_scene() -> None:
    config = MissionConfig()
    path = square_loop_path(config.loop_half_size, 1)
    x, y, heading = path.point_at(path.length * 0.07)
    world = World(
        WorldConfig(room_half_size=config.room_half_size, landmarks=config.landmarks), Pose(x, y, heading)
    )
    try:
        world.step_for(0.3)
        rgba = np.reshape(
            np.asarray(
                world.render(1280, 720, eye=(3.6, -5.2, 4.2), target=(0.0, -0.3, 0.0)), dtype=np.uint8
            ),
            (720, 1280, 4),
        )
    finally:
        world.close()
    plt.imsave(OUT_DIR / "scene.png", rgba[:, :, :3])
    LOG.info("wrote %s", OUT_DIR / "scene.png")


# --------------------------------------------------------------------------- outputs
def _fmt(value: float) -> str:
    return f"{value:,.0f}" if abs(value) >= 100 else f"{value:.3g}"


def _mean_std(values: list[float]) -> str:
    if len(values) == 1:
        return _fmt(values[0])
    return f"{_fmt(statistics.mean(values))} ± {_fmt(statistics.stdev(values))}"


def write_outputs(rows: list[dict]) -> None:
    with open(OUT_DIR / "results.csv", "w", newline="", encoding="utf-8") as handle:
        fieldnames = list(dict.fromkeys(key for row in rows for key in row))
        writer = csv.DictWriter(handle, fieldnames=fieldnames, restval="")
        writer.writeheader()
        writer.writerows(rows)
    lines = [
        "# Localisation benchmark results",
        "",
        "Generated by `experiments/localization_benchmark.py`. Mean ± std over seeds. Errors in mm.",
        "Localisation RMS: error of the estimator that steers the robot (odometry or EKF). Arrival error:",
        "true distance to the goal when the robot believes it has arrived. Filter columns only for EKF",
        "set-ups.",
        "",
        "| Experiment | Set-up | Seeds | Localisation RMS | Arrival error | Cross-track RMS | ANEES "
        "| NEES in 95 % bounds | Rejected updates |",
        "|---|---|---|---|---|---|---|---|---|",
    ]
    groups: dict[tuple[str, str], list[dict]] = {}
    for row in rows:
        groups.setdefault((row["experiment"], row["setup"]), []).append(row)
    for (experiment, setup), group in groups.items():

        def col(key: str, scale: float = 1.0, group: list[dict] = group) -> str:
            return _mean_std([g[key] * scale for g in group])

        is_ekf = setup.startswith("EKF")
        filter_cols = (
            f"{col('anees')} | {col('nees_in_bounds')} | {col('rejected_updates')}" if is_ekf else "— | — | —"
        )
        localisation = "— (exact)" if setup.startswith("Ground") else col("driving_error", 1000)
        lines.append(
            f"| {experiment} | {setup} | {len(group)} | {localisation} | {col('arrival_error', 1000)} | "
            f"{col('rms_cross_track', 1000)} | {filter_cols} |"
        )
    lines += _sweep_table(rows)
    (OUT_DIR / "results.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    LOG.info("wrote %s and results.csv", OUT_DIR / "results.md")


def _sweep_table(rows: list[dict]) -> list[str]:
    sweep = [r for r in rows if r["experiment"].startswith("scale sweep")]
    if not sweep:
        return []
    lines = [
        "",
        "## Scale-error sweep (10 s LiDAR outage)",
        "",
        "Peak outage error: largest true position error from the start of the outage to 5 s after it.",
        "",
        "| Mismatch | Set-up | Peak outage error (mm) | Localisation RMS (mm) | ANEES "
        "| NEES in 95 % bounds |",
        "|---|---|---|---|---|---|",
    ]
    groups: dict[tuple[str, str], list[dict]] = {}
    for row in sweep:
        groups.setdefault((row["experiment"], row["setup"]), []).append(row)
    for (experiment, setup), group in groups.items():

        def col(key: str, scale: float = 1.0, group: list[dict] = group) -> str:
            return _mean_std([g[key] * scale for g in group])

        lines.append(
            f"| {experiment.removeprefix('scale sweep ')} | {setup} | {col('peak_outage_error', 1000)} | "
            f"{col('driving_error', 1000)} | {col('anees')} | {col('nees_in_bounds')} |"
        )
    return lines


def main() -> None:
    logging.basicConfig(level=logging.INFO, format="%(message)s")
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    _style()
    rows: list[dict] = []
    first = experiment_nominal(rows)
    experiment_consistency(first["EKF, self-calibrating"])
    rolling = measure_rolling_factor()
    LOG.info("measured rolling factor (ground / encoder speed): %.4f", rolling)
    experiment_calibration(first["EKF, self-calibrating"], rolling)
    experiment_outage(rows)
    experiment_scale_sweep(rows)
    render_scene()
    write_outputs(rows)


if __name__ == "__main__":
    main()
