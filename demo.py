"""Interactive 3D demo: watch the robot localise itself in the PyBullet window.

    python demo.py                       # self-calibrating EKF drives the robot
    python demo.py --mode odometry       # dead reckoning only: watch it drift into the wall
    python demo.py --outage 20 30        # LiDAR switched off between t = 20 s and 30 s
    python demo.py --outage 20 30 --no-calibration   # classic 3-state EKF: it gets lost

Drawn in the scene:
    black trail   true trajectory            blue trail    what the robot believes
    orange rays   LiDAR beams on landmarks   grey rays     a subset of the other beams
    blue arrow    estimated pose             text          time, mode, true error, filter sigma
"""

from __future__ import annotations

import argparse
import logging
import math
import time

import pybullet as p

from amr.mission import (
    LocalizationMode,
    MissionConfig,
    MissionResult,
    StepView,
    run_mission,
    square_loop_path,
)
from amr.world import World

LOG = logging.getLogger("demo")
MODES = {
    "ekf": LocalizationMode.EKF,
    "odometry": LocalizationMode.ODOMETRY,
    "truth": LocalizationMode.GROUND_TRUTH,
}
TRAIL_Z = 0.01
# Status text: short lines stacked above the left side of the room (world coordinates, chosen
# by projecting through the default camera so long lines are never cut off by the window edge).
TEXT_ANCHOR = (-4.0, -1.0)
TEXT_TOP_Z, TEXT_LINE_STEP, TEXT_SIZE = 1.6, 0.4, 1.3
RAY_POOL = 90  # debug lines reused for the LiDAR beams
OTHER_BEAM_STRIDE = 12  # draw every n-th beam that does not hit a landmark
BLACK, BLUE, ORANGE, GREY, RED = (
    (0.1, 0.1, 0.1),
    (0.15, 0.49, 0.88),
    (0.96, 0.45, 0.19),
    (0.7, 0.7, 0.7),
    (0.8, 0.1, 0.1),
)


def _text_position(line: int) -> tuple[float, float, float]:
    return (*TEXT_ANCHOR, TEXT_TOP_Z - line * TEXT_LINE_STEP)


class WindowClosed(Exception):
    """The user closed the PyBullet window before the mission finished."""


class Visualizer:
    """Draws trails, LiDAR beams and status text with PyBullet debug items."""

    def __init__(self, config: MissionConfig, mode_label: str, real_time_factor: float) -> None:
        self.config = config
        self.mode_label = mode_label
        self.real_time_factor = real_time_factor
        self.client: int | None = None
        self.world: World | None = None
        self.prev_true: tuple[float, float] | None = None
        self.prev_est: tuple[float, float] | None = None
        self.rays: list[int] = []
        self.arrow = -1
        self.text_ids = [-1, -1, -1]
        self.last_wall_time = time.perf_counter()

    def _setup(self, world: World) -> None:
        self.world, self.client = world, world.client
        p.configureDebugVisualizer(p.COV_ENABLE_GUI, 0, physicsClientId=self.client)
        p.resetDebugVisualizerCamera(6.5, 35, -55, [0, -0.3, 0], physicsClientId=self.client)
        path = square_loop_path(self.config.loop_half_size, 1)
        points = path.points[::5] + (path.points[-1],)
        for a, b in zip(points, points[1:], strict=False):
            p.addUserDebugLine((*a, TRAIL_Z), (*b, TRAIL_Z), GREY, 1.5, physicsClientId=self.client)
        self.rays = [
            p.addUserDebugLine((0, 0, 0), (0, 0, 0.001), GREY, 1, physicsClientId=self.client)
            for _ in range(RAY_POOL)
        ]

    def _line(self, start, end, colour, width, replace: int = -1) -> int:
        return p.addUserDebugLine(
            start, end, colour, width, replaceItemUniqueId=replace, physicsClientId=self.client
        )

    def _draw_trails(self, view: StepView) -> None:
        true_xy = (view.true_pose.x, view.true_pose.y)
        est_xy = (view.controller_pose.x, view.controller_pose.y)
        if self.prev_true is not None:
            self._line((*self.prev_true, TRAIL_Z), (*true_xy, TRAIL_Z), BLACK, 2.5)
            self._line((*self.prev_est, TRAIL_Z + 0.005), (*est_xy, TRAIL_Z + 0.005), BLUE, 2.0)
        self.prev_true, self.prev_est = true_xy, est_xy

    def _draw_rays(self, view: StepView) -> None:
        if view.scan is None and not view.lidar_blocked:
            return  # keep the last scan on screen between LiDAR updates
        segments = []
        if view.scan is not None:
            ox, oy, oz = view.world.lidar_origin()
            landmark_ids = set(view.world.landmark_body_ids)
            for i, (angle, rng, body) in enumerate(
                zip(view.scan.angles, view.scan.ranges, view.scan.hit_body_ids, strict=True)
            ):
                on_landmark = body in landmark_ids
                if not on_landmark and i % OTHER_BEAM_STRIDE:
                    continue
                heading = view.true_pose.theta + angle
                end = (ox + rng * math.cos(heading), oy + rng * math.sin(heading), oz)
                segments.append(((ox, oy, oz), end, ORANGE if on_landmark else GREY))
        for k, ray in enumerate(self.rays):
            if k < len(segments):
                start, end, colour = segments[k]
                self._line(start, end, colour, 1.5, replace=ray)
            else:
                self._line((0, 0, -1), (0, 0, -1.001), GREY, 1, replace=ray)

    def _draw_status(self, view: StepView) -> None:
        est = view.controller_pose
        tip = (est.x + 0.35 * math.cos(est.theta), est.y + 0.35 * math.sin(est.theta), 0.2)
        self.arrow = self._line((est.x, est.y, 0.2), tip, BLUE, 4, replace=self.arrow)
        error = math.hypot(view.true_pose.x - est.x, view.true_pose.y - est.y)
        sigma = math.sqrt(view.ekf_covariance[0, 0] + view.ekf_covariance[1, 1])
        lidar = "LiDAR OFF" if view.lidar_blocked else "LiDAR on"
        lines = [
            (self.mode_label, BLACK),
            (f"t = {view.world.time:5.1f} s    {lidar}", RED if view.lidar_blocked else BLACK),
            (f"true error {100 * error:5.1f} cm    EKF sigma {100 * sigma:5.1f} cm", BLACK),
        ]
        for i, (text, colour) in enumerate(lines):
            self.text_ids[i] = p.addUserDebugText(
                text,
                _text_position(i + 1),
                colour,
                TEXT_SIZE,
                replaceItemUniqueId=self.text_ids[i],
                physicsClientId=self.client,
            )

    def window_was_closed(self) -> bool:
        """After the run: True if the user closed the window, not the mission's own clean-up."""
        return self.world is not None and self.world.lost_connection

    def on_step(self, view: StepView) -> None:
        try:
            if self.client is None:
                self._setup(view.world)
            self._draw_trails(view)
            self._draw_rays(view)
            self._draw_status(view)
        except p.error:
            if self.client is not None and not p.isConnected(self.client):
                raise WindowClosed from None
            raise
        # Pace the simulation so it plays at real_time_factor x real time.
        target = self.config.control_period / self.real_time_factor
        elapsed = time.perf_counter() - self.last_wall_time
        if elapsed < target:
            time.sleep(target - elapsed)
        self.last_wall_time = time.perf_counter()

    def on_finish(self, world: World) -> None:
        p.addUserDebugText(
            "Mission finished - close the window to exit",
            _text_position(0),
            BLACK,
            1.5,
            physicsClientId=world.client,
        )
        while p.isConnected(world.client):
            try:
                p.getMouseEvents(physicsClientId=world.client)
            except p.error:
                break  # the user closed the window
            time.sleep(0.05)


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("--mode", choices=MODES, default="ekf", help="pose source that drives the robot")
    parser.add_argument("--no-calibration", action="store_true", help="classic 3-state EKF")
    parser.add_argument(
        "--outage", nargs=2, type=float, metavar=("START", "END"), help="LiDAR off between (s)"
    )
    parser.add_argument("--laps", type=int, default=2)
    parser.add_argument("--speed", type=float, default=2.0, help="playback speed (x real time)")
    parser.add_argument("--seed", type=int, default=0)
    args = parser.parse_args(argv)
    if args.speed <= 0:
        parser.error("--speed must be positive")
    return args


def run_demo(
    config: MissionConfig,
    mode: LocalizationMode,
    seed: int,
    visualizer: Visualizer,
    gui: bool = True,
    on_step=None,
) -> MissionResult | None:
    """Run the mission with the visualiser; return ``None`` if the user closed the window early."""
    try:
        return run_mission(
            config,
            mode,
            seed,
            gui=gui,
            on_step=on_step or visualizer.on_step,
            on_finish=visualizer.on_finish if gui else None,
        )
    except WindowClosed:
        return None
    except p.error:
        # Closing the window can also interrupt a physics call inside the mission loop.
        if visualizer.window_was_closed():
            return None
        raise


def main(argv: list[str] | None = None) -> None:
    logging.basicConfig(level=logging.INFO, format="%(message)s")
    args = parse_args(argv)
    try:
        config = MissionConfig(
            laps=args.laps,
            estimate_wheel_scale=not args.no_calibration,
            lidar_outage=tuple(args.outage) if args.outage else None,
        )
    except ValueError as exc:
        raise SystemExit(f"Invalid settings: {exc}") from exc
    label = MODES[args.mode].value + (
        "" if args.no_calibration or args.mode != "ekf" else ", self-calibrating"
    )
    visualizer = Visualizer(config, label, args.speed)
    result = run_demo(config, MODES[args.mode], args.seed, visualizer)
    if result is None:
        LOG.info("Window closed before the mission finished - no results to report.")
        return
    m = result.metrics
    LOG.info(
        "Arrived: %s | true distance to goal %.1f cm | localisation RMS: EKF %.1f mm, odometry %.0f mm",
        result.reached_goal,
        100 * m.arrival_error,
        1000 * m.rms_position_error_ekf,
        1000 * m.rms_position_error_odometry,
    )


if __name__ == "__main__":
    main()
