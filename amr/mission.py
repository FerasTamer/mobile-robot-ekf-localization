"""Closed-loop mission: drive laps around a room while localising with odometry, LiDAR and an EKF.

Each control period (20 Hz):
  1. read the wheel encoders -> dead-reckoning update and EKF prediction;
  2. every LiDAR period (10 Hz): scan, extract landmarks, EKF corrections;
  3. log truth and estimates (same instant);
  4. the controller gets the pose from the selected source (ground truth,
     odometry or EKF) and commands the wheel motors;
  5. the physics advances one control period.

Odometry and EKF always run, so every run logs both estimates; the mode only
decides which one *drives* the robot.
"""

from __future__ import annotations

import math
from collections.abc import Callable
from dataclasses import dataclass, field
from enum import Enum

import numpy as np

from amr.control import KanayamaConfig, KanayamaController
from amr.ekf import EKFConfig, EKFLocalizer
from amr.geometry import Pose, normalize_angle, saturate_wheel_speeds, wheel_speeds_from_twist
from amr.lidar import LandmarkObservation, LidarConfig, Scan, extract_landmarks, scan, to_robot_frame
from amr.odometry import OdometryConfig, WheelOdometry
from amr.reference_path import ReferencePath, chaikin_smooth
from amr.world import RobotSpec, World, WorldConfig

# Landmarks placed asymmetrically inside and outside the loop so that several are visible everywhere.
DEFAULT_LANDMARKS: tuple[tuple[float, float], ...] = (
    (1.0, 0.3),
    (-1.0, -0.3),
    (0.3, -1.0),
    (-0.3, 1.0),
    (2.6, -1.2),
    (-2.6, 1.2),
    (1.2, 2.6),
    (-1.2, -2.6),
)
CORNER_SPACING = 0.4  # m between inserted edge points; sets the corner rounding radius
# 95 % two-sided bounds of a chi-square variable with 3 DOF (single-run NEES).
NEES_BOUNDS_3DOF_95 = (0.216, 9.348)


class LocalizationMode(Enum):
    GROUND_TRUTH = "ground truth"
    ODOMETRY = "odometry only"
    EKF = "EKF (odometry + LiDAR)"


@dataclass(frozen=True)
class MissionConfig:
    room_half_size: float = 3.0
    loop_half_size: float = 2.0
    laps: int = 2
    landmarks: tuple[tuple[float, float], ...] = DEFAULT_LANDMARKS
    control_period: float = 0.05
    lidar_period: float = 0.1
    max_time: float = 200.0
    goal_tolerance: float = 0.1
    initial_std: tuple[float, float, float] = (0.05, 0.05, 0.03)
    lidar_outage: tuple[float, float] | None = None  # (start, end) in s: no LiDAR updates in between
    estimate_wheel_scale: bool = True  # self-calibrating 5-state EKF; False = classic 3-state EKF
    odometry: OdometryConfig = field(
        default_factory=lambda: OdometryConfig(
            left_scale_error=-0.01, right_scale_error=0.02, speed_noise_std=0.01
        )
    )
    lidar: LidarConfig = field(default_factory=LidarConfig)
    ekf: EKFConfig = field(default_factory=EKFConfig)
    controller: KanayamaConfig = field(default_factory=KanayamaConfig)

    def __post_init__(self) -> None:
        if self.laps < 1:
            raise ValueError("laps must be at least 1")
        if self.control_period <= 0 or self.max_time <= 0 or self.goal_tolerance <= 0:
            raise ValueError("periods, max_time and goal_tolerance must be positive")
        if self.lidar_period < self.control_period:
            raise ValueError("lidar_period must not be shorter than control_period")
        if not 0 < self.loop_half_size < self.room_half_size:
            raise ValueError("the loop must fit inside the room")
        if self.lidar_outage is not None and not 0 <= self.lidar_outage[0] < self.lidar_outage[1]:
            raise ValueError("lidar_outage must be (start, end) with 0 <= start < end")


@dataclass(frozen=True)
class MissionMetrics:
    rms_position_error_ekf: float
    rms_position_error_odometry: float
    final_position_error_ekf: float
    final_position_error_odometry: float
    rms_heading_error_ekf: float
    rms_cross_track: float  # true robot vs path: what the controller actually achieved
    arrival_error: float  # true distance to the goal when the robot believes it has arrived
    anees: float  # average NEES of the EKF; about 3 for a consistent filter
    nees_in_bounds: float  # fraction of time steps inside the 95 % chi-square(3) bounds
    accepted_updates: int
    rejected_updates: int


@dataclass
class MissionResult:
    mode: LocalizationMode
    time: list[float] = field(default_factory=list)
    true_x: list[float] = field(default_factory=list)
    true_y: list[float] = field(default_factory=list)
    true_theta: list[float] = field(default_factory=list)
    ekf_x: list[float] = field(default_factory=list)
    ekf_y: list[float] = field(default_factory=list)
    ekf_theta: list[float] = field(default_factory=list)
    ekf_std: list[tuple[float, float, float]] = field(default_factory=list)
    odom_x: list[float] = field(default_factory=list)
    odom_y: list[float] = field(default_factory=list)
    odom_theta: list[float] = field(default_factory=list)
    nees: list[float] = field(default_factory=list)
    cross_track: list[float] = field(default_factory=list)
    landmarks_seen: list[int] = field(default_factory=list)
    wheel_scale: list[tuple[float, float]] = field(default_factory=list)  # EKF estimate of (c_l, c_r)
    reached_goal: bool = False
    metrics: MissionMetrics | None = None


@dataclass(frozen=True)
class StepView:
    """Snapshot handed to an ``on_step`` callback (e.g. the 3D demo) after every control step."""

    world: World
    true_pose: Pose
    ekf_pose: Pose
    ekf_covariance: np.ndarray
    odometry_pose: Pose
    controller_pose: Pose
    scan: Scan | None  # None when no LiDAR update happened in this step
    observations: tuple[LandmarkObservation, ...]
    lidar_blocked: bool


def square_loop_path(half_size: float, laps: int) -> ReferencePath:
    """Counter-clockwise square loop centred on the origin, corners rounded by Chaikin smoothing.

    The path starts and ends in the middle of the bottom edge, heading +x.
    """
    h = half_size
    lap = [(h, -h), (h, h), (-h, h), (-h, -h)]
    corners = [(0.0, -h)] + lap * laps + [(0.0, -h)]
    # Densify the edges first: Chaikin then only rounds the corners (radius ~ CORNER_SPACING)
    # instead of turning the whole square into a near-circle.
    return ReferencePath.from_polyline(chaikin_smooth(_densify(corners, CORNER_SPACING), iterations=3))


def _densify(points: list[tuple[float, float]], spacing: float) -> list[tuple[float, float]]:
    dense = [points[0]]
    for (ax, ay), (bx, by) in zip(points, points[1:], strict=False):
        pieces = max(1, math.ceil(math.dist((ax, ay), (bx, by)) / spacing))
        dense.extend((ax + (bx - ax) * k / pieces, ay + (by - ay) * k / pieces) for k in range(1, pieces + 1))
    return dense


def _nees(true_pose: Pose, mean: np.ndarray, cov: np.ndarray) -> float:
    error = np.array(
        [true_pose.x - mean[0], true_pose.y - mean[1], normalize_angle(true_pose.theta - mean[2])]
    )
    return float(error @ np.linalg.solve(cov, error))


class _Mission:
    """One run; split out of :func:`run_mission` to keep each step small."""

    def __init__(
        self,
        config: MissionConfig,
        mode: LocalizationMode,
        seed: int,
        gui: bool = False,
        on_step: Callable[[StepView], None] | None = None,
        on_finish: Callable[[World], None] | None = None,
    ) -> None:
        self.config, self.mode = config, mode
        self.on_step, self.on_finish = on_step, on_finish
        self.rng = np.random.default_rng(seed)
        self.path = square_loop_path(config.loop_half_size, config.laps)
        x0, y0, th0 = self.path.point_at(0.0)
        world_config = WorldConfig(room_half_size=config.room_half_size, landmarks=config.landmarks, gui=gui)
        self.world = World(world_config, Pose(x0, y0, th0))
        self._last_scan: Scan | None = None
        self._last_observations: tuple[LandmarkObservation, ...] = ()
        self.spec: RobotSpec = self.world.spec
        initial = np.array([x0, y0, th0]) + self.rng.normal(0.0, config.initial_std)
        self.odometry = WheelOdometry(Pose(*initial), self.spec.wheelbase, config.odometry)
        self.ekf = EKFLocalizer(
            dict(enumerate(config.landmarks)),
            initial,
            np.diag(np.square(config.initial_std)),
            config.ekf,
            wheelbase=self.spec.wheelbase,
            estimate_wheel_scale=config.estimate_wheel_scale,
        )
        self.controller = KanayamaController(self.path, config.controller)
        self.result = MissionResult(mode)
        self._hint = 0
        self._end = self.path.point_at(self.path.length)[:2]

    def _sense(self, step: int) -> int:
        left, right = self.odometry.update(
            *self.world.wheel_speeds(), dt=self.config.control_period, rng=self.rng
        )
        self.ekf.predict_wheels(left, right, self.config.control_period)
        lidar_every = round(self.config.lidar_period / self.config.control_period)
        self._last_scan, self._last_observations = None, ()
        if step % lidar_every or self._lidar_blocked():
            return 0
        self._last_scan = scan(self.world, self.config.lidar, self.rng)
        observations = extract_landmarks(self.world, self._last_scan, self.config.lidar)
        self._last_observations = tuple(observations)
        for obs in observations:
            r, b = to_robot_frame(obs, self.spec.lidar_offset_x)
            self.ekf.update(obs.landmark_index, r, b)
        return len(observations)

    def _lidar_blocked(self) -> bool:
        outage = self.config.lidar_outage
        return outage is not None and outage[0] <= self.world.time < outage[1]

    def _controller_pose(self) -> Pose:
        if self.mode is LocalizationMode.GROUND_TRUTH:
            return self.world.true_pose()
        if self.mode is LocalizationMode.ODOMETRY:
            return self.odometry.pose
        return Pose(*self.ekf.mean)

    def _act(self) -> None:
        v, omega = self.controller.command(self._controller_pose(), self.world.time)
        left, right = wheel_speeds_from_twist(v, omega, self.spec.wheelbase)
        self.world.drive(*saturate_wheel_speeds(left, right, self.spec.max_wheel_speed))
        self.world.step_for(self.config.control_period)

    def _log(self, seen: int) -> None:
        r, truth = self.result, self.world.true_pose()
        mean, cov = self.ekf.mean, self.ekf.covariance
        projection = self.path.project(truth.x, truth.y, hint=self._hint)
        self._hint = projection.segment
        r.time.append(self.world.time)
        r.true_x.append(truth.x)
        r.true_y.append(truth.y)
        r.true_theta.append(truth.theta)
        r.ekf_x.append(float(mean[0]))
        r.ekf_y.append(float(mean[1]))
        r.ekf_theta.append(float(mean[2]))
        r.ekf_std.append(tuple(float(s) for s in np.sqrt(np.diag(cov))))
        r.odom_x.append(self.odometry.pose.x)
        r.odom_y.append(self.odometry.pose.y)
        r.odom_theta.append(self.odometry.pose.theta)
        r.nees.append(_nees(truth, mean, cov))
        r.cross_track.append(projection.lateral_error)
        r.landmarks_seen.append(seen)
        r.wheel_scale.append(self.ekf.wheel_scale)

    def _view(self) -> StepView:
        return StepView(
            world=self.world,
            true_pose=self.world.true_pose(),
            ekf_pose=Pose(*self.ekf.mean),
            ekf_covariance=self.ekf.covariance,
            odometry_pose=self.odometry.pose,
            controller_pose=self._controller_pose(),
            scan=self._last_scan,
            observations=self._last_observations,
            lidar_blocked=self._lidar_blocked(),
        )

    def _distance_to_goal(self, pose: Pose) -> float:
        return math.hypot(self._end[0] - pose.x, self._end[1] - pose.y)

    def _believes_arrived(self) -> bool:
        """The robot stops when its *own* pose estimate says it is at the goal."""
        believed = self._controller_pose()
        return (
            self.controller.reference_finished
            and self._distance_to_goal(believed) <= self.config.goal_tolerance
        )

    def run(self) -> MissionResult:
        try:
            steps = round(self.config.max_time / self.config.control_period)
            for step in range(steps):
                seen = self._sense(step)
                # Log before acting: the truth and the estimate then refer to the same instant.
                self._log(seen)
                if self.on_step is not None:
                    self.on_step(self._view())
                if self._believes_arrived():
                    break
                self._act()
            arrival_error = self._distance_to_goal(self.world.true_pose())
            self.result.reached_goal = arrival_error <= self.config.goal_tolerance
            if self.on_finish is not None:
                self.on_finish(self.world)
        finally:
            self.world.close()
        self.result.metrics = _metrics(self.result, self.ekf, arrival_error)
        return self.result


def _rms(values: list[float]) -> float:
    return math.sqrt(sum(v * v for v in values) / len(values)) if values else math.nan


def _metrics(r: MissionResult, ekf: EKFLocalizer, arrival_error: float) -> MissionMetrics:
    ekf_err = [
        math.hypot(a - c, b - d) for a, b, c, d in zip(r.ekf_x, r.ekf_y, r.true_x, r.true_y, strict=True)
    ]
    odo_err = [
        math.hypot(a - c, b - d) for a, b, c, d in zip(r.odom_x, r.odom_y, r.true_x, r.true_y, strict=True)
    ]
    heading = [normalize_angle(a - b) for a, b in zip(r.ekf_theta, r.true_theta, strict=True)]
    low, high = NEES_BOUNDS_3DOF_95
    return MissionMetrics(
        rms_position_error_ekf=_rms(ekf_err),
        rms_position_error_odometry=_rms(odo_err),
        final_position_error_ekf=ekf_err[-1],
        final_position_error_odometry=odo_err[-1],
        rms_heading_error_ekf=_rms(heading),
        rms_cross_track=_rms(r.cross_track),
        arrival_error=arrival_error,
        anees=sum(r.nees) / len(r.nees),
        nees_in_bounds=sum(low <= n <= high for n in r.nees) / len(r.nees),
        accepted_updates=ekf.accepted_updates,
        rejected_updates=ekf.rejected_updates,
    )


def run_mission(
    config: MissionConfig,
    mode: LocalizationMode,
    seed: int = 0,
    gui: bool = False,
    on_step: Callable[[StepView], None] | None = None,
    on_finish: Callable[[World], None] | None = None,
) -> MissionResult:
    """Run one mission and return its time series and metrics.

    ``gui=True`` opens the PyBullet window; ``on_step`` is called after every control step and
    ``on_finish`` once at the end, before the world is closed.
    """
    return _Mission(config, mode, seed, gui=gui, on_step=on_step, on_finish=on_finish).run()
