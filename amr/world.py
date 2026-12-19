"""PyBullet world: a walled room, cylindrical landmarks and a differential-drive robot.

The robot is driven through wheel velocity motors and moves by rigid-body physics
(contacts and friction), so its true motion differs slightly from the ideal
kinematic model -- that is the point: the localisation has to cope with it.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from pathlib import Path

import pybullet as p

from amr.geometry import Pose

URDF_PATH = Path(__file__).resolve().parent / "assets" / "diff_drive.urdf"
LANDMARK_COLOUR = (0.95, 0.75, 0.15, 1.0)
WALL_COLOUR = (0.75, 0.75, 0.78, 1.0)
FLOOR_COLOUR = (0.93, 0.93, 0.9, 1.0)


@dataclass(frozen=True)
class RobotSpec:
    """Geometry of the robot in ``diff_drive.urdf`` and its actuator limits."""

    wheel_radius: float = 0.05
    wheelbase: float = 0.30
    lidar_offset_x: float = 0.08  # LiDAR position ahead of the axle (m)
    lidar_height: float = 0.15  # LiDAR height above the floor (m)
    max_wheel_speed: float = 0.8  # m/s at the rim
    max_wheel_torque: float = 5.0  # N m


@dataclass(frozen=True)
class WorldConfig:
    room_half_size: float = 3.0  # walls at x, y = +-room_half_size (wall centre lines)
    wall_thickness: float = 0.1
    wall_height: float = 0.5
    landmarks: tuple[tuple[float, float], ...] = ()
    landmark_radius: float = 0.1
    landmark_height: float = 0.6
    time_step: float = 1.0 / 240.0
    gui: bool = False

    def __post_init__(self) -> None:
        if self.room_half_size <= 0 or self.time_step <= 0 or self.landmark_radius <= 0:
            raise ValueError("room size, time step and landmark radius must be positive")


@dataclass
class World:
    """Owns one PyBullet client. Always call :meth:`close` (or use it as a context manager)."""

    config: WorldConfig
    start_pose: Pose
    spec: RobotSpec = field(default_factory=RobotSpec)

    def __post_init__(self) -> None:
        self.client = p.connect(p.GUI if self.config.gui else p.DIRECT)
        # True when the server was already gone at close() - e.g. the user closed the GUI window.
        self.lost_connection = False
        p.setGravity(0, 0, -9.81, physicsClientId=self.client)
        p.setTimeStep(self.config.time_step, physicsClientId=self.client)
        self._build_floor_and_walls()
        self.landmark_body_ids: list[int] = [self._add_landmark(x, y) for x, y in self.config.landmarks]
        self.robot = self._load_robot()
        self.left_joint, self.right_joint = self._wheel_joints()
        self.time = 0.0

    # ------------------------------------------------------------------ building
    def _static_body(self, collision: int, visual: int, position: tuple[float, float, float]) -> int:
        return p.createMultiBody(0, collision, visual, position, physicsClientId=self.client)

    def _build_floor_and_walls(self) -> None:
        cid = self.client
        floor_col = p.createCollisionShape(p.GEOM_PLANE, physicsClientId=cid)
        floor_vis = p.createVisualShape(
            p.GEOM_BOX, halfExtents=[20, 20, 0.001], rgbaColor=FLOOR_COLOUR, physicsClientId=cid
        )
        self.floor = self._static_body(floor_col, floor_vis, (0, 0, 0))
        cfg = self.config
        half_len = cfg.room_half_size + cfg.wall_thickness / 2
        for axis in ("x", "y"):
            for sign in (-1, 1):
                extents = (
                    [cfg.wall_thickness / 2, half_len, cfg.wall_height / 2]
                    if axis == "x"
                    else [half_len, cfg.wall_thickness / 2, cfg.wall_height / 2]
                )
                position = (
                    (sign * cfg.room_half_size, 0, cfg.wall_height / 2)
                    if axis == "x"
                    else (0, sign * cfg.room_half_size, cfg.wall_height / 2)
                )
                col = p.createCollisionShape(p.GEOM_BOX, halfExtents=extents, physicsClientId=cid)
                vis = p.createVisualShape(
                    p.GEOM_BOX, halfExtents=extents, rgbaColor=WALL_COLOUR, physicsClientId=cid
                )
                self._static_body(col, vis, position)

    def _add_landmark(self, x: float, y: float) -> int:
        cfg, cid = self.config, self.client
        col = p.createCollisionShape(
            p.GEOM_CYLINDER, radius=cfg.landmark_radius, height=cfg.landmark_height, physicsClientId=cid
        )
        vis = p.createVisualShape(
            p.GEOM_CYLINDER,
            radius=cfg.landmark_radius,
            length=cfg.landmark_height,
            rgbaColor=LANDMARK_COLOUR,
            physicsClientId=cid,
        )
        return self._static_body(col, vis, (x, y, cfg.landmark_height / 2))

    def _load_robot(self) -> int:
        orientation = p.getQuaternionFromEuler([0, 0, self.start_pose.theta])
        robot = p.loadURDF(
            str(URDF_PATH),
            [self.start_pose.x, self.start_pose.y, self.spec.wheel_radius + 0.002],
            orientation,
            physicsClientId=self.client,
        )
        # The caster is a frictionless ball: it only carries load, the wheels steer.
        caster_link = p.getNumJoints(robot, physicsClientId=self.client) - 1
        p.changeDynamics(robot, caster_link, lateralFriction=0.0, physicsClientId=self.client)
        return robot

    def _wheel_joints(self) -> tuple[int, int]:
        names = {}
        for j in range(p.getNumJoints(self.robot, physicsClientId=self.client)):
            names[p.getJointInfo(self.robot, j, physicsClientId=self.client)[1].decode()] = j
        for joint in (names["left_wheel_joint"], names["right_wheel_joint"]):
            p.changeDynamics(self.robot, joint, lateralFriction=1.0, physicsClientId=self.client)
        return names["left_wheel_joint"], names["right_wheel_joint"]

    # ------------------------------------------------------------------ control
    def drive(self, v_left: float, v_right: float) -> None:
        """Command rim speeds (m/s) to the wheel velocity motors."""
        r = self.spec.wheel_radius
        p.setJointMotorControlArray(
            self.robot,
            [self.left_joint, self.right_joint],
            p.VELOCITY_CONTROL,
            targetVelocities=[v_left / r, v_right / r],
            forces=[self.spec.max_wheel_torque] * 2,
            physicsClientId=self.client,
        )

    def step_for(self, seconds: float) -> None:
        """Advance the physics by ``seconds`` (rounded to whole physics steps)."""
        for _ in range(max(0, round(seconds / self.config.time_step))):
            p.stepSimulation(physicsClientId=self.client)
            self.time += self.config.time_step

    # ------------------------------------------------------------------ sensing
    def true_pose(self) -> Pose:
        """Ground-truth planar pose of the axle centre (for evaluation only)."""
        position, orientation = p.getBasePositionAndOrientation(self.robot, physicsClientId=self.client)
        yaw = p.getEulerFromQuaternion(orientation)[2]
        return Pose(position[0], position[1], yaw)

    def wheel_speeds(self) -> tuple[float, float]:
        """True rim speeds of the left and right wheel (m/s), as ideal encoders would read them."""
        r = self.spec.wheel_radius
        left = p.getJointState(self.robot, self.left_joint, physicsClientId=self.client)[1]
        right = p.getJointState(self.robot, self.right_joint, physicsClientId=self.client)[1]
        return left * r, right * r

    def lidar_origin(self) -> tuple[float, float, float]:
        pose = self.true_pose()
        offset = self.spec.lidar_offset_x
        return (
            pose.x + offset * math.cos(pose.theta),
            pose.y + offset * math.sin(pose.theta),
            self.spec.lidar_height,
        )

    def render(
        self,
        width: int,
        height: int,
        eye: tuple[float, float, float],
        target: tuple[float, float, float] = (0.0, 0.0, 0.0),
        fov: float = 55.0,
    ):
        """RGB image (H x W x 4, uint8-like nested list / array) from a free camera."""
        view = p.computeViewMatrix(eye, target, [0, 0, 1], physicsClientId=self.client)
        proj = p.computeProjectionMatrixFOV(fov, width / height, 0.05, 50.0, physicsClientId=self.client)
        _, _, rgba, _, _ = p.getCameraImage(
            width, height, view, proj, renderer=p.ER_TINY_RENDERER, physicsClientId=self.client
        )
        return rgba

    def close(self) -> None:
        if p.isConnected(self.client):
            p.disconnect(self.client)
        else:
            self.lost_connection = True

    def __enter__(self) -> World:
        return self

    def __exit__(self, *exc: object) -> None:
        self.close()
