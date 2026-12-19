import math

import pybullet as p
import pytest

from amr.geometry import Pose
from amr.lidar import LidarConfig, extract_landmarks, scan
from amr.odometry import OdometryConfig, WheelOdometry
from amr.world import RobotSpec, World, WorldConfig

LANDMARKS = {"A": (2.0, 0.0), "B": (0.0, 2.0)}


@pytest.fixture()
def world():
    w = World(WorldConfig(room_half_size=3.0, landmarks=tuple(LANDMARKS.values())), Pose(0.0, 0.0, 0.0))
    yield w
    w.close()


def test_robot_spawns_at_requested_pose(world):
    pose = world.true_pose()
    assert (pose.x, pose.y, pose.theta) == pytest.approx((0.0, 0.0, 0.0), abs=1e-3)


def test_equal_wheel_speeds_drive_straight_forward(world):
    world.drive(0.3, 0.3)
    world.step_for(2.0)
    pose = world.true_pose()
    assert pose.x == pytest.approx(0.6, abs=0.06)
    assert abs(pose.y) < 0.03
    assert abs(pose.theta) < 0.05


def test_opposite_wheel_speeds_turn_in_place_counter_clockwise(world):
    world.drive(-0.15, 0.15)  # omega = 0.3 / L = 1 rad/s
    world.step_for(1.0)
    pose = world.true_pose()
    assert math.hypot(pose.x, pose.y) < 0.03
    assert pose.theta == pytest.approx(1.0, abs=0.12)


def test_wheel_speed_readback_matches_command(world):
    world.drive(0.2, 0.4)
    world.step_for(1.0)
    left, right = world.wheel_speeds()
    assert (left, right) == pytest.approx((0.2, 0.4), abs=0.02)


def test_lidar_measures_distance_to_wall(world):
    cfg = LidarConfig(num_beams=360, range_std=0.0)
    result = scan(world, cfg, rng=None)
    # Beam straight backwards (theta = pi) hits the wall at x = -3 (inner face).
    back = min(range(cfg.num_beams), key=lambda i: abs(abs(result.angles[i]) - math.pi))
    sensor_x = RobotSpec().lidar_offset_x
    expected = 3.0 - world.config.wall_thickness / 2 + sensor_x
    assert result.ranges[back] == pytest.approx(expected, abs=0.02)


def test_landmark_extraction_recovers_range_and_bearing(world):
    result = scan(world, LidarConfig(num_beams=720, range_std=0.0), rng=None)
    observations = {obs.landmark_index: obs for obs in extract_landmarks(world, result)}
    sensor_x = RobotSpec().lidar_offset_x
    a, b = observations[0], observations[1]
    assert a.range == pytest.approx(2.0 - sensor_x, abs=0.03)
    assert a.bearing == pytest.approx(0.0, abs=0.02)
    assert b.range == pytest.approx(math.hypot(sensor_x, 2.0), abs=0.03)
    assert b.bearing == pytest.approx(math.atan2(2.0, -sensor_x), abs=0.02)


def test_landmark_hidden_behind_another_is_not_observed():
    w = World(WorldConfig(room_half_size=3.0, landmarks=((1.0, 0.0), (2.0, 0.0))), Pose(0.0, 0.0, 0.0))
    try:
        seen = {obs.landmark_index for obs in extract_landmarks(w, scan(w, LidarConfig(), rng=None))}
        assert seen == {0}
    finally:
        w.close()


def test_odometry_with_calibration_error_drifts_from_truth(world):
    odometry = WheelOdometry(
        Pose(0.0, 0.0, 0.0), RobotSpec().wheelbase, OdometryConfig(right_scale_error=0.03)
    )
    world.drive(0.3, 0.3)
    for _ in range(round(3.0 / 0.05)):
        world.step_for(0.05)
        odometry.update(*world.wheel_speeds(), dt=0.05, rng=None)
    true_pose, estimate = world.true_pose(), odometry.pose
    assert estimate.theta > 0.02  # right wheel over-reported -> believes it turned left
    assert abs(true_pose.theta) < 0.05


def test_close_records_whether_the_connection_was_lost_first():
    clean = World(WorldConfig(), Pose(0.0, 0.0, 0.0))
    clean.close()
    assert not clean.lost_connection
    lost = World(WorldConfig(), Pose(0.0, 0.0, 0.0))
    p.disconnect(lost.client)  # what closing the GUI window does
    lost.close()
    assert lost.lost_connection
