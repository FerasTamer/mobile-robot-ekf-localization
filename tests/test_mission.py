import math

import pytest

from amr.mission import LocalizationMode, MissionConfig, run_mission, square_loop_path

SHORT = MissionConfig(loop_half_size=1.5, laps=1, max_time=60.0)


@pytest.fixture(scope="module")
def runs():
    return {mode: run_mission(SHORT, mode, seed=1) for mode in LocalizationMode}


def test_square_loop_is_closed_and_smooth():
    path = square_loop_path(1.5, laps=1)
    start, end = path.point_at(0.0), path.point_at(path.length)
    assert math.dist(start[:2], end[:2]) < 1e-6
    # A square, not a near-circle: only the corners are rounded off (circle of radius 1.5: 9.4 m).
    assert path.length == pytest.approx(4 * 3.0, rel=0.05)
    # Start: middle of the bottom edge; a quarter of the way round is the middle of the right edge.
    assert path.point_at(path.length / 4)[:2] == pytest.approx((1.5, 0.0), abs=0.02)


def test_ground_truth_and_ekf_arrive_but_dead_reckoning_misses_the_goal(runs):
    assert runs[LocalizationMode.GROUND_TRUTH].reached_goal
    assert runs[LocalizationMode.EKF].reached_goal
    odometry = runs[LocalizationMode.ODOMETRY]
    assert not odometry.reached_goal  # it *believes* it arrived ...
    assert odometry.metrics.arrival_error > 0.15  # ... but the calibration error has carried it off


def test_ekf_estimate_beats_dead_reckoning(runs):
    metrics = runs[LocalizationMode.EKF].metrics
    assert metrics.rms_position_error_ekf < 0.5 * metrics.rms_position_error_odometry
    assert metrics.rms_position_error_ekf < 0.05


def test_tracking_with_ekf_is_close_to_ground_truth_and_better_than_odometry(runs):
    ekf = runs[LocalizationMode.EKF].metrics.rms_cross_track
    oracle = runs[LocalizationMode.GROUND_TRUTH].metrics.rms_cross_track
    odometry = runs[LocalizationMode.ODOMETRY].metrics.rms_cross_track
    assert ekf < odometry
    assert ekf < oracle + 0.03


def test_filter_uses_landmarks_and_reports_consistency(runs):
    result = runs[LocalizationMode.EKF]
    assert result.metrics.accepted_updates > 100
    assert len(result.nees) == len(result.time)
    assert all(n >= 0 for n in result.nees)
    assert 0 < result.metrics.anees < 20


def test_results_are_reproducible_with_a_seed():
    a = run_mission(SHORT, LocalizationMode.EKF, seed=3)
    b = run_mission(SHORT, LocalizationMode.EKF, seed=3)
    assert a.ekf_x == b.ekf_x


def test_invalid_config_is_rejected():
    with pytest.raises(ValueError):
        MissionConfig(laps=0)
    with pytest.raises(ValueError):
        MissionConfig(lidar_period=0.01, control_period=0.05)  # LiDAR faster than the control loop


def test_logged_estimate_and_truth_refer_to_the_same_instant():
    # Perfect encoders, noise-free LiDAR, exact start: the estimate can only differ from the
    # truth by physics effects (tiny). A one-step offset in logging would show up as ~v*dt = 2 cm.
    from amr.lidar import LidarConfig
    from amr.odometry import OdometryConfig

    ideal = MissionConfig(
        loop_half_size=1.5,
        laps=1,
        initial_std=(1e-6, 1e-6, 1e-6),
        odometry=OdometryConfig(),
        lidar=LidarConfig(range_std=0.0),
    )
    result = run_mission(ideal, LocalizationMode.EKF, seed=0)
    assert result.metrics.rms_position_error_ekf < 0.008


def test_lidar_outage_grows_uncertainty_then_measurements_shrink_it():
    config = MissionConfig(loop_half_size=1.5, laps=1, lidar_outage=(5.0, 12.0))
    result = run_mission(config, LocalizationMode.EKF, seed=0)

    def sigma_x_at(t):
        i = min(range(len(result.time)), key=lambda k: abs(result.time[k] - t))
        return result.ekf_std[i][0]

    assert sigma_x_at(11.9) > 5 * sigma_x_at(4.9)  # dead reckoning only: uncertainty grows
    assert sigma_x_at(13.0) < 0.3 * sigma_x_at(11.9)  # first scans after the outage: it collapses
    assert all(
        seen == 0 for t, seen in zip(result.time, result.landmarks_seen, strict=True) if 5.0 <= t < 12.0
    )


def test_classic_three_state_filter_loses_track_after_the_outage():
    # Without wheel calibration the systematic encoder error makes the prediction overconfident;
    # after the outage the gate rejects the (correct) measurements and the filter cannot recover.
    config = MissionConfig(loop_half_size=1.5, laps=1, lidar_outage=(5.0, 12.0), estimate_wheel_scale=False)
    result = run_mission(config, LocalizationMode.EKF, seed=0)
    assert result.metrics.rejected_updates > 100
    assert not result.reached_goal


def test_self_calibrating_filter_learns_the_encoder_errors():
    result = run_mission(SHORT, LocalizationMode.EKF, seed=0)
    c_left, c_right = result.wheel_scale[-1]
    # Default encoders: left reports 1 % too little, right 2 % too much. The *differential*
    # error is what bends the odometry, and the filter recovers it:
    assert c_left / c_right == pytest.approx(1.02 / 0.99, rel=0.003)
    # The common factor also absorbs the simulator's physical rolling: the robot moves ~1.7 %
    # farther than its nominal wheel radius implies (Bullet contact margin), measured separately.
    common = (c_left * 0.99 + c_right * 1.02) / 2
    assert 1.005 < common < 1.025


def test_outage_window_is_validated():
    with pytest.raises(ValueError):
        MissionConfig(lidar_outage=(10.0, 5.0))


def test_on_step_receives_consistent_views_and_on_finish_runs_once():
    views, finished = [], []
    config = MissionConfig(laps=1, max_time=3.0)
    result = run_mission(
        config, LocalizationMode.EKF, seed=0, on_step=views.append, on_finish=finished.append
    )
    assert len(views) == len(result.time)
    assert len(finished) == 1
    assert views[0].world is finished[0]
    with_scan = [v for v in views if v.scan is not None]
    assert with_scan and all(v.observations for v in with_scan)
    assert views[-1].ekf_pose.x == pytest.approx(result.ekf_x[-1])
    assert views[-1].true_pose.x == pytest.approx(result.true_x[-1])
