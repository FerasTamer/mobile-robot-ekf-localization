import math

import numpy as np
import pytest

from amr.ekf import EKFConfig, EKFLocalizer, measurement_jacobian, motion_jacobians, predict_state
from amr.geometry import normalize_angle

LANDMARKS = {7: (3.0, 0.0), 8: (0.0, 3.0)}


def numerical_jacobian(f, x, eps=1e-6):
    x = np.asarray(x, dtype=float)
    columns = []
    for i in range(len(x)):
        step = np.zeros_like(x)
        step[i] = eps
        diff = np.asarray(f(x + step)) - np.asarray(f(x - step))
        if len(diff) == 3:
            diff[2] = normalize_angle(diff[2])
        columns.append(diff / (2 * eps))
    return np.column_stack(columns)


def test_predict_state_straight_and_turning():
    assert predict_state(np.array([0.0, 0.0, 0.0]), 1.0, 0.0, 2.0) == pytest.approx([2.0, 0.0, 0.0])
    x = predict_state(np.array([0.0, 0.0, 0.0]), 0.0, 1.0, 0.5)
    assert x == pytest.approx([0.0, 0.0, 0.5])


def test_motion_jacobians_match_finite_differences():
    state, v, omega, dt = np.array([1.0, -2.0, 0.7]), 0.4, 0.9, 0.05
    G, V = motion_jacobians(state, v, omega, dt)
    assert G == pytest.approx(numerical_jacobian(lambda s: predict_state(s, v, omega, dt), state), abs=1e-6)
    numeric_v = numerical_jacobian(lambda u: predict_state(state, u[0], u[1], dt), [v, omega])
    assert V == pytest.approx(numeric_v, abs=1e-6)


def test_measurement_jacobian_matches_finite_differences():
    state, landmark = np.array([0.5, 0.2, -0.4]), (3.0, 1.0)

    def h(s):
        dx, dy = landmark[0] - s[0], landmark[1] - s[1]
        return np.array([math.hypot(dx, dy), math.atan2(dy, dx) - s[2]])

    assert measurement_jacobian(state, landmark) == pytest.approx(numerical_jacobian(h, state), abs=1e-6)


def test_prediction_grows_uncertainty():
    ekf = EKFLocalizer(LANDMARKS, np.zeros(3), np.diag([1e-4, 1e-4, 1e-4]))
    before = np.trace(ekf.covariance)
    ekf.predict(0.4, 0.2, 0.1)
    assert np.trace(ekf.covariance) > before
    assert ekf.mean[0] > 0


def test_update_with_correct_measurement_shrinks_uncertainty_and_pulls_estimate():
    truth = np.array([1.0, 1.0, 0.3])
    ekf = EKFLocalizer(LANDMARKS, truth + np.array([0.2, -0.15, 0.05]), np.diag([0.1, 0.1, 0.05]))
    before_error = np.linalg.norm(ekf.mean[:2] - truth[:2])
    for _ in range(5):
        for lm_id, (lx, ly) in LANDMARKS.items():
            r = math.hypot(lx - truth[0], ly - truth[1])
            b = normalize_angle(math.atan2(ly - truth[1], lx - truth[0]) - truth[2])
            assert ekf.update(lm_id, r, b)
    assert np.linalg.norm(ekf.mean[:2] - truth[:2]) < 0.1 * before_error
    assert np.trace(ekf.covariance) < 0.05


def test_covariance_stays_symmetric_positive_definite():
    ekf = EKFLocalizer(LANDMARKS, np.zeros(3), np.eye(3) * 0.01)
    for _ in range(200):
        ekf.predict(0.3, 0.5, 0.05)
        ekf.update(7, 3.0, 0.0)
    cov = ekf.covariance
    assert cov == pytest.approx(cov.T)
    assert np.all(np.linalg.eigvalsh(cov) > 0)


def test_bearing_innovation_is_wrapped():
    # Robot faces -x; landmark straight behind at +x: predicted bearing ~ +-pi.
    ekf = EKFLocalizer({1: (2.0, 0.0)}, np.array([0.0, 0.0, math.pi]), np.eye(3) * 0.01)
    accepted = ekf.update(1, 2.0, -math.pi + 0.01)  # same direction, opposite sign convention
    assert accepted
    assert abs(normalize_angle(ekf.mean[2] - math.pi)) < 0.05


def test_outlier_is_rejected_by_mahalanobis_gate():
    ekf = EKFLocalizer(LANDMARKS, np.zeros(3), np.eye(3) * 1e-4)
    mean_before = ekf.mean.copy()
    assert ekf.update(7, 6.0, 1.0) is False  # 3 m and ~57 deg off: impossible
    assert ekf.mean == pytest.approx(mean_before)
    assert ekf.rejected_updates == 1


def test_unknown_landmark_id_is_ignored():
    ekf = EKFLocalizer(LANDMARKS, np.zeros(3), np.eye(3) * 0.01)
    assert ekf.update(99, 1.0, 0.0) is False


def test_config_validation():
    with pytest.raises(ValueError):
        EKFConfig(range_std=0.0)
    with pytest.raises(ValueError):
        EKFLocalizer(LANDMARKS, np.zeros(2), np.eye(3))


# ---------------------------------------------------------------- self-calibrating (5-state) EKF
from amr.ekf import augmented_motion_jacobians, predict_augmented_state  # noqa: E402

WHEELBASE = 0.3


def test_augmented_prediction_applies_wheel_scale_factors():
    # True rim speeds are c * measured: with c_l = 1, c_r = 1.1 the robot turns left.
    state = np.array([0.0, 0.0, 0.0, 1.0, 1.1])
    nxt = predict_augmented_state(state, 0.5, 0.5, 1.0, WHEELBASE)
    assert nxt[2] > 0
    assert nxt[3:] == pytest.approx([1.0, 1.1])


def test_augmented_jacobian_matches_finite_differences():
    state = np.array([0.4, -0.3, 0.6, 1.01, 0.98])
    G = augmented_motion_jacobians(state, 0.35, 0.45, 0.05, WHEELBASE)
    numeric = numerical_jacobian_5(lambda s: predict_augmented_state(s, 0.35, 0.45, 0.05, WHEELBASE), state)
    assert G == pytest.approx(numeric, abs=1e-6)


def numerical_jacobian_5(f, x, eps=1e-6):
    columns = []
    for i in range(len(x)):
        step = np.zeros_like(x)
        step[i] = eps
        diff = f(x + step) - f(x - step)
        diff[2] = normalize_angle(diff[2])
        columns.append(diff / (2 * eps))
    return np.column_stack(columns)


def test_calibrating_filter_learns_the_wheel_scale_from_landmarks():
    # Simulate a robot whose right encoder over-reports by 2 %: true = measured / 1.02.
    rng = np.random.default_rng(0)
    landmarks = {
        i: (3 * math.cos(a), 3 * math.sin(a))
        for i, a in enumerate(np.linspace(0, 2 * math.pi, 8, endpoint=False))
    }
    truth = np.array([0.0, 0.0, 0.0])
    ekf = EKFLocalizer(
        landmarks, truth.copy(), np.eye(3) * 1e-4, wheelbase=WHEELBASE, estimate_wheel_scale=True
    )
    dt = 0.05
    for k in range(1600):
        true_l, true_r = (0.3, 0.4) if (k // 200) % 2 == 0 else (0.4, 0.3)  # alternate turning direction
        truth = predict_state(truth, *((true_r + true_l) / 2, (true_r - true_l) / WHEELBASE), dt)
        ekf.predict_wheels(true_l, true_r * 1.02, dt)
        if k % 2 == 0:
            for lm_id, (lx, ly) in landmarks.items():
                r = math.hypot(lx - truth[0], ly - truth[1]) + rng.normal(0, 0.005)
                b = normalize_angle(
                    math.atan2(ly - truth[1], lx - truth[0]) - truth[2] + rng.normal(0, 0.005)
                )
                ekf.update(lm_id, r, b)
    c_left, c_right = ekf.wheel_scale
    assert c_left == pytest.approx(1.0, abs=0.004)
    assert c_right == pytest.approx(1 / 1.02, abs=0.004)
    assert ekf.mean.shape == (3,)  # the pose interface is unchanged
    assert ekf.covariance.shape == (3, 3)


def test_three_state_filter_reports_unit_wheel_scale_and_requires_wheelbase_for_wheels():
    ekf = EKFLocalizer(LANDMARKS, np.zeros(3), np.eye(3) * 0.01)
    assert ekf.wheel_scale == (1.0, 1.0)
    with pytest.raises(ValueError):
        ekf.predict_wheels(0.1, 0.1, 0.05)  # no wheelbase given
    with pytest.raises(ValueError):
        EKFLocalizer(LANDMARKS, np.zeros(3), np.eye(3), estimate_wheel_scale=True)  # needs a wheelbase
