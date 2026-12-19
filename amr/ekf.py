"""Extended Kalman Filter localisation with known landmark correspondences.

State ``mu = [x, y, theta]`` with covariance ``P``.

Prediction (odometry as control input ``u = (v, omega)`` measured by the wheel
encoders, mid-point unicycle model over ``dt``)::

    phi    = theta + omega dt / 2
    x'     = x + v dt cos(phi)
    y'     = y + v dt sin(phi)
    theta' = theta + omega dt

    P' = G P G^T + V M V^T,   M = diag(a1 v^2 + a2 omega^2 + m_v, a3 v^2 + a4 omega^2 + m_w)

Correction with a range-bearing observation ``z = (r, b)`` of landmark ``(l_x, l_y)``::

    dx, dy = l_x - x, l_y - y,   q = dx^2 + dy^2
    h(mu)  = [sqrt(q), atan2(dy, dx) - theta]
    H      = [[-dx/sqrt(q), -dy/sqrt(q),  0],
              [ dy/q,       -dx/q,       -1]]

The bearing innovation is wrapped to [-pi, pi]; observations whose squared
Mahalanobis distance exceeds the chi-square gate are rejected; the covariance is
updated in Joseph form ``(I - K H) P (I - K H)^T + K R K^T``, which keeps it
symmetric positive definite despite round-off.
"""

from __future__ import annotations

import math
from collections.abc import Mapping
from dataclasses import dataclass

import numpy as np

from amr.geometry import normalize_angle

# 99 % quantile of the chi-square distribution with 2 degrees of freedom.
CHI2_GATE_2DOF_99 = 9.21


@dataclass(frozen=True)
class EKFConfig:
    """Noise model of the filter.

    Attributes:
        alpha: (a1, a2, a3, a4) odometry noise coefficients: the variance of the
            measured v grows with a1 v^2 + a2 omega^2, that of omega with
            a3 v^2 + a4 omega^2 (Thrun, Burgard, Fox, *Probabilistic Robotics*, ch. 5).
        min_speed_std: Noise floor on v (m/s) so a standing robot still has some uncertainty.
        min_turn_std: Noise floor on omega (rad/s).
        range_std: Standard deviation of a range measurement (m).
        bearing_std: Standard deviation of a bearing measurement (rad).
        gate: Chi-square threshold for the innovation (2 DOF).
    """

    alpha: tuple[float, float, float, float] = (0.02, 0.002, 0.02, 0.05)
    min_speed_std: float = 0.01
    min_turn_std: float = 0.02
    # Twice the residual std. measured for the landmark extractor over 266 observations
    # (4.9 mm, 0.51 deg; see README "Measurement model"), as a margin for unmodelled effects.
    range_std: float = 0.01
    bearing_std: float = 0.0175
    gate: float = CHI2_GATE_2DOF_99
    wheel_scale_std: float = 0.05  # prior std of the encoder scale factors (self-calibrating filter)
    wheel_scale_drift: float = 1e-4  # random-walk std of the scale factors (1/sqrt(s))

    def __post_init__(self) -> None:
        if any(a < 0 for a in self.alpha):
            raise ValueError("alpha coefficients must be non-negative")
        for name in (
            "min_speed_std",
            "min_turn_std",
            "range_std",
            "bearing_std",
            "gate",
            "wheel_scale_std",
            "wheel_scale_drift",
        ):
            if getattr(self, name) <= 0:
                raise ValueError(f"{name} must be positive")


def predict_state(state: np.ndarray, v: float, omega: float, dt: float) -> np.ndarray:
    """Mid-point unicycle motion model."""
    x, y, theta = state
    phi = theta + omega * dt / 2.0
    return np.array(
        [x + v * dt * math.cos(phi), y + v * dt * math.sin(phi), normalize_angle(theta + omega * dt)]
    )


def motion_jacobians(state: np.ndarray, v: float, omega: float, dt: float) -> tuple[np.ndarray, np.ndarray]:
    """Jacobians of :func:`predict_state` w.r.t. the state (G) and the control (V)."""
    phi = state[2] + omega * dt / 2.0
    c, s = math.cos(phi), math.sin(phi)
    G = np.array([[1.0, 0.0, -v * dt * s], [0.0, 1.0, v * dt * c], [0.0, 0.0, 1.0]])
    V = np.array([[dt * c, -v * dt * dt * s / 2.0], [dt * s, v * dt * dt * c / 2.0], [0.0, dt]])
    return G, V


def expected_measurement(state: np.ndarray, landmark: tuple[float, float]) -> np.ndarray:
    dx, dy = landmark[0] - state[0], landmark[1] - state[1]
    return np.array([math.hypot(dx, dy), normalize_angle(math.atan2(dy, dx) - state[2])])


def measurement_jacobian(state: np.ndarray, landmark: tuple[float, float]) -> np.ndarray:
    """Jacobian of the range-bearing model w.r.t. the state."""
    dx, dy = landmark[0] - state[0], landmark[1] - state[1]
    q = dx * dx + dy * dy
    r = math.sqrt(q)
    return np.array([[-dx / r, -dy / r, 0.0], [dy / q, -dx / q, -1.0]])


def _wheel_twist(state: np.ndarray, u_left: float, u_right: float, wheelbase: float) -> tuple[float, float]:
    """Twist from measured rim speeds corrected by the scale factors (c_l, c_r) in ``state[3:5]``."""
    left, right = state[3] * u_left, state[4] * u_right
    return (right + left) / 2.0, (right - left) / wheelbase


def predict_augmented_state(
    state: np.ndarray, u_left: float, u_right: float, dt: float, wheelbase: float
) -> np.ndarray:
    """Motion model of the self-calibrating filter: the pose moves, the scale factors stay."""
    v, omega = _wheel_twist(state, u_left, u_right, wheelbase)
    return np.concatenate([predict_state(state[:3], v, omega, dt), state[3:5]])


def augmented_motion_jacobians(
    state: np.ndarray, u_left: float, u_right: float, dt: float, wheelbase: float
) -> np.ndarray:
    """5 x 5 Jacobian of :func:`predict_augmented_state` w.r.t. ``[x, y, theta, c_l, c_r]``.

    By the chain rule the scale-factor columns are ``V @ d(v, omega)/d(c_l, c_r)``.
    """
    v, omega = _wheel_twist(state, u_left, u_right, wheelbase)
    G_pose, V = motion_jacobians(state[:3], v, omega, dt)
    d_twist_d_scale = np.array([[u_left / 2.0, u_right / 2.0], [-u_left / wheelbase, u_right / wheelbase]])
    G = np.eye(5)
    G[:3, :3] = G_pose
    G[:3, 3:] = V @ d_twist_d_scale
    return G


class EKFLocalizer:
    """EKF over the planar pose, with a known map of point landmarks.

    With ``estimate_wheel_scale=True`` the state is augmented with the scale
    factors ``(c_l, c_r)`` of the two wheel encoders (true rim speed = c *
    measured). They are constant up to a slow random walk, and become
    observable through the landmark corrections while the robot moves. This
    removes the systematic odometry error that a white-noise motion model
    cannot represent (see the README).
    """

    def __init__(
        self,
        landmarks: Mapping[int, tuple[float, float]],
        initial_mean: np.ndarray,
        initial_covariance: np.ndarray,
        config: EKFConfig | None = None,
        wheelbase: float | None = None,
        estimate_wheel_scale: bool = False,
    ) -> None:
        mean = np.asarray(initial_mean, dtype=float)
        cov = np.asarray(initial_covariance, dtype=float)
        if mean.shape != (3,) or cov.shape != (3, 3):
            raise ValueError("initial mean must have shape (3,) and covariance (3, 3)")
        if estimate_wheel_scale and (wheelbase is None or wheelbase <= 0):
            raise ValueError("estimating the wheel scale needs a positive wheelbase")
        self.landmarks = dict(landmarks)
        self.config = config or EKFConfig()
        self.wheelbase = wheelbase
        self.estimates_wheel_scale = estimate_wheel_scale
        n = 5 if estimate_wheel_scale else 3
        self._x = np.zeros(n)
        self._x[:3] = mean
        self._P = np.zeros((n, n))
        self._P[:3, :3] = cov
        if estimate_wheel_scale:
            self._x[3:] = 1.0
            self._P[3:, 3:] = np.eye(2) * self.config.wheel_scale_std**2
        self._R = np.diag([self.config.range_std**2, self.config.bearing_std**2])
        self.accepted_updates = 0
        self.rejected_updates = 0

    @property
    def mean(self) -> np.ndarray:
        """Pose estimate ``[x, y, theta]``."""
        return self._x[:3].copy()

    @property
    def covariance(self) -> np.ndarray:
        """3 x 3 pose covariance (the pose block of the full covariance)."""
        return self._P[:3, :3].copy()

    @property
    def wheel_scale(self) -> tuple[float, float]:
        """Estimated encoder scale factors ``(c_l, c_r)``; (1, 1) when they are not estimated."""
        if not self.estimates_wheel_scale:
            return 1.0, 1.0
        return float(self._x[3]), float(self._x[4])

    @property
    def wheel_scale_std(self) -> tuple[float, float]:
        if not self.estimates_wheel_scale:
            return 0.0, 0.0
        return float(math.sqrt(self._P[3, 3])), float(math.sqrt(self._P[4, 4]))

    def _odometry_noise(self, v: float, omega: float) -> np.ndarray:
        cfg = self.config
        a1, a2, a3, a4 = cfg.alpha
        return np.diag(
            [
                a1 * v * v + a2 * omega * omega + cfg.min_speed_std**2,
                a3 * v * v + a4 * omega * omega + cfg.min_turn_std**2,
            ]
        )

    def predict(self, v: float, omega: float, dt: float) -> None:
        """Propagate the pose with an odometry twist (3-state filter only)."""
        if self.estimates_wheel_scale:
            raise ValueError("the self-calibrating filter needs wheel speeds: use predict_wheels")
        G, V = motion_jacobians(self._x, v, omega, dt)
        self._x = predict_state(self._x, v, omega, dt)
        self._P = G @ self._P @ G.T + V @ self._odometry_noise(v, omega) @ V.T

    def predict_wheels(self, u_left: float, u_right: float, dt: float) -> None:
        """Propagate the belief with the measured rim speeds of both wheels over ``dt``."""
        if self.wheelbase is None:
            raise ValueError("predict_wheels needs the wheelbase given to the constructor")
        if not self.estimates_wheel_scale:
            self.predict((u_right + u_left) / 2.0, (u_right - u_left) / self.wheelbase, dt)
            return
        v, omega = _wheel_twist(self._x, u_left, u_right, self.wheelbase)
        G = augmented_motion_jacobians(self._x, u_left, u_right, dt, self.wheelbase)
        _, V = motion_jacobians(self._x[:3], v, omega, dt)
        Q = np.zeros((5, 5))
        Q[:3, :3] = V @ self._odometry_noise(v, omega) @ V.T
        Q[3:, 3:] = np.eye(2) * self.config.wheel_scale_drift**2 * dt
        self._x = predict_augmented_state(self._x, u_left, u_right, dt, self.wheelbase)
        self._P = G @ self._P @ G.T + Q

    def update(self, landmark_id: int, measured_range: float, measured_bearing: float) -> bool:
        """Correct the belief with one observation. Returns False if it was not used."""
        landmark = self.landmarks.get(landmark_id)
        if landmark is None:
            return False
        n = len(self._x)
        H = np.zeros((2, n))
        H[:, :3] = measurement_jacobian(self._x, landmark)
        predicted = expected_measurement(self._x, landmark)
        innovation = np.array(
            [measured_range - predicted[0], normalize_angle(measured_bearing - predicted[1])]
        )
        S = H @ self._P @ H.T + self._R
        S_inv = np.linalg.inv(S)
        if float(innovation @ S_inv @ innovation) > self.config.gate:
            self.rejected_updates += 1
            return False

        K = self._P @ H.T @ S_inv
        self._x = self._x + K @ innovation
        self._x[2] = normalize_angle(self._x[2])
        I_KH = np.eye(n) - K @ H
        self._P = I_KH @ self._P @ I_KH.T + K @ self._R @ K.T
        self.accepted_updates += 1
        return True
