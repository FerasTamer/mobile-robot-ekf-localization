"""Wheel-encoder odometry with calibration error and noise (dead reckoning)."""

from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np

from amr.geometry import Pose, normalize_angle, twist_from_wheel_speeds


@dataclass(frozen=True)
class OdometryConfig:
    """Encoder error model.

    Attributes:
        left_scale_error / right_scale_error: Relative calibration error of each
            wheel (e.g. 0.02 = the encoder reports 2 % more than the true speed,
            as with a wrong wheel radius). Systematic: it makes odometry drift.
        speed_noise_std: Random noise added to each measured rim speed (m/s).
    """

    left_scale_error: float = 0.0
    right_scale_error: float = 0.0
    speed_noise_std: float = 0.0

    def __post_init__(self) -> None:
        if self.speed_noise_std < 0:
            raise ValueError("speed_noise_std must be non-negative")


class WheelOdometry:
    """Integrates measured wheel speeds into a pose estimate."""

    def __init__(self, start: Pose, wheelbase: float, config: OdometryConfig | None = None) -> None:
        if wheelbase <= 0:
            raise ValueError("wheelbase must be positive")
        self.pose = start
        self.wheelbase = wheelbase
        self.config = config or OdometryConfig()

    def measure(self, v_left: float, v_right: float, rng: np.random.Generator | None) -> tuple[float, float]:
        """Encoder reading of the true rim speeds: calibration error plus noise -> (left, right)."""
        cfg = self.config
        left = v_left * (1.0 + cfg.left_scale_error)
        right = v_right * (1.0 + cfg.right_scale_error)
        if rng is not None and cfg.speed_noise_std > 0:
            left += rng.normal(0.0, cfg.speed_noise_std)
            right += rng.normal(0.0, cfg.speed_noise_std)
        return left, right

    def update(
        self, v_left: float, v_right: float, dt: float, rng: np.random.Generator | None
    ) -> tuple[float, float]:
        """Measure, integrate over ``dt`` (mid-point model) and return the measured rim speeds."""
        left, right = self.measure(v_left, v_right, rng)
        v, omega = twist_from_wheel_speeds(left, right, self.wheelbase)
        phi = self.pose.theta + omega * dt / 2.0
        self.pose = Pose(
            self.pose.x + v * dt * math.cos(phi),
            self.pose.y + v * dt * math.sin(phi),
            normalize_angle(self.pose.theta + omega * dt),
        )
        return left, right
