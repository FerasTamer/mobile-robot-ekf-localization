"""Kanayama (1990) Lyapunov-based trajectory tracking controller.

Adapted from FerasTamer/mobile-robot-pathfinding-simulator, where it is derived
and compared with Pure Pursuit and Stanley. Here it is fed the *estimated* pose,
so its tracking quality directly reflects the quality of the localisation.

A virtual reference robot moves along the path with ``s_r' = v_r``; with the
pose error in the robot frame ``(e_x, e_y, e_theta)``:

    v     = v_r cos(e_theta) + k_x e_x
    omega = omega_r + v_r (k_y e_y + k_theta sin(e_theta))
"""

from __future__ import annotations

import math
from dataclasses import dataclass, fields

from amr.geometry import Pose, normalize_angle
from amr.reference_path import ReferencePath


@dataclass(frozen=True)
class KanayamaConfig:
    reference_speed: float = 0.4  # m/s
    stop_gain: float = 1.2  # speed limited to stop_gain * remaining distance near the end (1/s)
    min_final_speed: float = 0.03  # m/s
    max_angular_speed: float = 4.0  # rad/s
    k_x: float = 2.0  # 1/s
    k_y: float = 25.0  # 1/m^2
    k_theta: float = 10.0  # 1/m

    def __post_init__(self) -> None:
        for f in fields(self):
            if getattr(self, f.name) <= 0:
                raise ValueError(f"{f.name} must be positive")

    def speed_for_remaining(self, remaining: float) -> float:
        if remaining <= 0:
            return 0.0
        return min(self.reference_speed, max(self.min_final_speed, self.stop_gain * remaining))


class KanayamaController:
    """Tracks a reference robot that moves along ``path`` in time."""

    def __init__(self, path: ReferencePath, config: KanayamaConfig | None = None) -> None:
        self.path = path
        self.config = config or KanayamaConfig()
        self.reference_s = 0.0
        self._last_time: float | None = None

    @property
    def reference_finished(self) -> bool:
        return self.reference_s >= self.path.length

    def _advance_reference(self, time: float) -> float:
        if self._last_time is not None and time > self._last_time:
            speed = self.config.speed_for_remaining(self.path.length - self.reference_s)
            self.reference_s = min(self.path.length, self.reference_s + speed * (time - self._last_time))
        self._last_time = time
        return self.config.speed_for_remaining(self.path.length - self.reference_s)

    def command(self, pose: Pose, time: float) -> tuple[float, float]:
        """Twist (v, omega) for the robot believed to be at ``pose`` at ``time``."""
        cfg = self.config
        v_r = self._advance_reference(time)
        x_r, y_r, theta_r = self.path.point_at(self.reference_s)
        omega_r = self.path.curvature_at(self.reference_s) * v_r
        dx, dy = x_r - pose.x, y_r - pose.y
        cos_t, sin_t = math.cos(pose.theta), math.sin(pose.theta)
        e_x = cos_t * dx + sin_t * dy
        e_y = -sin_t * dx + cos_t * dy
        e_theta = normalize_angle(theta_r - pose.theta)
        v = v_r * math.cos(e_theta) + cfg.k_x * e_x
        omega = omega_r + v_r * (cfg.k_y * e_y + cfg.k_theta * math.sin(e_theta))
        return v, max(-cfg.max_angular_speed, min(cfg.max_angular_speed, omega))
