"""Planar geometry helpers shared by every module.

World frame: x forward / right, y left / up, z up (PyBullet convention), metres.
Heading ``theta`` is measured counter-clockwise from +x, in radians.
"""

from __future__ import annotations

import math
from dataclasses import dataclass


@dataclass(frozen=True)
class Pose:
    """Planar robot pose in the world frame."""

    x: float
    y: float
    theta: float


def normalize_angle(angle: float) -> float:
    """Wrap an angle to [-pi, pi]."""
    return math.atan2(math.sin(angle), math.cos(angle))


def wheel_speeds_from_twist(v: float, omega: float, wheelbase: float) -> tuple[float, float]:
    """Inverse kinematics of a differential drive: (v, omega) -> (v_left, v_right) in m/s."""
    half = omega * wheelbase / 2.0
    return v - half, v + half


def twist_from_wheel_speeds(v_left: float, v_right: float, wheelbase: float) -> tuple[float, float]:
    """Forward kinematics of a differential drive: (v_left, v_right) -> (v, omega)."""
    return (v_right + v_left) / 2.0, (v_right - v_left) / wheelbase


def saturate_wheel_speeds(v_left: float, v_right: float, limit: float) -> tuple[float, float]:
    """Scale both wheels by the same factor so neither exceeds ``limit`` (keeps the curvature)."""
    largest = max(abs(v_left), abs(v_right))
    if largest <= limit:
        return v_left, v_right
    scale = limit / largest
    return v_left * scale, v_right * scale
