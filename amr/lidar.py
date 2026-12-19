"""Simulated 2D LiDAR (PyBullet ray casting) and landmark extraction from a scan.

A scan is a fan of horizontal rays from the sensor; each returns the range to the
first surface it hits, plus Gaussian range noise. Landmarks are extracted from the
beams that hit a landmark cylinder. The landmark *identity* is taken from the hit
body (EKF "with known correspondences", *Probabilistic Robotics* sec. 7.4); its
range and bearing are estimated from the noisy ranges and beam angles only.
"""

from __future__ import annotations

import math
from collections import defaultdict
from dataclasses import dataclass

import numpy as np
import pybullet as p

from amr.geometry import normalize_angle
from amr.world import World

NO_HIT = -1


@dataclass(frozen=True)
class LidarConfig:
    num_beams: int = 360
    max_range: float = 6.0
    range_std: float = 0.01  # m
    min_hits: int = 3  # beams needed on a landmark before it counts as observed

    def __post_init__(self) -> None:
        if self.num_beams < 4 or self.max_range <= 0 or self.range_std < 0 or self.min_hits < 1:
            raise ValueError("invalid LiDAR configuration")


@dataclass(frozen=True)
class Scan:
    """One sweep. Angles are in the sensor frame (0 = robot forward, CCW positive)."""

    angles: tuple[float, ...]
    ranges: tuple[float, ...]
    hit_body_ids: tuple[int, ...]


@dataclass(frozen=True)
class LandmarkObservation:
    """Range and bearing of a landmark centre, in the LiDAR frame."""

    landmark_index: int
    range: float
    bearing: float
    beams: int


def scan(world: World, config: LidarConfig, rng: np.random.Generator | None) -> Scan:
    """Cast ``num_beams`` rays around the sensor. ``rng=None`` gives a noise-free scan."""
    origin = world.lidar_origin()
    heading = world.true_pose().theta
    angles = [2 * math.pi * i / config.num_beams - math.pi for i in range(config.num_beams)]
    starts = [origin] * config.num_beams
    ends = [
        (
            origin[0] + config.max_range * math.cos(heading + a),
            origin[1] + config.max_range * math.sin(heading + a),
            origin[2],
        )
        for a in angles
    ]
    results = p.rayTestBatch(starts, ends, physicsClientId=world.client)
    ranges, bodies = [], []
    for body_id, _, fraction, _, _ in results:
        if body_id == NO_HIT:
            ranges.append(config.max_range)
            bodies.append(NO_HIT)
            continue
        measured = fraction * config.max_range
        if rng is not None and config.range_std > 0:
            measured += rng.normal(0.0, config.range_std)
        ranges.append(min(max(measured, 0.0), config.max_range))
        bodies.append(body_id)
    return Scan(tuple(angles), tuple(ranges), tuple(bodies))


def _circular_mean(angles: list[float]) -> float:
    return math.atan2(sum(math.sin(a) for a in angles), sum(math.cos(a) for a in angles))


def _centre_distance(ranges: list[float], offsets: list[float], radius: float) -> float:
    """Distance to the centre of a circle of known radius from beams hitting its near side.

    A beam at angle offset ``d`` from the centre direction that hits at range ``r``
    satisfies ``D = r cos d + sqrt(radius^2 - (r sin d)^2)``; the estimates are averaged.
    """
    estimates = []
    for r, d in zip(ranges, offsets, strict=True):
        chord = (r * math.sin(d)) ** 2
        if chord <= radius * radius:
            estimates.append(r * math.cos(d) + math.sqrt(radius * radius - chord))
    if not estimates:
        return min(ranges) + radius
    return sum(estimates) / len(estimates)


def extract_landmarks(
    world: World, result: Scan, config: LidarConfig | None = None
) -> list[LandmarkObservation]:
    """Group the beams by the landmark they hit and estimate each landmark's centre."""
    config = config or LidarConfig()
    index_of = {body: i for i, body in enumerate(world.landmark_body_ids)}
    beams: dict[int, list[tuple[float, float]]] = defaultdict(list)
    for angle, rng_, body in zip(result.angles, result.ranges, result.hit_body_ids, strict=True):
        if body in index_of:
            beams[index_of[body]].append((angle, rng_))

    radius = world.config.landmark_radius
    observations = []
    for index, hits in sorted(beams.items()):
        if len(hits) < config.min_hits:
            continue
        angles = [a for a, _ in hits]
        bearing = _circular_mean(angles)
        offsets = [normalize_angle(a - bearing) for a in angles]
        distance = _centre_distance([r for _, r in hits], offsets, radius)
        observations.append(LandmarkObservation(index, distance, bearing, len(hits)))
    return observations


def to_robot_frame(observation: LandmarkObservation, lidar_offset_x: float) -> tuple[float, float]:
    """Convert a LiDAR-frame observation to range and bearing from the robot's axle centre."""
    x = lidar_offset_x + observation.range * math.cos(observation.bearing)
    y = observation.range * math.sin(observation.bearing)
    return math.hypot(x, y), math.atan2(y, x)
