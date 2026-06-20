"""Target motion simulation and noisy measurement generation."""

from __future__ import annotations

from dataclasses import dataclass
from typing import List, Tuple

import numpy as np

from .config import DT, ETHUCY_DT


@dataclass
class TargetSpec:
    motion: str
    x0: float
    y0: float
    vx: float = 0.0
    vy: float = 0.0
    turn_rate: float = 0.0
    segment_steps: int | None = None


def _cv_step(state: np.ndarray, dt: float) -> np.ndarray:
    x, vx, y, vy = state
    return np.array([x + vx * dt, vx, y + vy * dt, vy], dtype=float)


def _ct_step(state: np.ndarray, omega: float, dt: float) -> np.ndarray:
    x, vx, y, vy = state
    if abs(omega) < 1e-8:
        return _cv_step(state, dt)
    sin_w = np.sin(omega * dt)
    cos_w = np.cos(omega * dt)
    nx = x + (vx * sin_w + vy * (cos_w - 1.0)) / omega
    nvy = vx * cos_w - vy * sin_w
    ny = y + (vx * (1.0 - cos_w) + vy * sin_w) / omega
    nvx = vx * cos_w - vy * sin_w
    return np.array([nx, nvx, ny, nvy], dtype=float)


def simulate_target(spec: TargetSpec, steps: int, dt: float = DT) -> np.ndarray:
    """Return true positions with shape (steps, 2)."""
    state = np.array([spec.x0, spec.vx, spec.y0, spec.vy], dtype=float)
    positions = np.zeros((steps, 2), dtype=float)
    positions[0] = state[[0, 2]]

    for k in range(1, steps):
        if spec.motion == "cv":
            state = _cv_step(state, dt)
        elif spec.motion == "ct":
            state = _ct_step(state, spec.turn_rate, dt)
        elif spec.motion == "mixed":
            if spec.segment_steps and k % spec.segment_steps == 0:
                spec.turn_rate *= -1.0
            state = _ct_step(state, spec.turn_rate, dt)
        elif spec.motion == "cv_ct":
            switch = spec.segment_steps if spec.segment_steps is not None else steps // 2
            if k < switch:
                state = _cv_step(state, dt)
            else:
                state = _ct_step(state, spec.turn_rate, dt)
        else:
            raise ValueError(f"Unknown motion type: {spec.motion}")
        positions[k] = state[[0, 2]]
    return positions


def simulate_scene(
    specs: List[TargetSpec],
    steps: int,
    meas_noise: float,
    dt: float = DT,
    miss_prob: float = 0.0,
    clutter_rate: float = 0.0,
    seed: int | None = None,
) -> Tuple[np.ndarray, List[np.ndarray], List[np.ndarray]]:
    """
    Simulate a multi-target scene.

    Returns
    -------
    truths : (num_targets, steps, 2)
    measurements : list length steps; each item shape (M, 2)
    target_ids : list length steps; each item shape (M,) with GT target index
    """
    rng = np.random.default_rng(seed)
    truths = np.stack([simulate_target(spec, steps, dt) for spec in specs], axis=0)
    num_targets = truths.shape[0]

    measurements: List[np.ndarray] = []
    target_ids: List[np.ndarray] = []

    x_min, x_max = truths[:, :, 0].min() - 20, truths[:, :, 0].max() + 20
    y_min, y_max = truths[:, :, 1].min() - 20, truths[:, :, 1].max() + 20

    for t in range(steps):
        pts: List[np.ndarray] = []
        ids: List[int] = []
        for i in range(num_targets):
            if rng.random() >= miss_prob:
                noise = rng.normal(0.0, meas_noise, size=2)
                pts.append(truths[i, t] + noise)
                ids.append(i)
        clutter_n = rng.poisson(clutter_rate)
        if clutter_n > 0:
            clutter = np.column_stack(
                [
                    rng.uniform(x_min, x_max, clutter_n),
                    rng.uniform(y_min, y_max, clutter_n),
                ]
            )
            pts.extend(clutter)
            ids.extend([-1] * clutter_n)
        if pts:
            measurements.append(np.asarray(pts, dtype=float))
            target_ids.append(np.asarray(ids, dtype=int))
        else:
            measurements.append(np.empty((0, 2), dtype=float))
            target_ids.append(np.empty((0,), dtype=int))

    return truths, measurements, target_ids


def generate_training_trajectories(
    count: int,
    min_steps: int = 80,
    max_steps: int = 140,
    seed: int = 42,
) -> List[np.ndarray]:
    """Generate diverse trajectories for LSTM training."""
    rng = np.random.default_rng(seed)
    trajectories: List[np.ndarray] = []

    for _ in range(count):
        steps = int(rng.integers(min_steps, max_steps + 1))
        motion = rng.choice(["cv", "ct", "mixed"])
        spec = TargetSpec(
            motion=motion,
            x0=float(rng.uniform(-80, 80)),
            y0=float(rng.uniform(-80, 80)),
            vx=float(rng.uniform(-8, 8)),
            vy=float(rng.uniform(-8, 8)),
            turn_rate=float(rng.uniform(-0.25, 0.25)),
            segment_steps=int(rng.integers(25, 60)),
        )
        trajectories.append(simulate_target(spec, steps))
    return trajectories


def scene3_target_specs() -> List[TargetSpec]:
    """
    场景3：仿真机动目标
    - 目标1：先直线再协调转弯（明显弧线）
    - 目标2/3：匀速目标作为对照
    """
    return [
        TargetSpec("cv_ct", x0=-35.0, y0=5.0, vx=6.0, vy=0.0, turn_rate=0.35, segment_steps=50),
        TargetSpec("cv", x0=30.0, y0=-35.0, vx=-2.5, vy=4.0),
        TargetSpec("cv", x0=-15.0, y0=-30.0, vx=3.0, vy=3.5),
    ]

