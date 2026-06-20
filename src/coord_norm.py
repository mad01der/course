"""Coordinate normalization utilities for trajectory learning."""

from __future__ import annotations

import numpy as np


def trajectory_displacements(traj: np.ndarray) -> np.ndarray:
    """(T, 2) positions -> (T-1, 2) displacements."""
    return np.diff(traj, axis=0).astype(np.float32)


def normalize_displacements(disp: np.ndarray, scale: float) -> np.ndarray:
    return disp / scale


def denormalize_displacements(disp: np.ndarray, scale: float) -> np.ndarray:
    return disp * scale


def local_relative_positions(buffer: np.ndarray) -> np.ndarray:
    """Express positions relative to the latest point (translation invariance)."""
    anchor = buffer[-1]
    return (buffer - anchor).astype(np.float32)


def heading_change_rate(buffer: np.ndarray, window: int = 5) -> float:
    """Estimate maneuver intensity from recent heading changes."""
    if len(buffer) < window + 1:
        return 0.0
    seg = buffer[-(window + 1) :]
    vel = np.diff(seg, axis=0)
    if len(vel) < 2:
        return 0.0
    angles = np.arctan2(vel[:, 1], vel[:, 0])
    delta = np.diff(angles)
    delta = (delta + np.pi) % (2 * np.pi) - np.pi
    return float(np.clip(np.mean(np.abs(delta)) / 0.35, 0.0, 1.0))
