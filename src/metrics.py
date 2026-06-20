"""Evaluation metrics for multi-target tracking."""

from __future__ import annotations

from typing import List, Tuple

import numpy as np
from scipy.optimize import linear_sum_assignment

from .config import MATCH_DISTANCE


def _mean_rmse(est: np.ndarray, truth: np.ndarray) -> float:
    length = min(len(est), len(truth))
    if length == 0:
        return float("inf")
    err = est[:length] - truth[:length]
    return float(np.sqrt(np.mean(np.sum(err**2, axis=1))))


def match_tracks_to_truth(
    estimated: List[np.ndarray],
    truths: np.ndarray,
    match_distance: float | None = None,
) -> List[Tuple[int, int]]:
    """Match estimated tracks to ground-truth targets (one-to-one, min mean RMSE)."""
    num_truth = truths.shape[0]
    num_est = len(estimated)
    if num_est == 0:
        return []

    cost = np.full((num_truth, num_est), np.inf, dtype=float)
    for ei, est in enumerate(estimated):
        if len(est) == 0:
            continue
        for j in range(num_truth):
            cost[j, ei] = _mean_rmse(est, truths[j])

    row_ind, col_ind = linear_sum_assignment(cost)
    return [(int(ei), int(j)) for j, ei in zip(row_ind, col_ind)]


def rmse_per_step(est: np.ndarray, truth: np.ndarray) -> np.ndarray:
    length = min(len(est), len(truth))
    if length == 0:
        return np.array([np.nan])
    err = est[:length] - truth[:length]
    return np.sqrt(np.sum(err**2, axis=1))


def aggregate_rmse(
    estimated_histories: List[np.ndarray],
    truths: np.ndarray,
    match_distance: float | None = None,
) -> Tuple[float, np.ndarray]:
    dist = MATCH_DISTANCE if match_distance is None else match_distance
    matches = match_tracks_to_truth(estimated_histories, truths, match_distance=dist)
    if not matches:
        return float("nan"), np.array([])

    per_step_errors: List[np.ndarray] = []
    for ei, ti in matches:
        per_step_errors.append(rmse_per_step(estimated_histories[ei], truths[ti]))

    max_len = truths.shape[1]
    stack = np.full((len(per_step_errors), max_len), np.nan)
    for i, err in enumerate(per_step_errors):
        stack[i, : len(err)] = err
    mean_curve = np.nanmean(stack, axis=0)
    overall = float(np.nanmean(stack))
    return overall, mean_curve


def rmse_in_interval(mean_curve: np.ndarray, start: int, end: int) -> float:
    segment = mean_curve[start:end]
    if segment.size == 0:
        return float("nan")
    return float(np.nanmean(segment))
