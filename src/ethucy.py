"""ETH/UCY pedestrian trajectory dataset loader."""

from __future__ import annotations

from pathlib import Path
from typing import Dict, List, Sequence, Tuple

import numpy as np

from .config import DATA_DIR, DEFAULT_MEAS_NOISE

ETHUCY_FILES: Dict[str, str] = {
    "zara01": "https://raw.githubusercontent.com/Habiba-Amroune/ETH-UCY-Preprocessing/main/UCY%20Processed%20data%20%2B%20Code/Zara%2001/Final_data_zara01.csv",
    "zara02": "https://raw.githubusercontent.com/Habiba-Amroune/ETH-UCY-Preprocessing/main/UCY%20Processed%20data%20%2B%20Code/Zara%2002/Final_data_zara02.csv",
    "eth_univ": "https://raw.githubusercontent.com/Habiba-Amroune/ETH-UCY-Preprocessing/main/ETH%20Processed%20data%20%2B%20Code/ETH_Univ/Final_data_eth_univ.csv",
    "eth_hotel": "https://raw.githubusercontent.com/Habiba-Amroune/ETH-UCY-Preprocessing/main/ETH%20Processed%20data%20%2B%20Code/ETH_Hotel/Final_data_eth_hotel.csv",
}

# zara02: 120 步窗口内最多可同时容纳 5 名完整轨迹行人
SCENE1_DATASET = "zara02"
SCENE1_STEPS = 120
SCENE1_MIN_PEDS = 3

# eth_hotel: 轨迹较短，60 步窗口内可容纳 3 名行人
SCENE2_DATASET = "eth_hotel"
SCENE2_STEPS = 60
SCENE2_MIN_PEDS = 3


def dataset_path(name: str, data_dir: Path | None = None) -> Path:
    root = data_dir or DATA_DIR
    return root / f"Final_data_{name}.csv"


def load_csv(path: Path) -> np.ndarray:
    if not path.exists():
        raise FileNotFoundError(
            f"未找到数据文件: {path}\n请先运行: python scripts/download_data.py"
        )
    return np.loadtxt(path, delimiter=",")


def unique_frames(data: np.ndarray) -> np.ndarray:
    return np.sort(np.unique(data[:, 0]))


def build_lookup(data: np.ndarray) -> Dict[Tuple[float, int], np.ndarray]:
    lookup: Dict[Tuple[float, int], np.ndarray] = {}
    for row in data:
        lookup[(float(row[0]), int(row[1]))] = row[2:4].astype(float)
    return lookup


def trajectories_by_ped(data: np.ndarray) -> Dict[int, np.ndarray]:
    ped_ids = np.unique(data[:, 1].astype(int))
    out: Dict[int, np.ndarray] = {}
    for pid in ped_ids:
        rows = data[data[:, 1] == pid]
        order = np.argsort(rows[:, 0])
        out[int(pid)] = rows[order][:, 2:4].astype(float)
    return out


def _ped_path_length(data: np.ndarray, pid: int, frames: Sequence[float]) -> float:
    pts = []
    for frame in frames:
        rows = data[(data[:, 0] == frame) & (data[:, 1] == pid)]
        if len(rows):
            pts.append(rows[0, 2:4])
    if len(pts) < 2:
        return 0.0
    pts = np.asarray(pts, dtype=float)
    return float(np.sum(np.linalg.norm(np.diff(pts, axis=0), axis=1)))


def select_pedestrians_full(
    data: np.ndarray,
    frames: Sequence[float],
    max_peds: int = 4,
) -> List[int]:
    frame_list = [float(f) for f in frames]
    candidates: List[Tuple[float, int]] = []

    for pid in np.unique(data[:, 1].astype(int)):
        pid = int(pid)
        if all(np.any((data[:, 0] == f) & (data[:, 1] == pid)) for f in frame_list):
            candidates.append((_ped_path_length(data, pid, frame_list), pid))

    candidates.sort(reverse=True)
    return [pid for _, pid in candidates[:max_peds]]


def _search_window(
    data: np.ndarray,
    all_frames: np.ndarray,
    steps: int,
    min_peds: int,
    max_peds: int,
) -> Tuple[int, List[int]] | None:
    if steps > len(all_frames):
        return None

    best_score: Tuple[int, float] | None = None
    best_start = 0
    best_peds: List[int] = []

    for start_idx in range(len(all_frames) - steps + 1):
        frames = all_frames[start_idx : start_idx + steps]
        peds = select_pedestrians_full(data, frames, max_peds=max_peds)
        if len(peds) < min_peds:
            continue
        total_path = sum(_ped_path_length(data, pid, frames) for pid in peds)
        score = (len(peds), total_path)
        if best_score is None or score > best_score:
            best_score = score
            best_start = start_idx
            best_peds = peds

    if not best_peds:
        return None
    return best_start, best_peds


def find_best_window(
    data: np.ndarray,
    steps: int,
    min_peds: int = 3,
    max_peds: int = 4,
    step_candidates: Sequence[int] | None = None,
) -> Tuple[int, List[int], int]:
    all_frames = unique_frames(data)
    candidates = list(step_candidates) if step_candidates else [steps, 80, 60, 40]
    # dedupe while preserving order
    seen = set()
    ordered_steps: List[int] = []
    for s in candidates:
        if s not in seen:
            seen.add(s)
            ordered_steps.append(s)

    for try_steps in ordered_steps:
        for min_try in (min_peds, max(2, min_peds - 1), 1):
            result = _search_window(data, all_frames, try_steps, min_try, max_peds)
            if result is not None:
                start, peds = result
                return start, peds, try_steps

    raise RuntimeError(
        f"未找到满足条件的时间窗口 (min_peds={min_peds}, steps={ordered_steps})"
    )


def build_scene_from_ethucy(
    dataset: str,
    steps: int,
    meas_noise: float = DEFAULT_MEAS_NOISE,
    max_peds: int = 4,
    min_peds: int = 3,
    step_candidates: Sequence[int] | None = None,
    seed: int | None = None,
    data_dir: Path | None = None,
) -> Tuple[np.ndarray, List[np.ndarray], np.ndarray, List[int], int, int]:
    path = dataset_path(dataset, data_dir)
    data = load_csv(path)
    all_frames = unique_frames(data)
    lookup = build_lookup(data)

    frame_start_idx, ped_ids, used_steps = find_best_window(
        data,
        steps,
        min_peds=min_peds,
        max_peds=max_peds,
        step_candidates=step_candidates,
    )
    frames = all_frames[frame_start_idx : frame_start_idx + used_steps]

    truths = np.zeros((len(ped_ids), used_steps, 2), dtype=float)
    for t, frame in enumerate(frames):
        for i, pid in enumerate(ped_ids):
            key = (float(frame), int(pid))
            truths[i, t] = lookup[key]

    rng = np.random.default_rng(seed)
    measurements: List[np.ndarray] = []
    for t in range(used_steps):
        noise = rng.normal(0.0, meas_noise, size=truths[:, t].shape)
        measurements.append(truths[:, t] + noise)

    return truths, measurements, frames, ped_ids, frame_start_idx, used_steps


def load_training_trajectories(data_dir: Path | None = None, min_len: int = 20) -> List[np.ndarray]:
    root = data_dir or DATA_DIR
    trajectories: List[np.ndarray] = []

    for name in ETHUCY_FILES:
        path = dataset_path(name, root)
        if not path.exists():
            continue
        data = load_csv(path)
        by_ped = trajectories_by_ped(data)
        for traj in by_ped.values():
            if len(traj) >= min_len:
                trajectories.append(traj)

    if not trajectories:
        raise FileNotFoundError(
            "未找到 ETH/UCY 训练数据，请先运行: python scripts/download_data.py"
        )
    return trajectories


def estimate_maneuver_interval(truths: np.ndarray) -> Tuple[int, int]:
    best_turn = -1.0
    best_angles = None

    for i in range(truths.shape[0]):
        vel = np.diff(truths[i], axis=0)
        if len(vel) < 3:
            continue
        angles = np.arctan2(vel[:, 1], vel[:, 0])
        delta = np.diff(angles)
        delta = (delta + np.pi) % (2 * np.pi) - np.pi
        total = float(np.sum(np.abs(delta)))
        if total > best_turn:
            best_turn = total
            best_angles = np.abs(delta)

    if best_angles is None:
        n = truths.shape[1]
        return n // 4, 3 * n // 4

    win = max(10, len(best_angles) // 3)
    kernel = np.ones(win) / win
    smooth = np.convolve(best_angles, kernel, mode="same")
    center = int(np.argmax(smooth))
    half = win // 2
    start = max(0, center - half)
    end = min(len(best_angles), center + half)
    return start, end + 1
