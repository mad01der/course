"""Plot helpers for simulation results."""

from __future__ import annotations

from pathlib import Path
from typing import Dict, Iterable, List, Optional

import matplotlib.pyplot as plt
import numpy as np

plt.rcParams["font.sans-serif"] = ["SimHei", "Microsoft YaHei", "Arial Unicode MS", "DejaVu Sans"]
plt.rcParams["axes.unicode_minus"] = False

TRUTH_COLORS = ["#1f77b4", "#ff7f0e", "#2ca02c", "#d62728"]
KF_COLOR = "#555555"
LSTM_COLOR = "#9467bd"
LSTM_OPT_COLOR = "#e377c2"


def _style_trajectory_axes(ax, title: str, label_fontsize: int = 16, tick_fontsize: int = 14) -> None:
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.set_title(title, fontsize=label_fontsize, fontweight="bold")
    ax.set_xlabel("x / m", fontsize=label_fontsize)
    ax.set_ylabel("y / m", fontsize=label_fontsize)
    ax.tick_params(axis="both", labelsize=tick_fontsize)


def _plot_single_trajectories(
    truths: np.ndarray,
    estimates: List[np.ndarray],
    estimate_color: str,
    estimate_label: str,
    title: str,
    save_path: Path,
    subtitle: Optional[str] = None,
) -> None:
    del subtitle
    fig, ax = plt.subplots(figsize=(8, 6))

    for hist in estimates:
        ax.plot(
            hist[:, 0], hist[:, 1],
            color=estimate_color, alpha=0.55, linewidth=1.2, zorder=1, label="_est",
        )

    for i in range(truths.shape[0]):
        ax.plot(
            truths[i, :, 0], truths[i, :, 1],
            "-", color=TRUTH_COLORS[i % len(TRUTH_COLORS)],
            linewidth=2.2, alpha=1.0, zorder=10 + i,
            solid_capstyle="round", label=f"真值-目标{i + 1}",
        )

    ax.plot([], [], color=estimate_color, alpha=0.75, linewidth=1.2, label=estimate_label)
    _style_trajectory_axes(ax, title)
    ax.legend(frameon=False, fontsize=12)
    fig.tight_layout()
    fig.savefig(save_path, dpi=160)
    plt.close(fig)


def plot_trajectory_results(
    truths: np.ndarray,
    kf_histories: List[np.ndarray],
    lstm_histories: List[np.ndarray],
    lstm_opt_histories: List[np.ndarray],
    scene_title: str,
    out_dir: Path,
    subtitle: Optional[str] = None,
) -> None:
    """分别保存 KF、LSTM 基线与 LSTM+ 的轨迹图（各含真值 + 对应估计）。"""
    out_dir.mkdir(parents=True, exist_ok=True)
    _plot_single_trajectories(
        truths, kf_histories, KF_COLOR, "卡尔曼滤波",
        scene_title, out_dir / "trajectories_kf.png", subtitle=subtitle,
    )
    _plot_single_trajectories(
        truths, lstm_histories, LSTM_COLOR, "LSTM基线",
        scene_title, out_dir / "trajectories_lstm.png", subtitle=subtitle,
    )
    _plot_single_trajectories(
        truths, lstm_opt_histories, LSTM_OPT_COLOR, "LSTM+优化",
        scene_title, out_dir / "trajectories_lstm_opt.png", subtitle=subtitle,
    )


def _style_rmse_axes(ax, title: str, label_fontsize: int = 16, tick_fontsize: int = 14) -> None:
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.set_title(title, fontsize=label_fontsize, fontweight="bold")
    ax.set_xlabel("时间步", fontsize=label_fontsize)
    ax.set_ylabel("RMSE / m", fontsize=label_fontsize)
    ax.tick_params(axis="both", labelsize=tick_fontsize)


def plot_rmse_curve(
    curves: Dict[str, np.ndarray],
    title: str,
    save_path: Path,
    subtitle: Optional[str] = None,
) -> None:
    del subtitle  # RMSE 图不使用副标题，保持坐标轴简洁
    fig, ax = plt.subplots(figsize=(8, 5))
    for label, curve in curves.items():
        y = np.asarray(curve, dtype=float)
        x = np.arange(len(y))
        valid = np.isfinite(y)
        ax.plot(x[valid], y[valid], linewidth=2, label=label)
    _style_rmse_axes(ax, title)
    ax.legend(frameon=False, fontsize=14)
    fig.tight_layout()
    fig.savefig(save_path, dpi=160)
    plt.close(fig)


def plot_noise_sweep(
    noise_levels: Iterable[float],
    kf_rmse: List[float],
    lstm_rmse: List[float],
    save_path: Path,
    subtitle: Optional[str] = None,
) -> None:
    fig, ax = plt.subplots(figsize=(8, 5))
    xs = list(noise_levels)
    ax.plot(xs, kf_rmse, "o-", linewidth=2, label="卡尔曼滤波")
    ax.plot(xs, lstm_rmse, "s-", linewidth=2, label="LSTM跟踪")
    ax.set_title("场景4：观测噪声鲁棒性对比", fontsize=13, fontweight="bold")
    ax.set_xlabel(f"{subtitle}\n观测噪声标准差 σ / m" if subtitle else "观测噪声标准差 σ / m")
    ax.set_ylabel("总体 RMSE / m")
    ax.grid(True, alpha=0.3)
    ax.legend()
    fig.tight_layout()
    fig.savefig(save_path, dpi=160)
    plt.close(fig)
