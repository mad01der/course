"""Regenerate RMSE plots only (requires prior full run or will re-run tracking)."""

from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from main import (  # noqa: E402
    RESULTS,
    SEED,
    run_tracker_on_ethucy,
    run_tracker_on_simulation,
)
from src.config import DEFAULT_MEAS_NOISE, SIM_MEAS_NOISE
from src.ethucy import (
    SCENE1_DATASET,
    SCENE1_MIN_PEDS,
    SCENE1_STEPS,
    SCENE2_DATASET,
    SCENE2_MIN_PEDS,
    SCENE2_STEPS,
)
from src.lstm_tracker import get_device, train_lstm
from src.lstm_optimized import train_optimized_models
from src.visualize import plot_rmse_curve


def main() -> None:
    device = get_device()
    print("训练模型...")
    model = train_lstm(device=device)
    opt_models = train_optimized_models(device=device)

    print("运行跟踪并生成 RMSE 图...")
    cross = run_tracker_on_ethucy(
        SCENE1_DATASET, SCENE1_STEPS, DEFAULT_MEAS_NOISE, model, opt_models, min_peds=SCENE1_MIN_PEDS
    )
    plot_rmse_curve(
        {"卡尔曼滤波": cross["kf_curve"], "LSTM基线": cross["lstm_curve"], "LSTM+优化": cross["lstm_opt_curve"]},
        "场景1：多人交叉",
        RESULTS / "scene1" / "rmse.png",
    )

    hotel = run_tracker_on_ethucy(
        SCENE2_DATASET, SCENE2_STEPS, DEFAULT_MEAS_NOISE, model, opt_models,
        min_peds=SCENE2_MIN_PEDS, seed=SEED + 1,
    )
    plot_rmse_curve(
        {"卡尔曼滤波": hotel["kf_curve"], "LSTM基线": hotel["lstm_curve"], "LSTM+优化": hotel["lstm_opt_curve"]},
        "场景2：复杂运动",
        RESULTS / "scene2" / "rmse.png",
    )

    sim = run_tracker_on_simulation(SIM_MEAS_NOISE, model, opt_models)
    plot_rmse_curve(
        {"卡尔曼滤波": sim["kf_curve"], "LSTM基线": sim["lstm_curve"], "LSTM+优化": sim["lstm_opt_curve"]},
        "场景3：机动目标",
        RESULTS / "scene3" / "rmse.png",
    )
    print("已更新 scene1/2/3/rmse.png")


if __name__ == "__main__":
    main()
