"""
传统卡尔曼滤波与深度学习轨迹预测的多目标跟踪性能分析

运行方式:
    conda activate course
    python scripts/download_data.py   # 首次运行：下载 ETH/UCY 数据
    python main.py
"""

from __future__ import annotations

import sys
from pathlib import Path

if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
if hasattr(sys.stderr, "reconfigure"):
    sys.stderr.reconfigure(encoding="utf-8", errors="replace")

import torch

from src.config import (
    DATA_DIR,
    DEFAULT_MEAS_NOISE,
    SIM_DT,
    SIM_GATE_THRESHOLD,
    SIM_MANEUVER_START,
    SIM_MATCH_DISTANCE,
    SIM_MEAS_NOISE,
    SIM_STEPS,
)
from src.ethucy import (
    SCENE1_DATASET,
    SCENE1_MIN_PEDS,
    SCENE1_STEPS,
    SCENE2_DATASET,
    SCENE2_MIN_PEDS,
    SCENE2_STEPS,
    build_scene_from_ethucy,
    estimate_maneuver_interval,
)
from src.kalman_tracker import MultiTargetKalmanTracker
from src.lstm_optimized import MultiTargetOptimizedLSTMTracker, train_optimized_models
from src.lstm_tracker import MultiTargetLSTMTracker, get_device, train_lstm
from src.metrics import aggregate_rmse, rmse_in_interval
from src.report import save_results_readme, save_summary_json
from src.simulation import scene3_target_specs, simulate_scene
from src.visualize import plot_rmse_curve, plot_trajectory_results


ROOT = Path(__file__).resolve().parent
RESULTS = ROOT / "results"
SEED = 42


def run_tracker_on_ethucy(
    dataset: str,
    steps: int,
    meas_noise: float,
    model,
    opt_models,
    min_peds: int = 3,
    seed: int = SEED,
) -> dict:
    truths, measurements, frames, ped_ids, frame_start, used_steps = build_scene_from_ethucy(
        dataset=dataset,
        steps=steps,
        meas_noise=meas_noise,
        min_peds=min_peds,
        seed=seed,
    )

    kf_tracker = MultiTargetKalmanTracker(meas_noise=meas_noise)
    lstm_tracker = MultiTargetLSTMTracker(model=model)
    lstm_opt_tracker = MultiTargetOptimizedLSTMTracker(models=opt_models, meas_noise=meas_noise)

    for t in range(used_steps):
        kf_tracker.step(measurements[t])
        lstm_tracker.step(measurements[t])
        lstm_opt_tracker.step(measurements[t])

    kf_hist = kf_tracker.collect_histories()
    lstm_hist = lstm_tracker.collect_histories()
    lstm_opt_hist = lstm_opt_tracker.collect_histories()
    kf_rmse, kf_curve = aggregate_rmse(kf_hist, truths)
    lstm_rmse, lstm_curve = aggregate_rmse(lstm_hist, truths)
    lstm_opt_rmse, lstm_opt_curve = aggregate_rmse(lstm_opt_hist, truths)

    return {
        "source": f"ETH/UCY ({dataset})",
        "dataset": dataset,
        "frame_start": int(frame_start),
        "used_steps": int(used_steps),
        "frames": frames,
        "ped_ids": [int(x) for x in ped_ids],
        "meas_noise": meas_noise,
        "truths": truths,
        "kf_hist": kf_hist,
        "lstm_hist": lstm_hist,
        "lstm_opt_hist": lstm_opt_hist,
        "kf_rmse": kf_rmse,
        "lstm_rmse": lstm_rmse,
        "lstm_opt_rmse": lstm_opt_rmse,
        "kf_curve": kf_curve,
        "lstm_curve": lstm_curve,
        "lstm_opt_curve": lstm_opt_curve,
    }


def run_tracker_on_simulation(
    meas_noise: float,
    model,
    opt_models,
    seed: int = SEED + 2,
) -> dict:
    specs = scene3_target_specs()
    truths, measurements, _ = simulate_scene(
        specs, SIM_STEPS, meas_noise, dt=SIM_DT, seed=seed
    )

    kf_tracker = MultiTargetKalmanTracker(
        meas_noise=meas_noise, dt=SIM_DT, gate_threshold=SIM_GATE_THRESHOLD
    )
    lstm_tracker = MultiTargetLSTMTracker(model=model, gate_threshold=SIM_GATE_THRESHOLD)
    lstm_opt_tracker = MultiTargetOptimizedLSTMTracker(
        models=opt_models, dt=SIM_DT, meas_noise=meas_noise, gate_threshold=SIM_GATE_THRESHOLD
    )

    for t in range(SIM_STEPS):
        kf_tracker.step(measurements[t])
        lstm_tracker.step(measurements[t])
        lstm_opt_tracker.step(measurements[t])

    kf_hist = kf_tracker.collect_histories()
    lstm_hist = lstm_tracker.collect_histories()
    lstm_opt_hist = lstm_opt_tracker.collect_histories()

    kf_rmse, kf_curve = aggregate_rmse(kf_hist, truths, match_distance=SIM_MATCH_DISTANCE)
    lstm_rmse, lstm_curve = aggregate_rmse(lstm_hist, truths, match_distance=SIM_MATCH_DISTANCE)
    lstm_opt_rmse, lstm_opt_curve = aggregate_rmse(lstm_opt_hist, truths, match_distance=SIM_MATCH_DISTANCE)

    return {
        "source": "仿真生成",
        "dataset": "simulation",
        "frame_start": None,
        "used_steps": SIM_STEPS,
        "dt": SIM_DT,
        "ped_ids": list(range(len(specs))),
        "targets_desc": "目标1: 直线+转弯(cv_ct); 目标2/3: 匀速(cv)",
        "meas_noise": meas_noise,
        "truths": truths,
        "kf_hist": kf_hist,
        "lstm_hist": lstm_hist,
        "lstm_opt_hist": lstm_opt_hist,
        "kf_rmse": kf_rmse,
        "lstm_rmse": lstm_rmse,
        "lstm_opt_rmse": lstm_opt_rmse,
        "kf_curve": kf_curve,
        "lstm_curve": lstm_curve,
        "lstm_opt_curve": lstm_opt_curve,
        "maneuver_start": SIM_MANEUVER_START,
        "maneuver_end": SIM_STEPS,
    }


def print_summary(name: str, result: dict) -> None:
    print(f"\n=== {name} ===")
    print(f"来源: {result['source']}")
    if result.get("frame_start") is not None:
        print(
            f"数据集: {result['dataset']}  窗口起点: {result['frame_start']}  "
            f"步数: {result['used_steps']}  行人ID: {result['ped_ids']}"
        )
    else:
        print(f"步数: {result['used_steps']}  目标数: {len(result['ped_ids'])}  σ={result['meas_noise']}m")
        if result.get("targets_desc"):
            print(f"设置: {result['targets_desc']}")
    print(f"KF      总体 RMSE: {result['kf_rmse']:.3f} m")
    print(f"LSTM    总体 RMSE: {result['lstm_rmse']:.3f} m")
    print(f"LSTM+   总体 RMSE: {result['lstm_opt_rmse']:.3f} m")
    if "maneuver_start" in result:
        ms, me = result["maneuver_start"], result["maneuver_end"]
        kf_seg = rmse_in_interval(result["kf_curve"], ms, me)
        lstm_seg = rmse_in_interval(result["lstm_curve"], ms, me)
        opt_seg = rmse_in_interval(result["lstm_opt_curve"], ms, me)
        print(f"机动段({ms}-{me}) KF RMSE   : {kf_seg:.3f} m")
        print(f"机动段({ms}-{me}) LSTM RMSE : {lstm_seg:.3f} m")
        print(f"机动段({ms}-{me}) LSTM+ RMSE: {opt_seg:.3f} m")


def ensure_data() -> None:
    sample = DATA_DIR / f"Final_data_{SCENE1_DATASET}.csv"
    if not sample.exists():
        print("未检测到 ETH/UCY 数据，请先运行:")
        print("  python scripts/download_data.py")
        sys.exit(1)


def main() -> None:
    ensure_data()
    RESULTS.mkdir(exist_ok=True)
    for i in (1, 2, 3):
        (RESULTS / f"scene{i}").mkdir(exist_ok=True)

    device = get_device()
    if device.type == "cuda":
        print(f"使用 GPU: {torch.cuda.get_device_name(0)}")
    else:
        print("未检测到 GPU，使用 CPU")

    print("训练 LSTM 基线（ETH/UCY 真实轨迹 + 仿真轨迹）...")
    model = train_lstm(device=device)
    print("训练 LSTM+（位移 LSTM + 关联 MLP + KF 融合）...")
    opt_models = train_optimized_models(device=device)

    # ---------- 场景1：真实数据 ----------
    print("\n【场景1】UCY-Zara02 多人交叉（真实数据）")
    cross = run_tracker_on_ethucy(
        SCENE1_DATASET, SCENE1_STEPS, DEFAULT_MEAS_NOISE, model, opt_models, min_peds=SCENE1_MIN_PEDS
    )
    print_summary("场景1", cross)
    s1_sub = f"UCY-Zara02 真实数据 | 行人 {cross['ped_ids']} | σ={DEFAULT_MEAS_NOISE}m"
    plot_trajectory_results(
        cross["truths"], cross["kf_hist"], cross["lstm_hist"], cross["lstm_opt_hist"],
        "场景1：多人交叉", RESULTS / "scene1", subtitle=s1_sub,
    )
    plot_rmse_curve(
        {
            "卡尔曼滤波": cross["kf_curve"],
            "LSTM基线": cross["lstm_curve"],
            "LSTM+优化": cross["lstm_opt_curve"],
        },
        "场景1：多人交叉", RESULTS / "scene1" / "rmse.png",
    )

    # ---------- 场景2：真实数据 ----------
    print("\n【场景2】ETH-Hotel 复杂运动（真实数据）")
    hotel = run_tracker_on_ethucy(
        SCENE2_DATASET, SCENE2_STEPS, DEFAULT_MEAS_NOISE, model, opt_models,
        min_peds=SCENE2_MIN_PEDS, seed=SEED + 1,
    )
    m_start, m_end = estimate_maneuver_interval(hotel["truths"])
    hotel["maneuver_start"] = m_start
    hotel["maneuver_end"] = m_end
    print_summary("场景2", hotel)
    s2_sub = f"ETH-Hotel 真实数据 | 行人 {hotel['ped_ids']} | σ={DEFAULT_MEAS_NOISE}m"
    plot_trajectory_results(
        hotel["truths"], hotel["kf_hist"], hotel["lstm_hist"], hotel["lstm_opt_hist"],
        "场景2：复杂运动", RESULTS / "scene2", subtitle=s2_sub,
    )
    plot_rmse_curve(
        {
            "卡尔曼滤波": hotel["kf_curve"],
            "LSTM基线": hotel["lstm_curve"],
            "LSTM+优化": hotel["lstm_opt_curve"],
        },
        "场景2：复杂运动", RESULTS / "scene2" / "rmse.png",
    )

    # ---------- 场景3：仿真数据 ----------
    print("\n【场景3】机动目标跟踪（仿真生成）")
    sim = run_tracker_on_simulation(SIM_MEAS_NOISE, model, opt_models)
    print_summary("场景3", sim)
    s3_sub = f"仿真生成 | 3目标(1转弯+2直线) | dt={SIM_DT}s | σ={SIM_MEAS_NOISE}m"
    plot_trajectory_results(
        sim["truths"], sim["kf_hist"], sim["lstm_hist"], sim["lstm_opt_hist"],
        "场景3：机动目标", RESULTS / "scene3", subtitle=s3_sub,
    )
    plot_rmse_curve(
        {
            "卡尔曼滤波": sim["kf_curve"],
            "LSTM基线": sim["lstm_curve"],
            "LSTM+优化": sim["lstm_opt_curve"],
        },
        "场景3：机动目标", RESULTS / "scene3" / "rmse.png",
    )

    summary = {
        "scene1": {
            "name": "多人交叉跟踪（真实数据）",
            "source": cross["source"],
            "purpose": "考察多人路径交叉时的跟踪能力",
            "dataset": cross["dataset"],
            "ped_ids": cross["ped_ids"],
            "frame_start": cross["frame_start"],
            "used_steps": cross["used_steps"],
            "meas_noise": cross["meas_noise"],
            "kf_rmse": cross["kf_rmse"],
            "lstm_rmse": cross["lstm_rmse"],
            "lstm_opt_rmse": cross["lstm_opt_rmse"],
        },
        "scene2": {
            "name": "复杂运动跟踪（真实数据）",
            "source": hotel["source"],
            "purpose": "考察真实行人复杂运动时的跟踪能力",
            "dataset": hotel["dataset"],
            "ped_ids": hotel["ped_ids"],
            "frame_start": hotel["frame_start"],
            "used_steps": hotel["used_steps"],
            "meas_noise": hotel["meas_noise"],
            "kf_rmse": hotel["kf_rmse"],
            "lstm_rmse": hotel["lstm_rmse"],
            "lstm_opt_rmse": hotel["lstm_opt_rmse"],
            "maneuver_start": m_start,
            "maneuver_end": m_end,
            "kf_maneuver_rmse": rmse_in_interval(hotel["kf_curve"], m_start, m_end),
            "lstm_maneuver_rmse": rmse_in_interval(hotel["lstm_curve"], m_start, m_end),
            "lstm_opt_maneuver_rmse": rmse_in_interval(hotel["lstm_opt_curve"], m_start, m_end),
        },
        "scene3": {
            "name": "机动目标跟踪（仿真数据）",
            "source": sim["source"],
            "purpose": "考察明显转弯机动时 KF 与 LSTM 的差异",
            "dataset": "simulation",
            "ped_ids": sim["ped_ids"],
            "used_steps": sim["used_steps"],
            "dt": sim["dt"],
            "targets_desc": sim["targets_desc"],
            "meas_noise": sim["meas_noise"],
            "kf_rmse": sim["kf_rmse"],
            "lstm_rmse": sim["lstm_rmse"],
            "lstm_opt_rmse": sim["lstm_opt_rmse"],
            "maneuver_start": sim["maneuver_start"],
            "maneuver_end": sim["maneuver_end"],
            "kf_maneuver_rmse": rmse_in_interval(sim["kf_curve"], sim["maneuver_start"], sim["maneuver_end"]),
            "lstm_maneuver_rmse": rmse_in_interval(sim["lstm_curve"], sim["maneuver_start"], sim["maneuver_end"]),
            "lstm_opt_maneuver_rmse": rmse_in_interval(
                sim["lstm_opt_curve"], sim["maneuver_start"], sim["maneuver_end"]
            ),
        },
    }
    save_summary_json(RESULTS / "summary.json", summary)
    save_results_readme(RESULTS / "实验结果说明.md", summary)

    print(f"\n结果已保存到: {RESULTS}")
    print("  scene1/  — 真实数据 UCY-Zara02")
    print("  scene2/  — 真实数据 ETH-Hotel")
    print("  scene3/  — 仿真机动目标")
    print("  实验结果说明.md")


if __name__ == "__main__":
    main()
