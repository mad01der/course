"""Save experiment reports and summaries."""

from __future__ import annotations

import json
import math
from pathlib import Path
from typing import Any, Dict


def _sanitize_json(obj: Any) -> Any:
    if isinstance(obj, float):
        if math.isnan(obj) or math.isinf(obj):
            return None
        return obj
    if isinstance(obj, dict):
        return {k: _sanitize_json(v) for k, v in obj.items()}
    if isinstance(obj, list):
        return [_sanitize_json(v) for v in obj]
    return obj


def save_summary_json(path: Path, data: Dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(_sanitize_json(data), ensure_ascii=False, indent=2), encoding="utf-8")


def _scene_tracking_block(scene: Dict[str, Any], scene_num: int, title: str) -> list[str]:
    lines = [
        f"### 场景{scene_num}：{title}",
        "",
        f"- **数据来源**：{scene['source']}",
        f"- **目的**：{scene['purpose']}",
    ]
    if scene.get("ped_ids") is not None:
        lines.append(f"- **目标/行人 ID**：{scene['ped_ids']}")
    if scene.get("frame_start") is not None:
        lines.append(f"- **时间窗口**：起点帧索引 {scene['frame_start']}，共 {scene['used_steps']} 步")
    else:
        lines.append(f"- **仿真步数**：{scene['used_steps']} 步（dt = {scene.get('dt', '?')} s）")
    if scene.get("targets_desc"):
        lines.append(f"- **目标设置**：{scene['targets_desc']}")
    lines.extend(
        [
            f"- **观测噪声 σ**：{scene['meas_noise']} m",
            f"- **KF RMSE**：{scene['kf_rmse']:.3f} m",
            f"- **LSTM 基线 RMSE**：{scene['lstm_rmse']:.3f} m",
            f"- **LSTM+ 优化 RMSE**：{scene['lstm_opt_rmse']:.3f} m",
        ]
    )
    if "maneuver_start" in scene:
        opt_maneuver = scene.get("lstm_opt_maneuver_rmse")
        opt_line = (
            f"- **机动段 LSTM+ RMSE**：{opt_maneuver:.3f} m"
            if opt_maneuver is not None
            else "- **机动段 LSTM+ RMSE**：—"
        )
        lines.extend(
            [
                f"- **机动段子区间**：第 {scene['maneuver_start']}~{scene['maneuver_end']} 步",
                f"- **机动段 KF RMSE**：{scene['kf_maneuver_rmse']:.3f} m",
                f"- **机动段 LSTM 基线 RMSE**：{scene['lstm_maneuver_rmse']:.3f} m",
                opt_line,
            ]
        )
    lines.extend(
        [
            "",
            "| 文件 | 含义 |",
            "|------|------|",
            f"| `scene{scene_num}/trajectories_kf.png` | 真值 + 卡尔曼滤波估计轨迹 |",
            f"| `scene{scene_num}/trajectories_lstm.png` | 真值 + LSTM 基线估计轨迹 |",
            f"| `scene{scene_num}/trajectories_lstm_opt.png` | 真值 + LSTM+ 优化估计轨迹 |",
            f"| `scene{scene_num}/rmse.png` | KF / LSTM / LSTM+ 逐步 RMSE 曲线 |",
            "",
        ]
    )
    return lines


def save_results_readme(path: Path, summary: Dict[str, Any]) -> None:
    s1, s2, s3 = summary["scene1"], summary["scene2"], summary["scene3"]

    lines = [
        "# 实验结果说明",
        "",
        "本目录由 `python main.py` 自动生成。",
        "",
        "---",
        "",
        "## 实验在做什么？",
        "",
        "1. **场景1、2**：使用 ETH/UCY **真实行人轨迹**作为真值",
        "2. **场景3**：使用 **仿真生成** 的机动目标轨迹（直线 + 协调转弯）",
        "3. 在真值/仿真轨迹上叠加高斯噪声，得到传感器观测",
        "4. 分别用 **卡尔曼滤波 (KF)**、**LSTM 基线** 和 **LSTM+ 优化** 做多目标跟踪，比较 RMSE",
        "",
        "---",
        "",
        "## 三个场景",
        "",
    ]
    lines.extend(_scene_tracking_block(s1, 1, s1["name"]))
    lines.extend(_scene_tracking_block(s2, 2, s2["name"]))
    lines.extend(_scene_tracking_block(s3, 3, s3["name"]))

    lines.extend(
        [
            "---",
            "",
            "## 如何读图？",
            "",
            "- **粗彩色实线**：真值轨迹",
            "- **细灰/紫/粉色线**：卡尔曼滤波、LSTM 基线或 LSTM+ 估计（各在独立图中）",
            "- **RMSE 曲线**：纵轴越低越好",
            "",
            "## 目录结构",
            "",
            "```",
            "results/",
            "├── 实验结果说明.md",
            "├── summary.json",
            "├── scene1/   ← 真实数据：UCY-Zara02",
            "├── scene2/   ← 真实数据：ETH-Hotel",
            "└── scene3/   ← 仿真数据：机动目标",
            "```",
        ]
    )

    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("\n".join(lines), encoding="utf-8")
