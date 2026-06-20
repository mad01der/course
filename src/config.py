"""Global simulation and tracker parameters."""

from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
DATA_DIR = ROOT / "data" / "ethucy"

# ETH/UCY Final_data sampling: one row every 10 video frames @ 25fps -> 0.4s
ETHUCY_DT = 0.4
DT = ETHUCY_DT

SEQ_LEN = 10
GATE_THRESHOLD = 3.0
MAX_MISSED = 8
PROCESS_NOISE = 0.15
DEFAULT_MEAS_NOISE = 0.3
MATCH_DISTANCE = 5.0
LSTM_HIDDEN = 64
LSTM_LAYERS = 2
LSTM_EPOCHS = 30
LSTM_LR = 1e-3
FUSION_ALPHA = 0.65  # measurement weight in LSTM tracker update

# 场景3 仿真参数（尺度更大、采样更密）
SIM_DT = 0.1
SIM_STEPS = 120
SIM_MEAS_NOISE = 0.4
SIM_GATE_THRESHOLD = 8.0
SIM_MATCH_DISTANCE = 12.0
SIM_MANEUVER_START = 50  # cv_ct 目标开始转弯的时间步
