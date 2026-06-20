"""LSTM trajectory predictor and multi-target tracker."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import List, Tuple

import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, TensorDataset

from .config import DEFAULT_MEAS_NOISE, DT, ETHUCY_DT, FUSION_ALPHA, GATE_THRESHOLD, LSTM_EPOCHS, LSTM_HIDDEN, LSTM_LAYERS, LSTM_LR, MAX_MISSED, SEQ_LEN
from .ethucy import load_training_trajectories
from .simulation import generate_training_trajectories


def get_device() -> torch.device:
    if torch.cuda.is_available():
        return torch.device("cuda")
    return torch.device("cpu")


class TrajectoryLSTM(nn.Module):
    def __init__(self, hidden: int = LSTM_HIDDEN, layers: int = LSTM_LAYERS):
        super().__init__()
        self.lstm = nn.LSTM(input_size=2, hidden_size=hidden, num_layers=layers, batch_first=True)
        self.head = nn.Linear(hidden, 2)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        out, _ = self.lstm(x)
        return self.head(out[:, -1, :])


def build_sequence_dataset(trajectories: List[np.ndarray], seq_len: int = SEQ_LEN) -> Tuple[np.ndarray, np.ndarray]:
    xs: List[np.ndarray] = []
    ys: List[np.ndarray] = []
    for traj in trajectories:
        if len(traj) <= seq_len:
            continue
        for t in range(seq_len, len(traj)):
            xs.append(traj[t - seq_len : t])
            ys.append(traj[t])
    return np.asarray(xs, dtype=np.float32), np.asarray(ys, dtype=np.float32)


def train_lstm(
    trajectories: List[np.ndarray] | None = None,
    seq_len: int = SEQ_LEN,
    epochs: int = LSTM_EPOCHS,
    seed: int = 42,
    device: torch.device | None = None,
) -> TrajectoryLSTM:
    if device is None:
        device = get_device()

    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)

    if trajectories is None:
        trajectories = load_training_trajectories()
        trajectories = trajectories + generate_training_trajectories(400, seed=seed)

    x, y = build_sequence_dataset(trajectories, seq_len=seq_len)
    loader = DataLoader(TensorDataset(torch.from_numpy(x), torch.from_numpy(y)), batch_size=256, shuffle=True)

    model = TrajectoryLSTM().to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=LSTM_LR)
    loss_fn = nn.MSELoss()

    model.train()
    for _ in range(epochs):
        for batch_x, batch_y in loader:
            batch_x = batch_x.to(device)
            batch_y = batch_y.to(device)
            optimizer.zero_grad()
            pred = model(batch_x)
            loss = loss_fn(pred, batch_y)
            loss.backward()
            optimizer.step()
    model.eval()
    return model


@dataclass
class LSTMTrack:
    track_id: int
    buffer: List[np.ndarray] = field(default_factory=list)
    position: np.ndarray = field(default_factory=lambda: np.zeros(2))
    missed: int = 0
    history: List[np.ndarray] = field(default_factory=list)


class MultiTargetLSTMTracker:
    def __init__(
        self,
        model: TrajectoryLSTM,
        alpha: float = FUSION_ALPHA,
        seq_len: int = SEQ_LEN,
        device: torch.device | None = None,
        gate_threshold: float = GATE_THRESHOLD,
    ):
        self.model = model
        self.device = device or next(model.parameters()).device
        self.alpha = alpha
        self.seq_len = seq_len
        self.gate_threshold = gate_threshold
        self.tracks: List[LSTMTrack] = []
        self.finished_tracks: List[LSTMTrack] = []
        self._next_id = 1

    def _predict(self, track: LSTMTrack) -> np.ndarray:
        if len(track.buffer) < self.seq_len:
            return track.position.copy()
        seq = np.asarray(track.buffer[-self.seq_len :], dtype=np.float32)
        with torch.no_grad():
            inp = torch.from_numpy(seq).unsqueeze(0).to(self.device)
            pred = self.model(inp).cpu().numpy()[0]
        return pred

    def _gate(self, pred_pos: np.ndarray, det: np.ndarray) -> bool:
        return float(np.linalg.norm(pred_pos - det)) <= self.gate_threshold

    def step(self, detections: np.ndarray) -> List[LSTMTrack]:
        predictions = [self._predict(track) for track in self.tracks]
        assigned_tracks = set()
        assigned_dets = set()

        if detections.size > 0 and self.tracks:
            pairs: List[Tuple[float, int, int]] = []
            for ti, pred in enumerate(predictions):
                for di, det in enumerate(detections):
                    if self._gate(pred, det):
                        pairs.append((float(np.linalg.norm(pred - det)), ti, di))
            pairs.sort(key=lambda item: item[0])

            for _, ti, di in pairs:
                if ti in assigned_tracks or di in assigned_dets:
                    continue
                track = self.tracks[ti]
                fused = self.alpha * detections[di] + (1.0 - self.alpha) * predictions[ti]
                track.position = fused
                track.buffer.append(fused.copy())
                track.history.append(fused.copy())
                track.missed = 0
                assigned_tracks.add(ti)
                assigned_dets.add(di)

        for ti, track in enumerate(self.tracks):
            if ti not in assigned_tracks:
                track.missed += 1
                track.position = predictions[ti]
                track.buffer.append(track.position.copy())
                track.history.append(track.position.copy())

        surviving: List[LSTMTrack] = []
        for track in self.tracks:
            if track.missed <= MAX_MISSED:
                surviving.append(track)
            else:
                self.finished_tracks.append(track)
        self.tracks = surviving

        for di, det in enumerate(detections):
            if di not in assigned_dets:
                track = LSTMTrack(track_id=self._next_id, position=det.copy())
                track.buffer = [det.copy() for _ in range(self.seq_len)]
                track.history.append(det.copy())
                self.tracks.append(track)
                self._next_id += 1

        return self.tracks

    def collect_histories(self) -> List[np.ndarray]:
        all_tracks = self.tracks + self.finished_tracks
        return [np.asarray(track.history, dtype=float) for track in all_tracks if track.history]
