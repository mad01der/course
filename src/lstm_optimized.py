"""Optimized LSTM tracker: displacement LSTM + association MLP + KF fusion."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import List, Tuple

import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, TensorDataset

from .config import (
    FUSION_ALPHA,
    GATE_THRESHOLD,
    LSTM_EPOCHS,
    LSTM_HIDDEN,
    LSTM_LAYERS,
    LSTM_LR,
    MAX_MISSED,
    PROCESS_NOISE,
    SEQ_LEN,
)
from .coord_norm import (
    denormalize_displacements,
    heading_change_rate,
    normalize_displacements,
    trajectory_displacements,
)
from .ethucy import load_training_trajectories
from .kalman_tracker import KalmanFilter
from .lstm_tracker import get_device
from .simulation import generate_training_trajectories, simulate_scene, scene3_target_specs


DISP_SCALE = 0.5  # meters, displacement normalization scale


class DisplacementLSTM(nn.Module):
    """Predict next displacement from recent displacement sequence."""

    def __init__(self, hidden: int = LSTM_HIDDEN, layers: int = LSTM_LAYERS):
        super().__init__()
        self.lstm = nn.LSTM(input_size=2, hidden_size=hidden, num_layers=layers, batch_first=True)
        self.head = nn.Linear(hidden, 2)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        out, _ = self.lstm(x)
        return self.head(out[:, -1, :])


class AssociationMLP(nn.Module):
    """Score whether a detection belongs to a track."""

    def __init__(self, in_dim: int = 6, hidden: int = 32):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(in_dim, hidden),
            nn.ReLU(),
            nn.Linear(hidden, hidden),
            nn.ReLU(),
            nn.Linear(hidden, 1),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x).squeeze(-1)


@dataclass
class OptimizedModels:
    disp_lstm: DisplacementLSTM
    assoc_mlp: AssociationMLP
    device: torch.device


def _build_disp_dataset(trajectories: List[np.ndarray], seq_len: int = SEQ_LEN) -> Tuple[np.ndarray, np.ndarray]:
    xs, ys = [], []
    for traj in trajectories:
        disp = trajectory_displacements(traj)
        if len(disp) <= seq_len:
            continue
        nd = normalize_displacements(disp, DISP_SCALE)
        for t in range(seq_len, len(nd)):
            xs.append(nd[t - seq_len : t])
            ys.append(nd[t])
    return np.asarray(xs, dtype=np.float32), np.asarray(ys, dtype=np.float32)


def _association_features(pred: np.ndarray, det: np.ndarray, velocity: np.ndarray) -> np.ndarray:
    delta = det - pred
    dist = float(np.linalg.norm(delta))
    angle = float(np.arctan2(delta[1], delta[0])) if dist > 1e-6 else 0.0
    speed = float(np.linalg.norm(velocity))
    return np.array([delta[0], delta[1], dist, np.cos(angle), np.sin(angle), speed], dtype=np.float32)


def _generate_association_samples(seed: int = 42, scenes: int = 120) -> Tuple[np.ndarray, np.ndarray]:
    rng = np.random.default_rng(seed)
    feats: List[np.ndarray] = []
    labels: List[float] = []

    specs = scene3_target_specs()
    for i in range(scenes):
        truths, _, _ = simulate_scene(specs, 80, 0.3, dt=0.1, seed=seed + i)
        for t in range(2, truths.shape[1]):
            for ti in range(truths.shape[0]):
                pred = truths[ti, t - 1]
                vel = truths[ti, t - 1] - truths[ti, t - 2]
                true_det = truths[ti, t] + rng.normal(0, 0.2, size=2)
                feats.append(_association_features(pred, true_det, vel))
                labels.append(1.0)
                others = [tj for tj in range(truths.shape[0]) if tj != ti]
                for tj in rng.choice(others, size=min(2, len(others)), replace=False):
                    wrong = truths[tj, t] + rng.normal(0, 0.2, size=2)
                    feats.append(_association_features(pred, wrong, vel))
                    labels.append(0.0)

    eth_trajs = load_training_trajectories()
    if eth_trajs:
        pick_n = min(40, len(eth_trajs))
        pick_idx = rng.choice(len(eth_trajs), size=pick_n, replace=False)
        for idx in pick_idx:
            traj = eth_trajs[int(idx)]
            if len(traj) < 10:
                continue
            for t in range(2, min(len(traj), 40)):
                pred = traj[t - 1]
                vel = traj[t - 1] - traj[t - 2]
                true_det = traj[t] + rng.normal(0, 0.15, size=2)
                feats.append(_association_features(pred, true_det, vel))
                labels.append(1.0)
                wrong = traj[rng.integers(0, len(traj))] + rng.normal(0, 0.15, size=2)
                feats.append(_association_features(pred, wrong, vel))
                labels.append(0.0)

    return np.asarray(feats, dtype=np.float32), np.asarray(labels, dtype=np.float32)


def train_optimized_models(
    seed: int = 42,
    epochs: int = LSTM_EPOCHS,
    device: torch.device | None = None,
) -> OptimizedModels:
    if device is None:
        device = get_device()
    torch.manual_seed(seed)

    trajectories = load_training_trajectories() + generate_training_trajectories(500, seed=seed)
    x, y = _build_disp_dataset(trajectories)
    disp_lstm = DisplacementLSTM().to(device)
    opt1 = torch.optim.Adam(disp_lstm.parameters(), lr=LSTM_LR)
    loader1 = DataLoader(TensorDataset(torch.from_numpy(x), torch.from_numpy(y)), batch_size=256, shuffle=True)
    disp_lstm.train()
    for _ in range(epochs):
        for bx, by in loader1:
            bx, by = bx.to(device), by.to(device)
            opt1.zero_grad()
            nn.MSELoss()(disp_lstm(bx), by).backward()
            opt1.step()
    disp_lstm.eval()

    fx, fy = _generate_association_samples(seed=seed)
    assoc_mlp = AssociationMLP().to(device)
    opt2 = torch.optim.Adam(assoc_mlp.parameters(), lr=LSTM_LR)
    loader2 = DataLoader(TensorDataset(torch.from_numpy(fx), torch.from_numpy(fy)), batch_size=256, shuffle=True)
    assoc_mlp.train()
    for _ in range(epochs):
        for bx, by in loader2:
            bx, by = bx.to(device), by.to(device)
            opt2.zero_grad()
            nn.BCEWithLogitsLoss()(assoc_mlp(bx), by).backward()
            opt2.step()
    assoc_mlp.eval()

    return OptimizedModels(disp_lstm=disp_lstm, assoc_mlp=assoc_mlp, device=device)


@dataclass
class OptTrack:
    track_id: int
    buffer: List[np.ndarray] = field(default_factory=list)
    disp_buffer: List[np.ndarray] = field(default_factory=list)
    position: np.ndarray = field(default_factory=lambda: np.zeros(2))
    velocity: np.ndarray = field(default_factory=lambda: np.zeros(2))
    kf_state: np.ndarray = field(default_factory=lambda: np.zeros(4))
    kf_cov: np.ndarray = field(default_factory=lambda: np.eye(4) * 10.0)
    missed: int = 0
    history: List[np.ndarray] = field(default_factory=list)


class MultiTargetOptimizedLSTMTracker:
    """
    LSTM+ tracker with:
    1) displacement LSTM + local coordinate normalization
    2) learned association MLP
    3) adaptive KF-LSTM fusion during update
    """

    def __init__(
        self,
        models: OptimizedModels,
        dt: float = 0.4,
        meas_noise: float = 0.3,
        gate_threshold: float = GATE_THRESHOLD,
        seq_len: int = SEQ_LEN,
    ):
        self.models = models
        self.device = models.device
        self.dt = dt
        self.meas_noise = meas_noise
        self.gate_threshold = gate_threshold
        self.seq_len = seq_len
        self.kf = KalmanFilter(dt=dt, q=PROCESS_NOISE, r=meas_noise)
        self.tracks: List[OptTrack] = []
        self.finished_tracks: List[OptTrack] = []
        self._next_id = 1

    def _predict_lstm(self, track: OptTrack) -> np.ndarray:
        if len(track.disp_buffer) < self.seq_len:
            return track.position + track.velocity * self.dt
        nd = normalize_displacements(np.asarray(track.disp_buffer[-self.seq_len :]), DISP_SCALE)
        with torch.no_grad():
            inp = torch.from_numpy(nd.astype(np.float32)).unsqueeze(0).to(self.device)
            pred_nd = self.models.disp_lstm(inp).cpu().numpy()[0]
        pred_d = denormalize_displacements(pred_nd, DISP_SCALE)
        return track.position + pred_d

    def _predict_kf(self, track: OptTrack) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
        x_pred, p_pred = self.kf.predict(track.kf_state, track.kf_cov)
        pos = np.array([x_pred[0], x_pred[2]], dtype=float)
        return pos, x_pred, p_pred

    def _fuse_predictions(self, track: OptTrack, kf_pos: np.ndarray, lstm_pos: np.ndarray) -> np.ndarray:
        maneuver = heading_change_rate(np.asarray(track.buffer[-8:])) if len(track.buffer) >= 3 else 0.0
        lstm_weight = float(np.clip(0.15 + 0.65 * maneuver, 0.15, 0.8))
        return (1.0 - lstm_weight) * kf_pos + lstm_weight * lstm_pos

    def _assoc_score(self, pred: np.ndarray, det: np.ndarray, velocity: np.ndarray) -> float:
        dist = float(np.linalg.norm(pred - det))
        dist_score = max(0.0, 1.0 - dist / max(self.gate_threshold, 1e-6))
        feat = torch.from_numpy(_association_features(pred, det, velocity).astype(np.float32)).unsqueeze(0).to(self.device)
        with torch.no_grad():
            logit = self.models.assoc_mlp(feat).item()
        mlp_score = float(torch.sigmoid(torch.tensor(logit)).item())
        return 0.5 * mlp_score + 0.5 * dist_score

    def step(self, detections: np.ndarray) -> List[OptTrack]:
        preds: List[np.ndarray] = []
        kf_cache: List[Tuple[np.ndarray, np.ndarray]] = []
        for track in self.tracks:
            kf_pos, x_pred, p_pred = self._predict_kf(track)
            lstm_pos = self._predict_lstm(track)
            fused = self._fuse_predictions(track, kf_pos, lstm_pos)
            preds.append(fused)
            kf_cache.append((x_pred, p_pred))

        assigned_tracks, assigned_dets = set(), set()
        if detections.size > 0 and self.tracks:
            pairs: List[Tuple[float, float, int, int]] = []
            for ti, track in enumerate(self.tracks):
                for di, det in enumerate(detections):
                    dist = float(np.linalg.norm(preds[ti] - det))
                    if dist > self.gate_threshold:
                        continue
                    score = self._assoc_score(preds[ti], det, track.velocity)
                    pairs.append((dist, score, ti, di))
            pairs.sort(key=lambda x: (x[0], -x[1]))

            for dist, score, ti, di in pairs:
                if score < 0.30 or ti in assigned_tracks or di in assigned_dets:
                    continue
                track = self.tracks[ti]
                z = detections[di]
                x_pred, p_pred = kf_cache[ti]
                x_upd, p_upd = self.kf.update(x_pred, p_pred, z)
                track.kf_state, track.kf_cov = x_upd, p_upd
                kf_pos = np.array([x_upd[0], x_upd[2]])
                lstm_pos = self._predict_lstm(track)
                fused = self._fuse_predictions(track, kf_pos, lstm_pos)
                alpha = FUSION_ALPHA
                out = alpha * z + (1.0 - alpha) * fused
                track.position = out
                if len(track.buffer) >= 1:
                    track.velocity = out - track.buffer[-1]
                track.buffer.append(out.copy())
                if len(track.buffer) >= 2:
                    track.disp_buffer.append(track.buffer[-1] - track.buffer[-2])
                track.history.append(out.copy())
                track.missed = 0
                assigned_tracks.add(ti)
                assigned_dets.add(di)

        for ti, track in enumerate(self.tracks):
            if ti in assigned_tracks:
                continue
            track.missed += 1
            track.position = preds[ti]
            x_pred, _ = kf_cache[ti]
            track.kf_state, track.kf_cov = x_pred, track.kf_cov
            track.buffer.append(track.position.copy())
            if len(track.buffer) >= 2:
                track.disp_buffer.append(track.buffer[-1] - track.buffer[-2])
            track.history.append(track.position.copy())

        surviving: List[OptTrack] = []
        for track in self.tracks:
            if track.missed <= MAX_MISSED:
                surviving.append(track)
            else:
                self.finished_tracks.append(track)
        self.tracks = surviving

        for di, det in enumerate(detections):
            if di in assigned_dets:
                continue
            st = np.array([det[0], 0.0, det[1], 0.0], dtype=float)
            tr = OptTrack(
                track_id=self._next_id,
                position=det.copy(),
                velocity=np.zeros(2),
                kf_state=st,
                kf_cov=np.eye(4) * 10.0,
            )
            tr.buffer = [det.copy() for _ in range(max(2, self.seq_len))]
            tr.disp_buffer = [np.zeros(2) for _ in range(max(1, self.seq_len - 1))]
            tr.history.append(det.copy())
            self.tracks.append(tr)
            self._next_id += 1

        return self.tracks

    def collect_histories(self) -> List[np.ndarray]:
        all_tracks = self.tracks + self.finished_tracks
        return [np.asarray(t.history, dtype=float) for t in all_tracks if t.history]
