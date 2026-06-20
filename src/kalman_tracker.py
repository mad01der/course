"""Constant-velocity Kalman filter and multi-target tracker."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import List, Optional, Tuple

import numpy as np

from .config import DT, GATE_THRESHOLD, MAX_MISSED, PROCESS_NOISE


def cv_matrices(dt: float, q: float, r: float) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    f = np.array(
        [
            [1.0, dt, 0.0, 0.0],
            [0.0, 1.0, 0.0, 0.0],
            [0.0, 0.0, 1.0, dt],
            [0.0, 0.0, 0.0, 1.0],
        ],
        dtype=float,
    )
    g = np.array([[0.5 * dt * dt], [dt], [0.5 * dt * dt], [dt]], dtype=float)
    q_mat = q * (g @ g.T)
    h = np.array([[1.0, 0.0, 0.0, 0.0], [0.0, 0.0, 1.0, 0.0]], dtype=float)
    r_mat = (r**2) * np.eye(2, dtype=float)
    return f, h, q_mat, r_mat


@dataclass
class KalmanTrack:
    track_id: int
    state: np.ndarray
    covariance: np.ndarray
    missed: int = 0
    history: List[np.ndarray] = field(default_factory=list)

    @property
    def position(self) -> np.ndarray:
        return np.array([self.state[0], self.state[2]], dtype=float)


class KalmanFilter:
    def __init__(self, dt: float = DT, q: float = PROCESS_NOISE, r: float = 2.0):
        self.f, self.h, self.q, self.r = cv_matrices(dt, q, r)
        self.i4 = np.eye(4)

    def predict(self, x: np.ndarray, p: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
        x_pred = self.f @ x
        p_pred = self.f @ p @ self.f.T + self.q
        return x_pred, p_pred

    def update(self, x_pred: np.ndarray, p_pred: np.ndarray, z: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
        innovation = z - self.h @ x_pred
        s = self.h @ p_pred @ self.h.T + self.r
        k = p_pred @ self.h.T @ np.linalg.inv(s)
        x_upd = x_pred + k @ innovation
        p_upd = (self.i4 - k @ self.h) @ p_pred
        return x_upd, p_upd


class MultiTargetKalmanTracker:
    def __init__(self, meas_noise: float, dt: float = DT, gate_threshold: float = GATE_THRESHOLD):
        self.kf = KalmanFilter(dt=dt, r=meas_noise)
        self.gate_threshold = gate_threshold
        self.tracks: List[KalmanTrack] = []
        self.finished_tracks: List[KalmanTrack] = []
        self._next_id = 1
        self.meas_noise = meas_noise

    def _init_cov(self) -> np.ndarray:
        p = np.eye(4) * 10.0
        p[1, 1] = p[3, 3] = 25.0
        return p

    def _init_state(self, z: np.ndarray) -> np.ndarray:
        return np.array([z[0], 0.0, z[1], 0.0], dtype=float)

    def _gate(self, track: KalmanTrack, z: np.ndarray) -> bool:
        x_pred, _ = self.kf.predict(track.state, track.covariance)
        pos_pred = np.array([x_pred[0], x_pred[2]])
        return float(np.linalg.norm(pos_pred - z)) <= self.gate_threshold

    def step(self, detections: np.ndarray) -> List[KalmanTrack]:
        for track in self.tracks:
            track.state, track.covariance = self.kf.predict(track.state, track.covariance)

        assigned_tracks = set()
        assigned_dets = set()

        if detections.size > 0 and self.tracks:
            pairs: List[Tuple[float, int, int]] = []
            for ti, track in enumerate(self.tracks):
                for di, det in enumerate(detections):
                    if self._gate(track, det):
                        pred_pos = np.array([track.state[0], track.state[2]])
                        dist = float(np.linalg.norm(pred_pos - det))
                        pairs.append((dist, ti, di))
            pairs.sort(key=lambda item: item[0])

            for _, ti, di in pairs:
                if ti in assigned_tracks or di in assigned_dets:
                    continue
                track = self.tracks[ti]
                track.state, track.covariance = self.kf.update(track.state, track.covariance, detections[di])
                track.missed = 0
                track.history.append(track.position.copy())
                assigned_tracks.add(ti)
                assigned_dets.add(di)

        for ti, track in enumerate(self.tracks):
            if ti not in assigned_tracks:
                track.missed += 1
                track.history.append(track.position.copy())

        surviving: List[KalmanTrack] = []
        for track in self.tracks:
            if track.missed <= MAX_MISSED:
                surviving.append(track)
            else:
                self.finished_tracks.append(track)
        self.tracks = surviving

        for di, det in enumerate(detections):
            if di not in assigned_dets:
                new_track = KalmanTrack(
                    track_id=self._next_id,
                    state=self._init_state(det),
                    covariance=self._init_cov(),
                )
                new_track.history.append(new_track.position.copy())
                self.tracks.append(new_track)
                self._next_id += 1

        return self.tracks

    def collect_histories(self) -> List[np.ndarray]:
        all_tracks = self.tracks + self.finished_tracks
        return [np.asarray(track.history, dtype=float) for track in all_tracks if track.history]
