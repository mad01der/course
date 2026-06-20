import numpy as np
from collections import defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def analyze(name):
    p = ROOT / "data" / "ethucy" / f"Final_data_{name}.csv"
    d = np.loadtxt(p, delimiter=",")
    frames = np.sort(np.unique(d[:, 0]))
    ped_frames = defaultdict(set)
    for row in d:
        ped_frames[int(row[1])].add(float(row[0]))
    lengths = sorted([len(v) for v in ped_frames.values()], reverse=True)
    print(f"=== {name} === frames={len(frames)} peds={len(ped_frames)} max_track={lengths[0]} top5={lengths[:5]}")
    for steps in [120, 80, 60, 40]:
        best = 0
        for si in range(len(frames) - steps + 1):
            win = set(float(f) for f in frames[si : si + steps])
            cnt = sum(1 for fs in ped_frames.values() if win.issubset(fs))
            best = max(best, cnt)
        print(f"  steps={steps}: max full-coverage peds = {best}")


for n in ["zara01", "zara02", "eth_univ", "eth_hotel"]:
    analyze(n)
