# -*- coding: utf-8 -*-
"""Rank existing climb recordings by how close their leg posture is to the
factory stair band (官方楼梯步态基准 §2)."""
import csv
import glob
import json
import os

import numpy as np

ROOT = r"X:\Items\as2w-ultra\_workbench-临时\v51v52_mon"
BANDS = {
    "hip":   {"FL": (-0.340, -0.037), "FR": (0.008, 0.355), "RL": (-0.351, -0.106), "RR": (0.115, 0.379)},
    "thigh": {"FL": (0.271, 1.139), "FR": (0.203, 1.147), "RL": (0.442, 1.299), "RR": (0.442, 1.472)},
    "calf":  {"FL": (-2.033, -1.143), "FR": (-2.080, -1.156), "RL": (-1.892, -1.149), "RR": (-1.897, -1.171)},
}
LEGS = ["FL", "FR", "RL", "RR"]
TH = 0.212
WR = 0.086

# slow-acceptance pass counts measured earlier (fast/slow where known)
SLOW = {
    "merge-v52b/0-25": (4, 7), "merge-v52b/25-50": (4, 7), "merge-v52b/75-100": (4, 8),
    "merge-v53/0-25": (4, 7), "merge-v51b/0-25": (4, 7), "merge-v51b/25-50": (4, 7),
    "merge-v55/0-25": (0, 0), "merge-v54/0-25": (4, 7),
}


def analyse(path):
    rows = []
    with open(path, newline="", encoding="utf-8") as f:
        for r in csv.DictReader(f):
            rows.append(r)
    def col(name):
        return np.array([float(r[name]) for r in rows])
    x = col("base_x")
    m = (x >= 0.6) & (x <= 3.4)
    if m.sum() < 50:
        return None
    out = {"n": int(m.sum())}
    in_band = 0
    details = {}
    for leg in LEGS:
        for part in ("hip", "thigh", "calf"):
            q = col(f"q_{leg}_{part}")[m]
            lo, hi = BANDS[part][leg]
            mean = float(q.mean())
            inside = lo <= mean <= hi
            in_band += int(inside)
            details[f"{leg}_{part}"] = (mean, lo, hi, inside)
    ext = []
    for leg in LEGS:
        th = col(f"q_{leg}_thigh")[m]
        ca = col(f"q_{leg}_calf")[m]
        ext.append(-(TH * np.cos(th) + TH * np.cos(th + ca)))
    ext = np.stack(ext, axis=1)
    out["band"] = in_band
    out["root_above_contact"] = float(ext.mean() + WR)
    out["calf_means"] = [details[f"{leg}_calf"][0] for leg in LEGS]
    out["hip_means"] = [details[f"{leg}_hip"][0] for leg in LEGS]
    out["thigh_means"] = [details[f"{leg}_thigh"][0] for leg in LEGS]
    out["pitch_mean"] = float(col("pitch_deg")[m].mean())
    out["details"] = details
    return out


def main():
    res = []
    for p in glob.glob(os.path.join(ROOT, "**", "climb_200hz.csv"), recursive=True):
        key = os.path.relpath(os.path.dirname(p), ROOT).replace("\\", "/")
        try:
            a = analyse(p)
        except Exception as e:  # noqa: BLE001
            print("ERR", key, e)
            continue
        if not a:
            continue
        slow = SLOW.get(key)
        a["key"] = key
        a["slow"] = slow
        res.append(a)
    res.sort(key=lambda r: (-r["band"], -(r["slow"][1] if r["slow"] else -1)))
    print("key | band/12 | slow core/8 | root↑contact | calf FL/FR/RL/RR | hip FL/FR/RL/RR")
    for r in res:
        print(f"{r['key']:24s} | {r['band']:2d}/12 | {str(r['slow']):10s} | "
              f"{r['root_above_contact']:.3f} | " + "/".join(f"{v:.2f}" for v in r["calf_means"])
              + " | " + "/".join(f"{v:+.2f}" for v in r["hip_means"]))
    with open(os.path.join(ROOT, "posture_band_ranking.json"), "w", encoding="utf-8") as f:
        json.dump(res, f, indent=1)


if __name__ == "__main__":
    main()
