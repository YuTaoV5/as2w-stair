"""Band report for a climb_200hz.csv: how many of the 12 leg joints sit inside
the factory stair p5-p95 band (official benchmark §2), plus margins/calf/root."""
import csv
import sys

import numpy as np

BANDS = {
    "hip":   {"FL": (-0.340, -0.037), "FR": (0.008, 0.355), "RL": (-0.351, -0.106), "RR": (0.115, 0.379)},
    "thigh": {"FL": (0.271, 1.139), "FR": (0.203, 1.147), "RL": (0.442, 1.299), "RR": (0.442, 1.472)},
    "calf":  {"FL": (-2.033, -1.143), "FR": (-2.080, -1.156), "RL": (-1.892, -1.149), "RR": (-1.897, -1.171)},
}
LEGS = ["FL", "FR", "RL", "RR"]
TH = 0.212
WR = 0.086


def main(path):
    rows = list(csv.DictReader(open(path, newline="", encoding="utf-8")))
    if not rows:
        print("BAND: empty csv")
        return
    col = lambda n: np.array([float(r[n]) for r in rows])
    x = col("base_x")
    m = (x >= 0.6) & (x <= 3.4)
    if m.sum() < 20:
        print("BAND: n/a (climb window empty)")
        return
    inb = 0
    margins = {}
    for leg in LEGS:
        for part in ("hip", "thigh", "calf"):
            q = col(f"q_{leg}_{part}")[m].mean()
            lo, hi = BANDS[part][leg]
            inb += int(lo <= q <= hi)
            margins[f"{leg}_{part}"] = (q, lo, hi)
    ext = []
    for leg in LEGS:
        th = col(f"q_{leg}_thigh")[m]
        ca = col(f"q_{leg}_calf")[m]
        ext.append(-(TH * np.cos(th) + TH * np.cos(th + ca)))
    ext = np.stack(ext, axis=1)
    root_h = float(abs(ext.mean()) + WR)
    calf = [margins[f"{leg}_calf"][0] for leg in LEGS]
    hip = [margins[f"{leg}_hip"][0] for leg in LEGS]
    print(f"BAND {inb}/12 | root_h {root_h:.3f} | calf " + "/".join(f"{v:.2f}" for v in calf)
          + " | hip " + "/".join(f"{v:+.2f}" for v in hip))
    ms = []
    for leg in LEGS:
        q, lo, hi = margins[f"{leg}_calf"]
        ms.append(q - hi if q > hi else (q - lo if q < lo else 0.0))
    print("     calf margin FL/FR/RL/RR " + "/".join(f"{v:+.2f}" for v in ms))


if __name__ == "__main__":
    main(sys.argv[1])

