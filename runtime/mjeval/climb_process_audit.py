"""Climb PROCESS audit for the real measured staircase (corridor scene).

The old rc_min acceptance only checks the END STATE (root z > 0.72 for >= 0.5 s
and x > 1.9 = "reached the platform"). It does NOT check HOW the robot got up.
This audit measures the PROCESS during the climb window:

  - support_ge3 fraction   (>= 3 wheels loaded; requirement: >= 0.90)
  - longest consecutive <3 support  (requirement: <= 0.15 s)
  - 4-wheel airborne fraction (requirement: 0.0)
  - tilt max (requirement: <= 30 deg)
  - fell (tilt > 60 deg sustained)
  - reached platform, time to platform

Scene: mjeval/rc_min_accept.corridor_scene (the real measured staircase with the
1.2 m acceptance corridor walls). Command: forward 0.4 m/s with heading hold.
"""
import json
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import mujoco as mj
import numpy as np

import multicap_eval_mj as M
# d17p: private scene dir (parallel evals share /tmp/multicap otherwise)
M.OUTDIR = os.path.join('/tmp', f'multicap_eval_{os.getpid()}')
os.makedirs(M.OUTDIR, exist_ok=True)
import rc_min_accept as RC

WHEELS = list(M.WHEELS)
LOAD_TH = 1.0  # N


def _wheel_geoms(sim):
    """geom ids per wheel, same detection as gait_support_analysis.py"""
    gids = {}
    for i in range(sim.model.ngeom):
        nm = mj.mj_id2name(sim.model, mj.mjtObj.mjOBJ_GEOM, i) or ""
        for w in WHEELS:
            base = w if w.endswith("_foot") else f"{w}_foot"
            if nm in (f"{base}_wheel_cyl", f"{base}_mesh_col"):
                gids.setdefault(w, set()).add(i)
    return [gids.get(w, set()) for w in WHEELS]


def _loads(sim, wheel_geoms):
    loads = [0.0, 0.0, 0.0, 0.0]
    fc = np.zeros(6)
    for ci in range(sim.data.ncon):
        con = sim.data.contact[ci]
        g1, g2 = int(con.geom1), int(con.geom2)
        for j, gs in enumerate(wheel_geoms):
            if g1 in gs or g2 in gs:
                mj.mj_contactForce(sim.model, sim.data, ci, fc)
                frame = np.asarray(con.frame, dtype=np.float64).reshape(3, 3)
                loads[j] += abs(float((frame.T @ fc[:3])[2]))
    return loads


def audit(onnx, duration=35.0):
    scene = RC.corridor_scene()
    sim = M.StrictMujoco(scene, onnx, order=M.ACTION_ORDER, servo=True)
    sim._place_default()
    sim.data.qvel[:] = 0.0
    mj.mj_forward(sim.model, sim.data)
    sim.reset_history()
    sim.last_action[:] = 0.0
    foot_geoms = _wheel_geoms(sim)
    wheel_ids = [mj.mj_name2id(sim.model, mj.mjtObj.mjOBJ_BODY, w) for w in WHEELS]
    n = int(round(duration / 0.02))
    rows = []
    fall_run = 0
    fell = False
    for k in range(n):
        yaw = M.yaw_of(sim.data.qpos)
        cmd = (0.4, 0.0, float(np.clip(-1.0 * yaw, -0.6, 0.6)))
        obs = sim.build_obs(cmd)
        a, _, _ = sim.act(obs, cmd)
        sim.apply(a)
        sim.step(4)
        loads = _loads(sim, foot_geoms)
        support = sum(1 for v in loads if v > 2.0)
        pat = frozenset(WHEELS[j] for j, v in enumerate(loads) if v > 2.0)
        tilt = sim.tilt_deg()
        # posture: root height above the surface under the loaded wheels
        loaded = [j for j, v in enumerate(loads) if v > 2.0]
        h_rel = None
        if loaded:
            surface = float(np.mean([sim.data.xpos[wheel_ids[j]][2] for j in loaded])) - 0.086
            h_rel = float(sim.data.qpos[2]) - surface
        rows.append({
            "t": k * 0.02,
            "x": float(sim.data.qpos[0]),
            "z": float(sim.data.qpos[2]),
            "support": support,
            "pat": pat,
            "tilt": tilt,
            "h_rel": h_rel,
        })
        if tilt > 60:
            fall_run += 1
            if fall_run >= 5:
                fell = True
                break
        else:
            fall_run = 0

    # climb window: from x > 0.55 until the first platform reach (z>0.72 & x>1.9)
    start = next((r["t"] for r in rows if r["x"] > 0.55), None)
    plat = next((r["t"] for r in rows if r["z"] > 0.72 and r["x"] > 1.9), None)
    win_end = plat if plat is not None else rows[-1]["t"]
    win = [r for r in rows if start is not None and start <= r["t"] <= win_end]
    if not win:
        return {"onnx": onnx, "error": "no climb window", "fell": fell}

    ge3 = [1 if r["support"] >= 3 else 0 for r in win]
    lt3 = [1 - g for g in ge3]
    air = [1 if r["support"] == 0 else 0 for r in win]
    # gait rule: >=3 wheels loaded, OR exactly 2 loaded that are a diagonal pair
    # ("时刻3点着地，或者对边脚移动")
    F = set(WHEELS)
    DIAG = [frozenset({"FL_foot", "RR_foot"}), frozenset({"FR_foot", "RL_foot"})]
    # WHEELS entries are body names (e.g. FL_foot); patterns come from the same set
    DIAG = [frozenset({f, r}) for f, r in [("FL_foot", "RR_foot"), ("FR_foot", "RL_foot")]]
    diag2 = [1 if (r["support"] == 2 and r["pat"] in DIAG) else 0 for r in win]
    same2 = [1 if (r["support"] == 2 and r["pat"] not in DIAG) else 0 for r in win]
    lt1 = [1 if r["support"] <= 1 else 0 for r in win]
    compliant = [1 if (g or d) else 0 for g, d in zip(ge3, diag2)]
    noncomp = [1 - c for c in compliant]

    def longest(flags):
        best = cur = 0
        for v in flags:
            cur = cur + 1 if v else 0
            best = max(best, cur)
        return best * 0.02

    tilt_max = max(r["tilt"] for r in win)
    hs = [r["h_rel"] for r in win if r["h_rel"] is not None]
    h_mean = round(float(np.mean(hs)), 3) if hs else None
    h_min = round(float(np.min(hs)), 3) if hs else None
    res = {
        "onnx": onnx,
        "reached_platform": plat is not None,
        "t_platform": round(plat, 2) if plat is not None else None,
        "climb_win_s": round(len(win) * 0.02, 2),
        "support_ge3_frac": round(sum(ge3) / len(ge3), 3),
        "support2_diag_frac": round(sum(diag2) / len(diag2), 3),
        "support2_same_axle_frac": round(sum(same2) / len(same2), 3),
        "support_le1_frac": round(sum(lt1) / len(lt1), 3),
        "compliant_frac": round(sum(compliant) / len(compliant), 3),
        "longest_noncompliant_s": round(longest(noncomp), 2),
        "longest_lt3_s": round(longest(lt3), 2),
        "airborne4_frac": round(sum(air) / len(air), 3),
        "longest_airborne_s": round(longest(air), 2),
        "tilt_max_deg": round(tilt_max, 1),
        # d17j posture: official stair gait is a HIGH posture (factory stand ~0.456 m)
        "posture_h_mean": h_mean,
        "posture_h_min": h_min,
        "posture_target": 0.42,
        "posture_pass": bool(h_mean is not None and h_mean >= 0.39 and h_min >= 0.32),
        "x_end": round(rows[-1]["x"], 2),
        "z_end": round(rows[-1]["z"], 3),
        "fell": bool(fell),
    }
    res["process_pass"] = bool(
        res["reached_platform"]
        and res["compliant_frac"] >= 0.95
        and res["longest_noncompliant_s"] <= 0.10
        and res["support_le1_frac"] <= 0.0
        and res["airborne4_frac"] == 0.0
        and res["tilt_max_deg"] <= 25.0
        and res.get("posture_pass", False)
        and not res["fell"]
    )
    return res


def main():
    out = []
    for onnx in sys.argv[1:]:
        r = audit(onnx)
        out.append(r)
        print(json.dumps(r, ensure_ascii=False), flush=True)
    with open("/tmp/climb_process_audit.json", "w") as fh:
        json.dump(out, fh, indent=2)
    print("WROTE /tmp/climb_process_audit.json")


if __name__ == "__main__":
    main()
