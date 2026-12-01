"""Minimum acceptance on the REAL measured staircase (real_course_stairs_mujoco).

Acceptance (user requirement, 2026-12-01):
  1) climb the real staircase up to the 0.60 m platform without falling
  2) while on the staircase/platform, move forward / backward / sideways / turn
     (heading-hold or yaw-rate) without falling, and track the command
  3) (optional full) continue across the platform and down the 3 m ramp to ground

Runs against the delivered real-course MuJoCo scene (geometry/friction identical to
the canonical package `real_course_stairs_mujoco/real_course.xml`; contact solver
is the documented 200 Hz deviation: timestep 0.005, solref 0.007 1).

Output: JSON with per-scenario pass/no-fall/tracking metrics.
"""
import argparse
import json
import math
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import mujoco as mj
import numpy as np

import multicap_eval_mj as M
# d17p: private scene dir (parallel evals share /tmp/multicap otherwise)
M.OUTDIR = os.path.join('/tmp', f'multicap_eval_{os.getpid()}')
os.makedirs(M.OUTDIR, exist_ok=True)

WHEEL_R = 0.086
PLATFORM_X = 2.25
PLATFORM_Z = 0.72          # root z threshold for "on the platform" (crouched policies ~0.85)
GROUND_EXIT_X = 5.3


def settle(sim, seconds=0.6):
    n = int(round(seconds / 0.02))
    for _ in range(n):
        obs = sim.build_obs((0.0, 0.0, 0.0))
        a, _, _ = sim.act(obs, (0.0, 0.0, 0.0))
        sim.apply(a)
        sim.step(4)


def corridor_scene():
    """Real-course scene + invisible side walls at y=+-0.65 over the staircase
    corridor (x 0.55..2.75, height 1.4 m).

    The canonical real_course.xml has open flanks, so a policy can walk AROUND the
    1.2 m wide staircase on the ground plane (observed: merge-v3 chunk1 rc x_end
    15 m with max root z 0.456 = never climbed). The acceptance intent is "climb
    the real staircase up the 1.2 m corridor", so the corridor walls are added.
    Walls are ghost-like (friction 0.1, ignore collisions with nothing else) and
    do not change the staircase geometry/friction."
    """
    import xml.etree.ElementTree as ET
    src = M.build_real_course(0.55, os.path.join(M.OUTDIR, "rc_min_scene.xml"))
    tree = ET.parse(src)
    root = tree.getroot()
    world = root.find("worldbody")
    for tag, y in (("neg", -0.65), ("pos", 0.65)):
        ET.SubElement(world, "geom", name=f"corridor_wall_{tag}", type="box",
                      size="1.10 0.02 0.70", pos=f"1.65 {y} 0.70",
                      friction="0.1 0.005 0.0001", contype="1", conaffinity="15",
                      rgba="0.30 0.30 0.30 0.35", solref="0.007 1")
    out = os.path.join(os.path.dirname(os.path.abspath(src)),
                       "as2w_real_course_corridor.xml")
    tree.write(out, encoding="unicode")
    return out


def run_scenario(onnx, name, phase2_cmd=None, phase2_dur=8.0, phase2_heading=True,
                 full_course=False, start_x=0.0, climb_vx=0.4, full_vx=0.5,
                 climb_budget=35.0, full_budget=40.0, phase2_scale=1.0):
    M.ONNX_GLOBAL = onnx
    scene = corridor_scene()
    sim = M.StrictMujoco(scene, onnx, order=M.ACTION_ORDER, servo=True)
    sim._place_default()
    sim.data.qpos[0] = start_x
    sim.data.qvel[:] = 0.0
    mj.mj_forward(sim.model, sim.data)
    sim.reset_history()
    sim.last_action[:] = 0.0
    settle(sim)

    fall = False
    fall_run = 0
    plat_hold = 0.0
    best_plat = 0.0
    gnd_hold = 0.0
    best_gnd = 0.0
    t = 0.0
    phase = "climb"
    p2 = {"vy": [], "yaw0": None, "yaw1": None, "t0": None, "t1": None, "x0": None, "x1": None}
    step = 0.02

    def control(cmd):
        yaw = M.yaw_of(sim.data.qpos)
        c = list(cmd)
        if c[2] == 0.0 and phase2_heading and phase == "phase2":
            c[2] = float(np.clip(-1.0 * yaw, -0.6, 0.6))
        elif phase == "climb":
            c[2] = float(np.clip(-1.0 * yaw, -0.6, 0.6))
        obs = sim.build_obs(tuple(c))
        a, _, _ = sim.act(obs, tuple(c))
        sim.apply(a)
        sim.step(4)

    # ---- phase 1: climb up the real staircase (inside the 1.2 m corridor)
    max_abs_y = 0.0
    max_rz_climb = 0.0
    for _ in range(int(climb_budget / step)):
        control((climb_vx, 0.0, 0.0))
        t += step
        tilt = sim.tilt_deg()
        rz = float(sim.data.qpos[2])
        rx = float(sim.data.qpos[0])
        max_abs_y = max(max_abs_y, abs(float(sim.data.qpos[1])))
        max_rz_climb = max(max_rz_climb, rz)
        if rz > PLATFORM_Z and rx > 1.9:
            plat_hold += step
            best_plat = max(best_plat, plat_hold)
        else:
            plat_hold = 0.0
        if tilt > 60.0:
            fall_run += 1
            if fall_run >= 5:
                fall = True
        else:
            fall_run = 0
        if best_plat >= 0.5 and rx > PLATFORM_X:
            break
        if fall:
            break
    climb_ok = bool(best_plat >= 0.5 and not fall)

    # ---- phase 2: commanded motion on the stairs / platform
    p2_ok = True
    if phase2_cmd is not None and climb_ok and not full_course:
        phase = "phase2"
        if phase2_scale != 1.0:
            phase2_cmd = tuple(float(c) * phase2_scale for c in phase2_cmd)
        n2 = int(round(phase2_dur / step))
        p2["yaw0"] = M.yaw_of(sim.data.qpos)
        p2["x0"] = float(sim.data.qpos[0])
        p2["t0"] = t
        for _ in range(n2):
            control(phase2_cmd)
            t += step
            tilt = sim.tilt_deg()
            p2["vy"].append(float(sim.data.qvel[1]))
            if tilt > 60.0:
                fall_run += 1
                if fall_run >= 5:
                    fall = True
            else:
                fall_run = 0
            if fall:
                break
        p2["yaw1"] = M.yaw_of(sim.data.qpos)
        p2["x1"] = float(sim.data.qpos[0])
        p2["t1"] = t
        p2_ok = (not fall)
        if phase2_cmd[2] != 0.0:
            yr = (p2["yaw1"] - p2["yaw0"]) / max(1e-6, (p2["t1"] - p2["t0"]))
            p2["yaw_rate"] = yr
            p2_ok = p2_ok and abs(yr - phase2_cmd[2]) <= 0.25
        elif abs(phase2_cmd[1]) > 1e-6:
            mvy = float(np.mean(p2["vy"])) if p2["vy"] else 0.0
            p2["mean_vy"] = mvy
            p2_ok = p2_ok and abs(mvy - phase2_cmd[1]) <= 0.15
        else:
            p2["dx"] = (p2["x1"] - p2["x0"]) if p2["x1"] is not None else 0.0
            p2_ok = p2_ok and (abs(p2["dx"]) >= 0.2 * phase2_scale if phase2_cmd[0] != 0.0 else True)

    # ---- optional: platform + down-ramp to ground
    if full_course and climb_ok and not fall:
        phase = "full"
        for _ in range(int(full_budget / step)):
            control((full_vx, 0.0, 0.0))
            t += step
            tilt = sim.tilt_deg()
            rz = float(sim.data.qpos[2])
            rx = float(sim.data.qpos[0])
            if rz < 0.55 and rx > GROUND_EXIT_X:
                gnd_hold += step
                best_gnd = max(best_gnd, gnd_hold)
            else:
                gnd_hold = 0.0
            if tilt > 60.0:
                fall_run += 1
                if fall_run >= 5:
                    fall = True
            else:
                fall_run = 0
            if best_gnd >= 0.5 or fall:
                break

    res = {
        "scenario": name,
        "onnx": os.path.basename(os.path.dirname(os.path.dirname(onnx))),
        "climb_ok": climb_ok,
        "platform_hold_s": round(best_plat, 2),
        "max_abs_y": round(max_abs_y, 3),
        "max_root_z_climb": round(max_rz_climb, 3),
        "fall": bool(fall),
        "duration_s": round(t, 2),
        "x_end": round(float(sim.data.qpos[0]), 2),
        "z_end": round(float(sim.data.qpos[2]), 3),
        "tilt_max": round(float(np.max([sim.tilt_deg()])), 1),
        "climb_vx": climb_vx, "full_vx": full_vx,
    }
    if phase2_cmd is not None and "yaw_rate" in p2:
        res["yaw_rate"] = round(p2["yaw_rate"], 3)
    if phase2_cmd is not None and "mean_vy" in p2:
        res["mean_vy"] = round(p2["mean_vy"], 3)
    if phase2_cmd is not None and "dx" in p2:
        res["phase2_dx"] = round(p2["dx"], 3)
    if full_course:
        res["ground_hold_s"] = round(best_gnd, 2)
        res["pass"] = bool(climb_ok and best_gnd >= 0.5 and not fall)
    elif phase2_cmd is None:
        res["pass"] = climb_ok
    else:
        res["pass"] = bool(climb_ok and p2_ok)
    return res


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--onnx", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--quick", action="store_true")
    ap.add_argument("--climb-vx", type=float, default=0.4,
                    help="climb command [m/s] (slow mode: e.g. 0.25)")
    ap.add_argument("--full-vx", type=float, default=0.5,
                    help="full-course/ramp command [m/s] (slow: 0.25)")
    ap.add_argument("--climb-budget", type=float, default=35.0)
    ap.add_argument("--full-budget", type=float, default=40.0)
    ap.add_argument("--phase2-scale", type=float, default=1.0,
                    help="scale phase-2 (fwd/back/vy/wz) commands and their acceptance thresholds; slow mode e.g. 0.6")
    ap.add_argument("--start-x", type=float, default=0.0,
                    help="diagnostic: start this far along +x (close to the "
                    "first riser separates 'cannot climb' from 'cannot reach')")
    args = ap.parse_args()
    os.makedirs(M.OUTDIR, exist_ok=True)
    cases = [
        ("climb_up", None, 0.0, False),
        ("climb_then_fwd", (0.3, 0.0, 0.0), 8.0, False),
        ("climb_then_back", (-0.3, 0.0, 0.0), 8.0, False),
        ("climb_then_vy_p02", (0.0, 0.2, 0.0), 8.0, False),
        ("climb_then_vy_m02", (0.0, -0.2, 0.0), 8.0, False),
        ("climb_then_wz_p03", (0.0, 0.0, 0.3), 8.0, False),
        ("climb_then_wz_m03", (0.0, 0.0, -0.3), 8.0, False),
        ("full_course", None, 0.0, True),
    ]
    if args.quick:
        cases = [c for c in cases if c[0] in ("climb_up", "climb_then_fwd",
                                             "climb_then_back", "climb_then_wz_p03",
                                             "full_course")]
    out = {}
    for name, cmd, dur, full in cases:
        r = run_scenario(args.onnx, name, phase2_cmd=cmd, phase2_dur=dur, full_course=full,
                     start_x=args.start_x,
                     climb_vx=args.climb_vx, full_vx=args.full_vx,
                     climb_budget=args.climb_budget, full_budget=args.full_budget,
                     phase2_scale=args.phase2_scale)
        out[name] = r
        print(name, "pass" if r["pass"] else "FAIL", "climb" if r["climb_ok"] else "no-climb",
              "fall" if r["fall"] else "", "x_end", r["x_end"], flush=True)
    with open(args.out, "w", encoding="utf-8") as fh:
        json.dump(out, fh, indent=2)
    print("WROTE", args.out)


if __name__ == "__main__":
    main()
