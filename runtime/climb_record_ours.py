"""Record a 200 Hz climb trace of one ONNX policy on the real-course corridor
scene (same scene/control as rc_min_accept.py), for posture comparison with the
factory stair data. Read-only MuJoCo simulation; no training, no GPU.

Usage:
  python climb_record_ours.py --onnx <policy.onnx> --out <csv> [--seconds 25]
"""
import argparse
import csv
import math
import os
import sys

os.environ.setdefault("MUJOCO_GL", "egl")
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "mjeval"))

import mujoco as mj
import numpy as np

import multicap_eval_mj as M


def quat_pitch_roll(q):
    w, x, y, z = q
    pitch = math.degrees(math.asin(max(-1.0, min(1.0, 2 * (w * y - z * x)))))
    roll = math.degrees(math.atan2(2 * (w * x + y * z), 1 - 2 * (x * x + y * y)))
    return pitch, roll


def build_corridor_scene():
    import xml.etree.ElementTree as ET
    src = M.build_real_course(0.55, os.path.join(M.OUTDIR, "rc_record_scene.xml"))
    tree = ET.parse(src)
    root = tree.getroot()
    world = root.find("worldbody")
    for tag, y in (("neg", -0.65), ("pos", 0.65)):
        ET.SubElement(world, "geom", name=f"corridor_wall_{tag}", type="box",
                      size="1.10 0.02 0.70", pos=f"1.65 {y} 0.70",
                      friction="0.1 0.005 0.0001", contype="1", conaffinity="15",
                      rgba="0.30 0.30 0.30 0.35", solref="0.007 1")
    out = os.path.join(os.path.dirname(os.path.abspath(src)), "as2w_rc_record_corridor.xml")
    tree.write(out, encoding="unicode")
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--onnx", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--seconds", type=float, default=25.0)
    ap.add_argument("--cmd-vx", type=float, default=0.4)
    args = ap.parse_args()

    scene = build_corridor_scene()
    sim = M.StrictMujoco(scene, args.onnx, order=M.ACTION_ORDER, servo=True)
    sim._place_default()
    sim.data.qpos[0] = 0.0
    sim.data.qvel[:] = 0.0
    mj.mj_forward(sim.model, sim.data)
    sim.reset_history()
    sim.last_action[:] = 0.0

    # settle 0.6 s
    for _ in range(30):
        obs = sim.build_obs((0.0, 0.0, 0.0))
        a, _, _ = sim.act(obs, (0.0, 0.0, 0.0))
        sim.apply(a)
        sim.step(4)

    n_steps = int(args.seconds / 0.02)
    rows = []
    for k in range(n_steps):
        yaw = M.yaw_of(sim.data.qpos)
        cmd = (args.cmd_vx, 0.0, float(np.clip(-1.0 * yaw, -0.6, 0.6)))
        obs = sim.build_obs(cmd)
        a, _, _ = sim.act(obs, cmd)
        sim.apply(a)
        # record at 200 Hz (4 physics steps per 50 Hz control step)
        for sub in range(4):
            sim.step(1)
            qpos = sim.data.qpos
            qvel = sim.data.qvel
            roll, pitch = 0.0, 0.0
            quat = qpos[3:7]
            pitch, roll = quat_pitch_roll(quat)
            row = {
                "t_s": round(0.02 * k + 0.005 * (sub + 1), 4),
                "base_x": float(qpos[0]), "base_y": float(qpos[1]), "base_z": float(qpos[2]),
                "roll_deg": roll, "pitch_deg": pitch,
            }
            for li, leg in enumerate(["FL", "FR", "RL", "RR"]):
                row[f"q_{leg}_hip"] = float(sim.data.qpos[sim.model.jnt_qposadr[
                    mj.mj_name2id(sim.model, mj.mjtObj.mjOBJ_JOINT, f"{leg}_hip")]])
                row[f"q_{leg}_thigh"] = float(sim.data.qpos[sim.model.jnt_qposadr[
                    mj.mj_name2id(sim.model, mj.mjtObj.mjOBJ_JOINT, f"{leg}_thigh")]])
                row[f"q_{leg}_calf"] = float(sim.data.qpos[sim.model.jnt_qposadr[
                    mj.mj_name2id(sim.model, mj.mjtObj.mjOBJ_JOINT, f"{leg}_calf")]])
                row[f"dq_{leg}_foot"] = float(sim.data.qvel[sim.model.jnt_dofadr[
                    mj.mj_name2id(sim.model, mj.mjtObj.mjOBJ_JOINT, f"{leg}_foot")]])
            rows.append(row)

    with open(args.out, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)
    print("WROTE", args.out, "rows", len(rows))


if __name__ == "__main__":
    main()

