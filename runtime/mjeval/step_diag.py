"""Diagnostic: can a policy step onto a single riser? (lift vs forward vs stall)

For one ONNX and a set of riser heights, run a single-step scene in MuJoCo
(scene built with multicap_eval_mj.build_stairs_up, first riser at x=1.3),
command forward 0.4 m/s with heading hold for 15 s, and record:
  - root x/z, per-wheel world z
  - whether a wheel ever reaches the step top level (wheel center >= h + r - 0.01)
  - whether the root climbs (root z > h + 0.35)
  - whether the robot advances past the riser (x > 1.6)
  - wheel spin slip (dq * r) vs ground speed
Prints a JSON summary per height.
"""
import json
import os
import sys

sys.path.insert(0, "/root/gpufree-data/as2w-strict-work/mjeval")
import mujoco as mj
import numpy as np

import multicap_eval_mj as M

OUTDIR = "/tmp/step_diag"
os.makedirs(OUTDIR, exist_ok=True)


def run(onnx, height, duration=15.0):
    M.N = 1
    M.HEIGHT = height
    M.TREAD = 0.295
    M.FIRST = 1.3
    path = M.build_stairs_up(0.55, os.path.join(OUTDIR, f"step_{height:.3f}.xml"))
    sim = M.StrictMujoco(path, onnx, order=M.ACTION_ORDER, servo=True)
    sim._place_default()
    sim.data.qvel[:] = 0.0
    mj.mj_forward(sim.model, sim.data)
    sim.reset_history()
    sim.last_action[:] = 0.0
    wheel_ids = [mj.mj_name2id(sim.model, mj.mjtObj.mjOBJ_BODY, f"{l}_foot") for l in M.WHEELS]
    base = mj.mj_name2id(sim.model, mj.mjtObj.mjOBJ_BODY, "base_link")
    n = int(round(duration / 0.02))
    xs, zs, wheel_z = [], [], []
    wheel_reached_top = np.zeros(4, dtype=bool)
    loaded = np.zeros((n, 4), dtype=bool)
    dqw = np.zeros((n, 4))
    for k in range(n):
        yaw = M.yaw_of(sim.data.qpos)
        cmd = (0.4, 0.0, float(np.clip(-1.0 * yaw, -0.6, 0.6)))
        obs = sim.build_obs(cmd)
        a, _, _ = sim.act(obs, cmd)
        sim.apply(a)
        sim.step(4)
        xs.append(float(sim.data.qpos[0]))
        zs.append(float(sim.data.qpos[2]))
        for j, bid in enumerate(wheel_ids):
            z = float(sim.data.xpos[bid][2])
            wheel_z.append((j, z)) if False else None
            if z >= height + 0.086 - 0.01:
                wheel_reached_top[j] = True
            jid = mj.mj_name2id(sim.model, mj.mjtObj.mjOBJ_JOINT, f"{M.WHEELS[j]}_foot")
            dqw[k, j] = sim.data.qvel[sim.model.jnt_dofadr[jid]]
    xs = np.array(xs)
    zs = np.array(zs)
    res = {
        "onnx": os.path.basename(os.path.dirname(os.path.dirname(onnx))),
        "riser_height": height,
        "x_end": round(float(xs[-1]), 2),
        "x_max": round(float(xs.max()), 2),
        "root_z_max": round(float(zs.max()), 3),
        "advanced_past_riser": bool(xs.max() > 1.6),
        "climbed": bool(zs.max() > height + 0.35),
        "wheel_reached_step_top": [bool(v) for v in wheel_reached_top],
        "mean_wheel_speed_rads": round(float(np.abs(dqw).mean()), 2),
    }
    return res


def main():
    onnxs = sys.argv[1:]
    heights = [0.03, 0.05, 0.085, 0.17]
    out = []
    for onnx in onnxs:
        for h in heights:
            r = run(onnx, h)
            out.append(r)
            print(json.dumps(r), flush=True)
    with open(os.path.join(OUTDIR, "diag.json"), "w") as fh:
        json.dump(out, fh, indent=2)
    print("WROTE", os.path.join(OUTDIR, "diag.json"))


if __name__ == "__main__":
    main()
