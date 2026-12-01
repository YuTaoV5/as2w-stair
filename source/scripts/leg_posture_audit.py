"""Flat-ground leg posture audit (2026-12-01, user request d17k).

User noticed the policy "sticks one leg out" while walking on the flat. This
script runs the flat scene at 0.5 m/s, records the 12 leg joints and reports:
  - per-leg mean thigh/calf/hip posture
  - left/right asymmetry  |FL-FR|, |RL-RR| (thigh & calf)
  - hip deviation from the factory default (FL/RL -0.15, FR/RR +0.15)
Verdict (flat_posture_pass): thigh L/R diff <= 0.15 rad, calf L/R diff <= 0.15,
and max |hip - default| <= 0.15.
Reference: the official stock flat walk is symmetric (hip ~ -+0.1 rad,
thigh ~ 0.48-0.51, calf ~ -0.9 on all four legs).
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

LEGS = ["FL", "FR", "RL", "RR"]
HIP_DEFAULT = {"FL": -0.15, "FR": 0.15, "RL": -0.15, "RR": 0.15}


def audit(onnx, duration=15.0, warmup=4.0):
    scene = M.build_flat(0.55, "/tmp/legposture_flat.xml")
    sim = M.StrictMujoco(scene, onnx, order=M.ACTION_ORDER, servo=True)
    sim._place_default()
    sim.data.qvel[:] = 0.0
    mj.mj_forward(sim.model, sim.data)
    sim.reset_history()
    sim.last_action[:] = 0.0
    jids = {}
    for leg in LEGS:
        for jn in ("hip", "thigh", "calf"):
            jids[(leg, jn)] = mj.mj_name2id(sim.model, mj.mjtObj.mjOBJ_JOINT, f"{leg}_{jn}")
    n = int(round(duration / 0.02))
    samples = {leg: {jn: [] for jn in ("hip", "thigh", "calf")} for leg in LEGS}
    xs = []
    for k in range(n):
        yaw = M.yaw_of(sim.data.qpos)
        cmd = (0.5, 0.0, float(np.clip(-1.0 * yaw, -0.6, 0.6)))
        obs = sim.build_obs(cmd)
        a, _, _ = sim.act(obs, cmd)
        sim.apply(a)
        sim.step(4)
        xs.append(float(sim.data.qpos[0]))
        if k * 0.02 >= warmup:
            for leg in LEGS:
                for jn in ("hip", "thigh", "calf"):
                    adr = sim.model.jnt_qposadr[jids[(leg, jn)]]
                    samples[leg][jn].append(float(sim.data.qpos[adr]))
    res = {}
    for leg in LEGS:
        for jn in ("hip", "thigh", "calf"):
            v = np.array(samples[leg][jn])
            res[f"{leg}_{jn}"] = {"mean": round(float(v.mean()), 3), "std": round(float(v.std()), 3)}
    thigh_lr_front = abs(res["FL_thigh"]["mean"] - res["FR_thigh"]["mean"])
    thigh_lr_rear = abs(res["RL_thigh"]["mean"] - res["RR_thigh"]["mean"])
    calf_lr_front = abs(res["FL_calf"]["mean"] - res["FR_calf"]["mean"])
    calf_lr_rear = abs(res["RL_calf"]["mean"] - res["RR_calf"]["mean"])
    hip_dev = max(abs(res[f"{leg}_hip"]["mean"] - HIP_DEFAULT[leg]) for leg in LEGS)
    out = {
        "onnx": os.path.basename(os.path.dirname(os.path.dirname(onnx))),
        "dx": round(xs[-1] - xs[0], 2),
        "thigh_lr_front": round(thigh_lr_front, 3),
        "thigh_lr_rear": round(thigh_lr_rear, 3),
        "calf_lr_front": round(calf_lr_front, 3),
        "calf_lr_rear": round(calf_lr_rear, 3),
        "hip_dev_max": round(hip_dev, 3),
        "joints": res,
        "flat_posture_pass": bool(
            thigh_lr_front <= 0.15 and thigh_lr_rear <= 0.15
            and calf_lr_front <= 0.15 and calf_lr_rear <= 0.15
            and hip_dev <= 0.15
        ),
    }
    return out


def main():
    out = []
    for onnx in sys.argv[1:]:
        r = audit(onnx)
        out.append(r)
        print(json.dumps(r), flush=True)


if __name__ == "__main__":
    main()
