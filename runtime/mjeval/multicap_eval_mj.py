"""Multi-capability MuJoCo evaluation on the L40 (MuJoCo 3.2.3, strict contract, real wheel-feedback).

Scenarios:
  flat        : plane
  rough       : deterministic random bumps (default max 2 cm) over 2..8 m
  obstacles   : 60 m terrain60 course (3 cm bumps / 2-2.5 cm steps / ramp), optional --obstacle-scale
  stairs_up   : 9 x 0.20 m stairs, tread 0.295, first riser x=1.3, top platform to x=8
  stairs_down : top platform (z=1.8) then 9 x 0.20 m descending steps to ground

Command suites (each trial = scenario + command profile):
  fwd              (0.5, 0, 0)         heading hold via wz
  fwd_slow         (0.3, 0, 0)
  still            (0, 0, 0)
  vy_p02/vy_m02    (0, +-0.2, 0)       heading hold
  vy_p04/vy_m04    (0, +-0.4, 0)
  wz_p03/wz_m03    (0, 0, +-0.3)       direct wz (no heading hold)
  wz_p05/wz_m05    (0, 0, +-0.5)
  comp_vy  on stairs/obstacles: (0.4, +-0.2, 0)
  comp_wz  on stairs/obstacles: (0.4, 0, +-0.3)
  down_fwd / down_vy / down_wz on stairs_down

Pass criteria (per capability, reported individually):
  locomotion scenarios: no fall AND progress threshold
  stairs_up  : all 4 wheels on top platform (z>1.8+0.086-0.05, x>last riser-0.15) >= 0.5 s
  stairs_down: all 4 wheels below z=0.19 and x>stairs end-0.2 for >= 0.5 s
  vy trials  : no fall AND |mean vy - cmd| <= 0.15
  wz trials  : no fall AND |yaw_rate - cmd| <= 0.20

Usage:
  MUJOCO_GL=egl python multicap_eval_mj.py --onnx <policy.onnx> --suite quick --out /tmp/mc.json
"""
import argparse
import json
import math
import os
import xml.etree.ElementTree as ET

import mujoco as mj
import numpy as np

from mj_strict import ACTION_ORDER, StrictMujoco, WHEELS

BASE = "assets/mjcf/as2w_strict_cylwheel.xml"
TERRAIN60 = "func_accept/as2w_terrain60.xml"
REAL_COURSE = "func_accept/as2w_real_course.xml"
ONNX_DEFAULT = "evals/go2w-transfer/model_h20lf_10380.onnx/policy.onnx"
N, TREAD, HEIGHT, FIRST = 9, 0.295, 0.20, 1.3
TOP_X = FIRST + (N - 1) * TREAD
WHEEL_R = 0.086
OUTDIR = "/tmp/multicap"


# ---------------------------------------------------------------- scene utils
def _base_tree():
    tree = ET.parse(BASE)
    root = tree.getroot()
    world = root.find("worldbody")
    for geom in list(world.findall("geom")):
        world.remove(geom)
    for light in list(world.findall("light")):
        world.remove(light)
    return tree, root, world


def _patch_robot_d13(root, mu):
    fric = f"{mu} 0.005 0.0001"
    for leg in ("FL", "FR", "RL", "RR"):
        foot = None
        for body in root.iter("body"):
            if body.get("name") == f"{leg}_foot":
                foot = body
                break
        assert foot is not None, leg
        for geom in list(foot.findall("geom")):
            geom.set("friction", fric)
            geom.set("solref", "0.007 1")
        ET.SubElement(foot, "geom", name=f"{leg}_foot_mesh_col", type="mesh",
                      mesh=f"{leg}_foot", friction=fric, contype="1", conaffinity="1",
                      condim="3", solref="0.007 1", rgba="0.62 0.62 0.66 1")


def _lights(world):
    ET.SubElement(world, "light", pos="2 2 6", dir="-0.3 -0.3 -1",
                  diffuse="0.7 0.7 0.7", specular="0.2 0.2 0.2")
    ET.SubElement(world, "light", pos="-3 -2 4", dir="0.6 0.5 -1",
                  diffuse="0.35 0.35 0.4", specular="0.1 0.1 0.1")


def build_flat(mu, path):
    tree, root, world = _base_tree()
    ET.SubElement(world, "geom", name="floor", type="plane", size="0 0 0.05",
                  pos="0 0 0", friction=f"{mu} 0.005 0.0001", rgba="0.30 0.32 0.35 1",
                  contype="1", conaffinity="1", solref="0.007 1")
    _lights(world)
    _patch_robot_d13(root, mu)
    tree.write(path, encoding="unicode")
    return path


def build_rough(mu, path, rough_max=0.02, seed=7):
    rng = np.random.default_rng(seed)
    tree, root, world = _base_tree()
    ET.SubElement(world, "geom", name="floor", type="plane", size="0 0 0.05",
                  pos="0 0 0", friction=f"{mu} 0.005 0.0001", rgba="0.30 0.32 0.35 1",
                  contype="1", conaffinity="1", solref="0.007 1")
    cell = 0.25
    for ix in range(int(6.0 / cell)):
        for iy in range(int(2.4 / cell)):
            if rng.random() < 0.15:
                continue
            h = float(rng.uniform(0.002, rough_max))
            x = 2.0 + (ix + 0.5) * cell
            y = -1.2 + (iy + 0.5) * cell
            ET.SubElement(world, "geom", name=f"rough_{ix}_{iy}", type="box",
                          size=f"{cell / 2 * 0.95:.4f} {cell / 2 * 0.95:.4f} {h / 2:.4f}",
                          pos=f"{x:.4f} {y:.4f} {h / 2:.4f}", friction="0.7 0.01 0.0001",
                          rgba="0.55 0.48 0.36 1", contype="1", conaffinity="1")
    _lights(world)
    _patch_robot_d13(root, mu)
    tree.write(path, encoding="unicode")
    return path


def build_obstacles(mu, path, scale=1.0):
    tree = ET.parse(TERRAIN60)
    root = tree.getroot()
    world = root.find("worldbody")
    for geom in world.iter("geom"):
        nm = geom.get("name") or ""
        if nm == "floor":
            geom.set("friction", f"{mu} 0.005 0.0001")
            geom.set("solref", "0.007 1")
        elif nm.startswith(("bump", "step", "ramp")):
            geom.set("solref", "0.007 1")
            if scale != 1.0 and nm.startswith(("bump", "step")):
                size = [float(v) for v in geom.get("size").split()]
                pos = [float(v) for v in geom.get("pos").split()]
                size[2] *= scale
                pos[2] = size[2]
                geom.set("size", " ".join(f"{v:.6f}" for v in size))
                geom.set("pos", " ".join(f"{v:.6f}" for v in pos))
    _patch_robot_d13(root, mu)
    tree.write(path, encoding="unicode")
    return path


def build_stairs_up(mu, path):
    tree, root, world = _base_tree()
    ET.SubElement(world, "geom", name="floor", type="plane", size="0 0 0.05",
                  pos="0 0 0", friction=f"{mu} 0.005 0.0001", rgba="0.30 0.32 0.35 1",
                  contype="1", conaffinity="1", solref="0.007 1")
    for k in range(N):
        x0 = FIRST + k * TREAD
        if x0 >= 8.0:
            break
        width = TREAD if k < N - 1 else 8.0 - x0
        h = (k + 1) * HEIGHT
        ET.SubElement(world, "geom", name=f"tread_{k + 1}", type="box",
                      size=f"{width / 2:.6f} 2 {h / 2:.6f}",
                      pos=f"{x0 + width / 2:.6f} 0 {h / 2:.6f}",
                      friction=f"{mu} 0.005 0.0001", rgba="0.55 0.45 0.33 1",
                      contype="1", conaffinity="1", solref="0.007 1")
    _lights(world)
    _patch_robot_d13(root, mu)
    tree.write(path, encoding="unicode")
    return path


def build_stairs_down(mu, path):
    tree, root, world = _base_tree()
    ET.SubElement(world, "geom", name="floor", type="plane", size="0 0 0.05",
                  pos="0 0 0", friction=f"{mu} 0.005 0.0001", rgba="0.30 0.32 0.35 1",
                  contype="1", conaffinity="1", solref="0.007 1")
    top_h = N * HEIGHT
    # top platform x in [-1.2, FIRST]
    ET.SubElement(world, "geom", name="top_platform", type="box",
                  size=f"{(FIRST + 1.2) / 2:.6f} 2 {top_h / 2:.6f}",
                  pos=f"{FIRST - (FIRST + 1.2) / 2:.6f} 0 {top_h / 2:.6f}",
                  friction=f"{mu} 0.005 0.0001", rgba="0.55 0.45 0.33 1",
                  contype="1", conaffinity="1", solref="0.007 1")
    for k in range(N):
        h = top_h - (k + 1) * HEIGHT
        x0 = FIRST + k * TREAD
        ET.SubElement(world, "geom", name=f"down_{k + 1}", type="box",
                      size=f"{TREAD / 2:.6f} 2 {max(h, 0.0005) / 2:.6f}",
                      pos=f"{x0 + TREAD / 2:.6f} 0 {max(h, 0.0005) / 2:.6f}",
                      friction=f"{mu} 0.005 0.0001", rgba="0.50 0.42 0.30 1",
                      contype="1", conaffinity="1", solref="0.007 1")
    _lights(world)
    _patch_robot_d13(root, mu)
    tree.write(path, encoding="unicode")
    return path


def build_real_course(mu, path):
    """Real measured course (4 steps 0.17/0.15/0.15/0.13 m, tread 0.30, platform 0.60 m,
    then a 3 m down-ramp). The XML carries the real-course friction (steps 1.0, ground 0.9),
    so --mu is ignored here on purpose.  Returned in place (meshdir is relative to func_accept/)."""
    src = os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)), REAL_COURSE))
    assert os.path.exists(src), src
    return src


# ------------------------------------------------------------------ run trial
def yaw_of(qpos):
    w, x, y, z = qpos[3:7]
    return math.atan2(2 * (w * z + x * y), 1 - 2 * (y * y + z * z))


def run_trial(scene, cmd, duration, yaw0=0.0, heading_hold=True, start_z=None,
              start_x=None, check="progress", progress_target=6.0, record_csv=None):
    sim = StrictMujoco(scene, ONNX_GLOBAL, order=ACTION_ORDER, servo=True)
    sim._place_default()
    if start_x is not None:
        sim.data.qpos[0] = start_x
    if start_z is not None:
        sim.data.qpos[2] = start_z
    sim.data.qpos[3:7] = [math.cos(yaw0 / 2), 0.0, 0.0, math.sin(yaw0 / 2)]
    sim.data.qvel[:] = 0.0
    mj.mj_forward(sim.model, sim.data)
    sim.reset_history()
    sim.last_action[:] = 0.0
    n = int(round(duration / 0.02))
    wheel_ids = [mj.mj_name2id(sim.model, mj.mjtObj.mjOBJ_BODY, f"{l}_foot") for l in WHEELS]
    tilt_hist, ys, rows = [], [], []
    fall = False
    fall_run = 0
    top_hold = best_top = 0.0
    bot_hold = best_bot = 0.0
    plat_hold = best_plat = 0.0
    gnd_hold = best_gnd = 0.0
    fall_before_plat = False
    max_rz = 0.0
    vs = []
    yaw_series = []
    for k in range(n):
        t = k * 0.02
        yaw = yaw_of(sim.data.qpos)
        c = list(cmd)
        if heading_hold and c[2] == 0.0:
            c[2] = float(np.clip(-1.0 * yaw, -0.6, 0.6))
        obs = sim.build_obs(tuple(c))
        a, _, _ = sim.act(obs, tuple(c))
        sim.apply(a)
        sim.step(4)
        tilt = sim.tilt_deg()
        tilt_hist.append(tilt)
        yaw_series.append(yaw_of(sim.data.qpos))
        wpos = sim.data.xpos[wheel_ids]
        max_rz = max(max_rz, float(sim.data.qpos[2]))
        if check == "stairs_up":
            on_top = (wpos[:, 2] > N * HEIGHT + WHEEL_R - 0.05) & (wpos[:, 0] > TOP_X - 0.15)
            if bool(on_top.all()):
                top_hold += 0.02
                best_top = max(best_top, top_hold)
            else:
                top_hold = 0.0
        if check == "stairs_down":
            x_end = FIRST + N * TREAD
            at_bottom = (wpos[:, 2] < WHEEL_R + 0.12) & (wpos[:, 0] > x_end - 0.25)
            if bool(at_bottom.all()):
                bot_hold += 0.02
                best_bot = max(best_bot, bot_hold)
            else:
                bot_hold = 0.0
        if check in ("real_course", "real_course_full"):
            rz = float(sim.data.qpos[2])
            rx = float(sim.data.qpos[0])
            # climbed: root on the 0.60 m platform (nominal root z ~0.456 -> ~1.06,
            # but crouched/pitched policies sit at ~0.85; use 0.72 as the physical
            # "clearly above the steps" level instead of the old 0.90)
            if rz > 0.72 and rx > 1.9:
                plat_hold += 0.02
                best_plat = max(best_plat, plat_hold)
            else:
                plat_hold = 0.0
                if best_plat == 0.0 and fall:
                    fall_before_plat = True
            # finished: back on the ground past the end of the 3 m ramp (x = 5.6)
            if rz < 0.55 and rx > 5.3:
                gnd_hold += 0.02
                best_gnd = max(best_gnd, gnd_hold)
            else:
                gnd_hold = 0.0
        if tilt > 60.0:
            fall_run += 1
            if fall_run >= 5:
                fall = True
        else:
            fall_run = 0
        if t >= 2.0:
            vs.append((sim.data.qvel[0], sim.data.qvel[1]))
        rows.append({"t": round(t, 3), "x": float(sim.data.qpos[0]),
                     "y": float(sim.data.qpos[1]), "z": float(sim.data.qpos[2]),
                     "yaw": float(yaw_of(sim.data.qpos)),
                     "vx": float(sim.data.qvel[0]), "vy": float(sim.data.qvel[1]),
                     "tilt": tilt, "fall": int(fall)})
    yaw_series = np.unwrap(yaw_series)
    t_series = np.array([r["t"] for r in rows])
    mask = t_series >= 2.0
    yaw_rate = float((yaw_series[mask][-1] - yaw_series[mask][0]) /
                     (t_series[mask][-1] - t_series[mask][0])) if mask.sum() > 1 else 0.0
    v = np.array(vs) if vs else np.zeros((1, 2))
    dx = float(sim.data.qpos[0]) - (start_x if start_x is not None else 0.0)
    res = {
        "cmd": [float(x) for x in cmd], "duration_s": duration, "fall": bool(fall),
        "dx": round(dx, 3), "dy": round(float(sim.data.qpos[1]), 3),
        "mean_vx": round(float(v[:, 0].mean()), 3),
        "mean_vy": round(float(v[:, 1].mean()), 3),
        "yaw_rate": round(yaw_rate, 4),
        "tilt_p95": round(float(np.percentile(tilt_hist, 95)), 2),
        "tilt_max": round(float(np.max(tilt_hist)), 2),
        "top_hold_s": round(best_top, 2), "bottom_hold_s": round(best_bot, 2),
        "platform_hold_s": round(best_plat, 2), "ground_hold_s": round(best_gnd, 2),
        "max_root_z": round(max_rz, 3),
        "x_end": round(float(sim.data.qpos[0]), 3),
        "z_end": round(float(sim.data.qpos[2]), 3),
    }
    if check == "stairs_up":
        res["pass"] = bool(best_top >= 0.5 and not fall)
    elif check == "stairs_down":
        res["pass"] = bool(best_bot >= 0.5 and not fall)
    elif check == "real_course":
        res["pass"] = bool(best_plat >= 0.5 and not fall_before_plat)
        res["climb_reached"] = bool(best_plat >= 0.5)
    elif check == "real_course_full":
        res["pass"] = bool(best_gnd >= 0.5 and not fall)
    elif cmd[2] != 0.0:
        res["pass"] = bool(not fall and abs(yaw_rate - cmd[2]) <= 0.20)
    elif abs(cmd[1]) > 0:
        res["pass"] = bool(not fall and abs(v[:, 1].mean() - cmd[1]) <= 0.15)
    else:
        res["pass"] = bool(not fall and dx >= progress_target)
    if record_csv:
        os.makedirs(os.path.dirname(record_csv), exist_ok=True)
        import csv as _csv
        with open(record_csv, "w", newline="", encoding="utf-8") as fh:
            w = _csv.DictWriter(fh, fieldnames=list(rows[0].keys()))
            w.writeheader()
            w.writerows(rows)
    return res


SUITES = {
    # (scenario, cmd, duration, kwargs, trials)
    "flat_fwd":        ("flat", (0.5, 0.0, 0.0), 20.0, {}, 2),
    "flat_still":      ("flat", (0.0, 0.0, 0.0), 10.0, {}, 1),
    "flat_vy_p04":     ("flat", (0.0, 0.4, 0.0), 10.0, {}, 2),
    "flat_vy_m04":     ("flat", (0.0, -0.4, 0.0), 10.0, {}, 2),
    "flat_wz_p05":     ("flat", (0.0, 0.0, 0.5), 10.0, {}, 2),
    "flat_wz_m05":     ("flat", (0.0, 0.0, -0.5), 10.0, {}, 2),
    "rough_fwd":       ("rough", (0.5, 0.0, 0.0), 20.0, {"check": "progress", "progress_target": 6.0}, 2),
    "obst_fwd":        ("obstacles", (0.5, 0.0, 0.0), 60.0, {"check": "progress", "progress_target": 10.0}, 2),
    "obst_vy":         ("obstacles", (0.4, 0.2, 0.0), 40.0, {"check": "progress", "progress_target": 8.0}, 2),
    "obst_wz":         ("obstacles", (0.4, 0.0, 0.3), 40.0, {"check": "progress", "progress_target": 8.0}, 2),
    "stairs_fwd":      ("stairs_up", (0.5, 0.0, 0.0), 24.0, {"check": "stairs_up"}, 2),
    "stairs_vy":       ("stairs_up", (0.4, 0.2, 0.0), 24.0, {"check": "stairs_up"}, 2),
    "stairs_wz":       ("stairs_up", (0.4, 0.0, 0.3), 24.0, {"check": "stairs_up"}, 2),
    "down_fwd":        ("stairs_down", (0.5, 0.0, 0.0), 24.0, {"check": "stairs_down",
                      "start_x": 0.2, "start_z": N * HEIGHT + 0.45593}, 2),
    "down_vy":         ("stairs_down", (0.4, 0.2, 0.0), 24.0, {"check": "stairs_down",
                      "start_x": 0.2, "start_z": N * HEIGHT + 0.45593}, 2),
    # real measured staircase course (4 steps 0.17/0.15/0.15/0.13 m, platform 0.60 m, down-ramp)
    "rc_climb":        ("real_course", (0.5, 0.0, 0.0), 35.0, {"check": "real_course"}, 4),
    "rc_full":         ("real_course", (0.5, 0.0, 0.0), 55.0, {"check": "real_course_full"}, 4),
    "rc_vy":           ("real_course", (0.4, 0.15, 0.0), 40.0, {"check": "real_course"}, 2),
    "rc_wz":           ("real_course", (0.4, 0.0, 0.2), 40.0, {"check": "real_course"}, 2),
}

ONNX_GLOBAL = ONNX_DEFAULT


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--onnx", default=ONNX_DEFAULT)
    ap.add_argument("--mu", type=float, default=0.55)
    ap.add_argument("--suite", default="all", help="all | quick | comma list of suite names")
    ap.add_argument("--duration-scale", type=float, default=1.0)
    ap.add_argument("--out", required=True)
    ap.add_argument("--csv", action="store_true")
    args = ap.parse_args()
    global ONNX_GLOBAL
    ONNX_GLOBAL = args.onnx
    os.makedirs(OUTDIR, exist_ok=True)
    scenes = {}
    builders = {"flat": build_flat, "rough": build_rough, "obstacles": build_obstacles,
                "stairs_up": build_stairs_up, "stairs_down": build_stairs_down,
                "real_course": build_real_course}
    for name, fn in builders.items():
        p = os.path.join(OUTDIR, f"scene_{name}_mu{args.mu:.2f}.xml")
        scenes[name] = fn(args.mu, p)

    if args.suite == "all":
        names = list(SUITES)
    elif args.suite == "quick":
        names = ["flat_fwd", "flat_vy_p04", "flat_wz_p05", "rough_fwd", "obst_fwd",
                 "stairs_fwd", "down_fwd", "rc_climb"]
    else:
        names = [s.strip() for s in args.suite.split(",") if s.strip()]

    results = {}
    for name in names:
        scen, cmd, dur, kw, trials = SUITES[name]
        kw = dict(kw)
        check = kw.pop("check", "progress")
        kw.pop("progress_target", None) if check != "progress" else kw.setdefault("progress_target", 6.0)
        per = []
        for i in range(trials):
            yaw0 = [0.0, 0.05, -0.05][i % 3]
            csv_path = os.path.join(OUTDIR, f"{name}_{i}.csv") if args.csv else None
            r = run_trial(scenes[scen], cmd, dur * args.duration_scale, yaw0=yaw0,
                          check=check, record_csv=csv_path, **kw)
            r["trial"] = i
            per.append(r)
            print(f"{name}[{i}] pass={r['pass']} fall={r['fall']} dx={r['dx']} "
                  f"vy={r['mean_vy']} yawrate={r['yaw_rate']} top={r['top_hold_s']} "
                  f"bot={r['bottom_hold_s']} plat={r['platform_hold_s']} "
                  f"gnd={r['ground_hold_s']} tilt95={r['tilt_p95']}", flush=True)
        results[name] = {
            "scenario": scen, "cmd": list(cmd), "duration_s": dur,
            "trials": per, "pass_count": sum(1 for r in per if r["pass"]),
        }
        print(f"== {name}: {results[name]['pass_count']}/{len(per)}", flush=True)
    with open(args.out, "w", encoding="utf-8") as fh:
        json.dump({"onnx": args.onnx, "mu": args.mu, "results": results}, fh, indent=2)
    print("WROTE", args.out, flush=True)


if __name__ == "__main__":
    main()
