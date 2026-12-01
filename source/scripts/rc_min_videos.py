#!/usr/bin/env python3
"""Render one MuJoCo video per real-stair acceptance scenario for a given ONNX.

The scenario logic / scene / control are identical to mjeval/rc_min_accept.py
(real measured staircase + corridor walls). Slow acceptance mode is the primary
criterion (user 2026-12-01: stair/slope speed requirement is low).

Usage:
  MUJOCO_GL=egl python mjeval/rc_min_videos.py --onnx <policy.onnx> --outdir <dir> \
      [--climb-vx 0.25 --full-vx 0.25 --phase2-scale 0.6] [--scenario name ...]

Outputs: <outdir>/<scenario>.mp4 + <outdir>/VIDEOS_SUMMARY.json
"""
import argparse
import json
import os
import subprocess
import sys

os.environ.setdefault("MUJOCO_GL", "egl")

import mujoco as mj
import numpy as np
from PIL import Image, ImageDraw, ImageFont

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
os.environ["MUJOCO_GL"] = "egl"
# private scene dir (parallel training lines must not share /tmp/multicap)
import multicap_eval_mj as M  # noqa: E402

M.OUTDIR = os.path.join("/tmp", f"multicap_video_{os.getpid()}")
os.makedirs(M.OUTDIR, exist_ok=True)
import rc_min_accept as R  # noqa: E402

W, H = 960, 540
FPS = 50
STEP = 0.02


def build_video_writer(path):
    return subprocess.Popen([
        "ffmpeg", "-y", "-loglevel", "error",
        "-f", "rawvideo", "-pix_fmt", "rgb24", "-s", f"{W}x{H}", "-r", str(FPS),
        "-i", "-", "-c:v", "libx264", "-preset", "medium", "-crf", "20",
        "-pix_fmt", "yuv420p", "-movflags", "+faststart", path,
    ], stdin=subprocess.PIPE)


def run_scenario_video(onnx, name, phase2_cmd, phase2_dur, full_course, args, outdir):
    M.ONNX_GLOBAL = onnx
    scene = R.corridor_scene()
    sim = M.StrictMujoco(scene, onnx, order=M.ACTION_ORDER, servo=True)
    sim._place_default()
    sim.data.qpos[0] = 0.0
    sim.data.qvel[:] = 0.0
    mj.mj_forward(sim.model, sim.data)
    sim.reset_history()
    sim.last_action[:] = 0.0
    R.settle(sim)

    out_mp4 = os.path.join(outdir, f"{name}.mp4")
    ff = build_video_writer(out_mp4)
    # the MJCF default offscreen framebuffer is 640x480; enlarge before Renderer
    sim.model.vis.global_.offwidth = max(int(W), 1280)
    sim.model.vis.global_.offheight = max(int(H), 720)
    renderer = mj.Renderer(sim.model, H, W)
    cam = mj.MjvCamera()
    cam.type = mj.mjtCamera.mjCAMERA_FREE
    cam.azimuth = 135.0
    cam.elevation = -18.0
    cam.distance = 3.4

    font = ImageFont.load_default()
    frame_count = 0
    pass_flag = False
    fall = False
    fall_run = 0
    plat_hold = 0.0
    best_plat = 0.0
    gnd_hold = 0.0
    best_gnd = 0.0
    t = 0.0
    phase = "climb"
    tilt_max = 0.0
    p2 = {"vy": [], "yaw0": None, "yaw1": None, "t0": None, "t1": None, "x0": None, "x1": None}
    state = {"text": ""}

    def control(cmd):
        yaw = M.yaw_of(sim.data.qpos)
        c = list(cmd)
        if phase == "climb" or (c[2] == 0.0 and phase == "phase2"):
            c[2] = float(np.clip(-1.0 * yaw, -0.6, 0.6))
        obs = sim.build_obs(tuple(c))
        a, _, _ = sim.act(obs, tuple(c))
        sim.apply(a)
        sim.step(4)

    def capture(extra=""):
        nonlocal frame_count
        cam.lookat[:] = [float(sim.data.qpos[0]) + 0.9,
                         float(np.clip(sim.data.qpos[1], -0.3, 0.3)),
                         float(np.clip(sim.data.qpos[2] * 0.55 + 0.25, 0.35, 0.95))]
        renderer.update_scene(sim.data, camera=cam)
        img = Image.fromarray(renderer.render())
        d = ImageDraw.Draw(img)
        lines = [
            f"{name}  [{phase}]  t={t:5.2f}s",
            f"cmd=({cmd_now[0]:+.2f},{cmd_now[1]:+.2f},{cmd_now[2]:+.2f})  "
            f"vx={float(sim.data.qvel[0]):+.2f} vy={float(sim.data.qvel[1]):+.2f}",
            f"x={float(sim.data.qpos[0]):5.2f}  z={float(sim.data.qpos[2]):5.2f}  "
            f"tilt={sim.tilt_deg():4.1f}deg",
            extra,
        ]
        for i, ln in enumerate(lines):
            d.text((10, 8 + 16 * i), ln, fill=(255, 255, 255), font=font)
        if fall:
            d.text((10, H - 24), "FALL", fill=(255, 80, 80), font=font)
        ff.stdin.write(img.tobytes())
        frame_count += 1

    cmd_now = (0.0, 0.0, 0.0)

    # phase 1: climb
    for _ in range(int(args.climb_budget / STEP)):
        cmd_now = (args.climb_vx, 0.0, 0.0)
        control(cmd_now)
        t += STEP
        tilt = sim.tilt_deg()
        tilt_max = max(tilt_max, tilt)
        rz = float(sim.data.qpos[2])
        rx = float(sim.data.qpos[0])
        if rz > R.PLATFORM_Z and rx > 1.9:
            plat_hold += STEP
            best_plat = max(best_plat, plat_hold)
        else:
            plat_hold = 0.0
        if tilt > 60.0:
            fall_run += 1
            if fall_run >= 5:
                fall = True
        else:
            fall_run = 0
        capture()
        if best_plat >= 0.5 and rx > R.PLATFORM_X:
            break
        if fall:
            break
    climb_ok = bool(best_plat >= 0.5 and not fall)

    # phase 2
    if phase2_cmd is not None and climb_ok and not full_course:
        phase = "phase2"
        if args.phase2_scale != 1.0:
            phase2_cmd = tuple(float(c) * args.phase2_scale for c in phase2_cmd)
        p2["yaw0"] = M.yaw_of(sim.data.qpos)
        p2["x0"] = float(sim.data.qpos[0])
        t_p2_start = t
        for _ in range(int(phase2_dur / STEP)):
            cmd_now = tuple(phase2_cmd)
            control(cmd_now)
            t += STEP
            tilt = sim.tilt_deg()
            tilt_max = max(tilt_max, tilt)
            p2["vy"].append(float(sim.data.qvel[1]))
            if tilt > 60.0:
                fall_run += 1
                if fall_run >= 5:
                    fall = True
            else:
                fall_run = 0
            capture()
            if fall:
                break
        p2["yaw1"] = M.yaw_of(sim.data.qpos)
        p2["x1"] = float(sim.data.qpos[0])

    # full course
    if full_course and climb_ok and not fall:
        phase = "full"
        for _ in range(int(args.full_budget / STEP)):
            cmd_now = (args.full_vx, 0.0, 0.0)
            control(cmd_now)
            t += STEP
            tilt = sim.tilt_deg()
            tilt_max = max(tilt_max, tilt)
            rz = float(sim.data.qpos[2])
            rx = float(sim.data.qpos[0])
            if rz < 0.55 and rx > R.GROUND_EXIT_X:
                gnd_hold += STEP
                best_gnd = max(best_gnd, gnd_hold)
            else:
                gnd_hold = 0.0
            if tilt > 60.0:
                fall_run += 1
                if fall_run >= 5:
                    fall = True
            else:
                fall_run = 0
            capture()
            if best_gnd >= 0.5 or fall:
                break

    # final state / pass
    if full_course:
        pass_flag = bool(climb_ok and best_gnd >= 0.5 and not fall)
    elif phase2_cmd is None:
        pass_flag = climb_ok
    else:
        p2_ok = not fall
        if phase2_cmd is not None and phase2_cmd[2] != 0.0:
            yr = (p2["yaw1"] - p2["yaw0"]) / max(1e-6, t - t_p2_start)
            p2_ok = p2_ok and abs(yr - phase2_cmd[2]) <= 0.25
        elif phase2_cmd is not None and abs(phase2_cmd[1]) > 1e-6:
            mvy = float(np.mean(p2["vy"])) if p2["vy"] else 0.0
            p2_ok = p2_ok and abs(mvy - phase2_cmd[1]) <= 0.15
        else:
            dx = (p2["x1"] - p2["x0"]) if p2["x1"] is not None else 0.0
            p2_ok = p2_ok and (abs(dx) >= 0.2 * args.phase2_scale if phase2_cmd[0] != 0.0 else True)
        pass_flag = bool(climb_ok and p2_ok)

    # tail: 1 s hold + final overlay
    for _ in range(25):
        cmd_now = (0.0, 0.0, 0.0)
        control(cmd_now)
        capture(extra="PASS" if pass_flag else "FAIL")
    renderer.close()
    ff.stdin.close()
    ff.wait()

    return {
        "scenario": name, "video": os.path.abspath(out_mp4),
        "pass": pass_flag, "climb_ok": climb_ok, "fall": bool(fall),
        "tilt_max": round(tilt_max, 1), "duration_s": round(t, 2),
        "x_end": round(float(sim.data.qpos[0]), 2), "z_end": round(float(sim.data.qpos[2]), 3),
        "frames": frame_count,
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--onnx", required=True)
    ap.add_argument("--outdir", required=True)
    ap.add_argument("--climb-vx", type=float, default=0.25)
    ap.add_argument("--full-vx", type=float, default=0.25)
    ap.add_argument("--climb-budget", type=float, default=60.0)
    ap.add_argument("--full-budget", type=float, default=90.0)
    ap.add_argument("--phase2-scale", type=float, default=0.6)
    ap.add_argument("--scenario", nargs="*", default=None)
    args = ap.parse_args()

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
    if args.scenario:
        cases = [c for c in cases if c[0] in set(args.scenario)]
    os.makedirs(args.outdir, exist_ok=True)
    summary = []
    for name, cmd, dur, full in cases:
        print(f"=== video {name}", flush=True)
        r = run_scenario_video(args.onnx, name, cmd, dur, full, args, args.outdir)
        print(json.dumps(r), flush=True)
        summary.append(r)
    out = os.path.join(args.outdir, "VIDEOS_SUMMARY.json")
    with open(out, "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)
    print("WROTE", out)


if __name__ == "__main__":
    main()

