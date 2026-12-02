"""Real measured staircase as an Isaac Lab sub-terrain (2026-12-01).

Geometry copied from the user-provided MuJoCo package
`real_course_stairs_mujoco/real_course.xml` (RPO Parkour measurement):
  flat approach 1.0 m -> 4 steps (tops 0.17 / 0.32 / 0.47 / 0.60 m, i.e. rises
  0.17/0.15/0.15/0.13, tread 0.30) -> platform 0.40 m at 0.60 m
  -> 3.00 m ramp down to the ground.

The terrain function scales all heights by
    scale = height_scale_min + (height_scale_max - height_scale_min) * difficulty
so the curriculum starts at 50% height (0.085 / 0.075 / 0.075 / 0.065 m rises)
and reaches the real 17 cm by the last row.

Registered under the sub-terrain key "stairs_up" in the env's MERGE_TERRAINS so
the existing stair reward bookkeeping (col_is_u) applies unchanged.
"""
import numpy as np
import trimesh

from isaaclab.terrains.sub_terrain_cfg import SubTerrainBaseCfg
from isaaclab.utils import configclass


def real_course_terrain(difficulty, cfg):
    w, l = cfg.size
    scale = float(cfg.height_scale_min) + (
        float(cfg.height_scale_max) - float(cfg.height_scale_min)) * float(difficulty)
    tread = float(cfg.tread)
    platform = float(cfg.platform)
    ramp_len = float(cfg.ramp_len)
    approach = float(cfg.approach)
    rises = [float(h) * scale for h in cfg.step_rises]

    meshes = []
    ground = trimesh.creation.box((w, l, 0.2))
    ground.apply_translation((w / 2.0, l / 2.0, -0.1))
    meshes.append(ground)

    x = w / 2.0 + approach
    h = 0.0
    for rise in rises:
        h += rise
        box = trimesh.creation.box((tread, l, h))
        box.apply_translation((x + tread / 2.0, l / 2.0, h / 2.0))
        meshes.append(box)
        x += tread
    box = trimesh.creation.box((platform, l, h))
    box.apply_translation((x + platform / 2.0, l / 2.0, h / 2.0))
    meshes.append(box)
    x += platform

    # solid ramp: top face slopes from (x, h) down to (x+ramp_len, 0)
    verts = np.array([
        [x, -l / 2.0, h], [x, l / 2.0, h],
        [x + ramp_len, l / 2.0, 0.0], [x + ramp_len, -l / 2.0, 0.0],
        [x, -l / 2.0, 0.0], [x, l / 2.0, 0.0],
        [x + ramp_len, l / 2.0, 0.0], [x + ramp_len, -l / 2.0, 0.0],
    ], dtype=np.float64)
    faces = np.array([
        [0, 1, 2], [0, 2, 3],          # sloped top
        [4, 6, 5], [4, 7, 6],          # bottom
        [0, 3, 7], [0, 7, 4],          # -y side
        [1, 5, 6], [1, 6, 2],          # +y side
        [0, 4, 5], [0, 5, 1],          # back face
    ], dtype=np.int64)
    ramp = trimesh.Trimesh(vertices=verts, faces=faces, process=False)
    meshes.append(ramp)

    # ---- training-time corridor walls (2026-12-01) ------------------------
    # The canonical real course is only 1.2 m wide but the surrounding ground is
    # open; without walls the policy learns to BYPASS the staircase laterally
    # (diagnosed with mjeval/course_diff_diag.py: real course no-walls x_end 7.7 m
    # with max |y| 1.74 m and root z 0.47 = never climbed; corridor x_end 1.04).
    # Add the same invisible corridor constraint used by the acceptance script
    # (inner faces at +-corridor_half_width) so training forces the centered
    # staircase approach that the acceptance measures.
    if bool(getattr(cfg, "corridor_walls", True)):
        half = float(getattr(cfg, "corridor_half_width", 0.65))
        wall_t = 0.04
        wall_h = float(h) + 0.80
        x0 = w / 2.0 + max(0.0, approach - 0.50)
        x1 = x
        for side in (-1.0, 1.0):
            wall = trimesh.creation.box((x1 - x0, wall_t, wall_h))
            wall.apply_translation(
                ((x0 + x1) / 2.0,
                 l / 2.0 + side * (half + wall_t / 2.0),
                 wall_h / 2.0))
            meshes.append(wall)
    return meshes, np.array([w / 2.0, l / 2.0, 0.0])


@configclass
class RealCourseTerrainCfg(SubTerrainBaseCfg):
    function = "real_course_terrain_lib:real_course_terrain"
    approach: float = 1.0
    tread: float = 0.30
    step_rises: tuple = (0.17, 0.15, 0.15, 0.13)
    platform: float = 0.40
    ramp_len: float = 3.0
    height_scale_min: float = 0.5
    height_scale_max: float = 1.0
    # corridor constraint matching the acceptance scene (inner faces at +-0.65 m)
    corridor_walls: bool = True
    corridor_half_width: float = 0.65
