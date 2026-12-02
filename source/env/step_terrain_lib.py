"""Library for the single-step terrain (importable by ResolvableString)."""
import numpy as np
import trimesh

from isaaclab.terrains.sub_terrain_cfg import SubTerrainBaseCfg
from isaaclab.utils import configclass

STEP_X = 1.3


def step_terrain(difficulty, cfg):
    """Flat approach, then `num_steps` risers; height may vary with difficulty."""
    w, l = cfg.size
    if getattr(cfg, "step_height_max", 0.0) > 0.0:
        h = cfg.step_height_min + difficulty * (cfg.step_height_max - cfg.step_height_min)
    else:
        h = float(cfg.step_height)
    n = int(cfg.num_steps)
    sw = float(cfg.step_width)
    if cfg.surface_mesh:
        # Each tread and riser is exposed once. Avoid the overlapping solid
        # boxes and buried triangles of the original generator.
        vertices, faces = [], []

        def quad(points):
            i = len(vertices)
            vertices.extend(points)
            faces.extend(((i, i + 1, i + 2), (i, i + 2, i + 3)))

        edges = [0.0] + [w * 0.5 + STEP_X + k * sw for k in range(n)]
        edges = [edge for edge in edges if edge < w] + [w]
        for k, (left, right) in enumerate(zip(edges[:-1], edges[1:])):
            z = k * h
            quad(((left, 0, z), (right, 0, z), (right, l, z), (left, l, z)))
            if k and h:
                low = z - h
                quad(((left, 0, low), (left, 0, z), (left, l, z), (left, l, low)))
        mesh = trimesh.Trimesh(vertices=vertices, faces=faces)
        return [mesh], np.array([w / 2, l / 2, 0.0])
    meshes = []
    ground = trimesh.creation.box((w, l, 0.2))
    ground.apply_translation((w / 2, l / 2, -0.1))
    meshes.append(ground)
    if h == 0.0:
        return meshes, np.array([w / 2, l / 2, 0.0])
    for k in range(1, n + 1):
        # terrain must span 0..w; generator centres it by -w/2, so to put the
        # first riser at +STEP_X after centring, start the boxes at w/2 + STEP_X.
        x0 = w * 0.5 + STEP_X + (k - 1) * sw
        if x0 >= w:
            break
        upper = trimesh.creation.box((w - x0, l, k * h))
        upper.apply_translation(((x0 + w) / 2, l / 2, k * h / 2))
        meshes.append(upper)
    return meshes, np.array([w / 2, l / 2, 0.0])


@configclass
class StepCfg(SubTerrainBaseCfg):
    function = "step_terrain_lib:step_terrain"
    step_height: float = 0.05
    step_height_min: float = 0.02
    step_height_max: float = 0.0
    step_width: float = 0.295
    num_steps: int = 1
    surface_mesh: bool = False
