"""Strict port of upstream HIMLoco-for-Go2W to AS2-W on Isaac Lab.

Contract: contract.py (every value cited to upstream file:line).
Not reused from the previous AS2-W line: 408/360/348 obs, wheel feed-forward,
5 Hz filter, fixture handoff, custom cost terms, terrain channels.

Faithful quirks kept on purpose (see REPLICATED_QUIRKS below):
  Q1 the wheel column of dof_vel is zeroed by the dof_vel reward term, so the
     FIRST substep of the next policy step computes wheel damping with dq=0;
  Q2 dof_pos wheels are zeroed in the observation path;
  Q3 action clip is +/-100 on the raw action, then the TARGET is what the PD sees;
  Q4 reward scales are multiplied by dt.

COPY for the flat-multi-command line (2026-11-30).  Deviations vs
`strict_env_wheel_feedback.py` (nothing else is changed):
  E1 FLAT_MULTICMD_TERRAINS: HIMLoco 5-class skeleton at 0.75 scale +
     gravel/gravel_slope/sand/grass at 0.25 (see the block below).
  E2 extra DR, each independently switchable so it can be smoke-tested alone:
     dr_restitution / dr_other_mass / dr_joint_params / dr_reset_joint_vel.
The deployment contract is untouched (16 actions / 57 obs / 50 Hz / action
scales / hip sign +1 are still exactly contract.py).
"""
import math
import os

import numpy as np
import torch

import isaaclab.sim as sim
from isaaclab.actuators import ImplicitActuatorCfg
from isaaclab.assets import ArticulationCfg
from isaaclab.envs import DirectRLEnv, DirectRLEnvCfg
from isaaclab.scene import InteractiveSceneCfg
from isaaclab.sensors import ContactSensorCfg, RayCasterCfg, patterns
from isaaclab.terrains import (
    HfDiscreteObstaclesTerrainCfg,
    HfInvertedPyramidSlopedTerrainCfg,
    HfPyramidSlopedTerrainCfg,
    HfRandomUniformTerrainCfg,
    MeshInvertedPyramidStairsTerrainCfg,
    MeshPyramidStairsTerrainCfg,
    TerrainGeneratorCfg,
    TerrainImporterCfg,
)
from isaaclab.utils import configclass
from isaaclab.utils.math import quat_apply_inverse
from isaaclab_physx.physics import PhysxCfg

try:
    from real_course_terrain_lib import RealCourseTerrainCfg
except Exception:  # terrain lib is optional (smoke runs on machines without it)
    RealCourseTerrainCfg = None

import contract as C

REPLICATED_QUIRKS = ("Q1_first_substep_wheel_dq_zero", "Q2_wheel_dof_pos_zero_in_obs",
                     "Q3_clip_raw_action_not_target", "Q4_reward_times_dt")

# d17n (2026-12-01, user): constrain the stair gait to the FACTORY posture band.
# Source (authoritative): 06-分析与根因/官方运控步态分析-20261130/官方楼梯步态基准-AGENT必读.md
# Factory stair window = log_ori/20261130-193050 t 5-50 s (500 Hz). The values
# below are the p5-p95 bands of that window, in URDF leg order FL,FR,RL,RR.
OFFICIAL_STAIR_BANDS = {
    "hip":   {"FL": (-0.340, -0.037), "FR": (0.008, 0.355),
              "RL": (-0.351, -0.106), "RR": (0.115, 0.379)},
    "thigh": {"FL": (0.271, 1.139), "FR": (0.203, 1.147),
              "RL": (0.442, 1.299), "RR": (0.442, 1.472)},
    "calf":  {"FL": (-2.033, -1.143), "FR": (-2.080, -1.156),
              "RL": (-1.892, -1.149), "RR": (-1.897, -1.171)},
}
# URDF leg-joint slots (FL h,t,c | FR h,t,c | RL h,t,c | RR h,t,c)
_OFFICIAL_BAND_IDX = [0, 1, 2, 4, 5, 6, 8, 9, 10, 12, 13, 14]
_URDF_CALF_IDX = [2, 6, 10, 14]


# Upstream HIMLoco-for-Go2W terrain (go2w_config.py:45-51 + utils/terrain.py):
#   trimesh, 8x8 m sub-terrains, 10 rows (difficulty) x 20 cols (type),
#   proportions [0.1, 0.1, 0.35, 0.2, 0.25] =
#       smooth slope (half up / half down) / rough slope / stairs up / stairs down / discrete
#   horizontal 0.1 m, vertical 0.005 m, border 25 m, slope threshold 0.75,
#   terrain friction 0.8/0.8.
STRICT_TERRAINS = TerrainGeneratorCfg(
    seed=None,
    curriculum=True,
    size=(8.0, 8.0),
    border_width=25.0,
    num_rows=10,
    num_cols=20,
    # Upstream uses 0.1 m. 0.2 m is a speed deviation (faces /4) for the fast run;
    # see contract.DEVIATIONS d9_terrain.
    horizontal_scale=0.2,
    vertical_scale=0.005,
    slope_threshold=0.75,
    use_cache=False,
    difficulty_range=(0.0, 1.0),
    sub_terrains={
        # smooth slope: upstream splits the 0.1 band into +slope / -slope
        "smooth_slope": HfPyramidSlopedTerrainCfg(
            proportion=0.05, slope_range=(0.0, 0.4), platform_width=3.0),
        "smooth_slope_inv": HfInvertedPyramidSlopedTerrainCfg(
            proportion=0.05, slope_range=(0.0, 0.4), platform_width=3.0),
        # rough slope: upstream = slope + uniform noise.  The Isaac Lab generator has
        # no combined primitive, so this is the noise component only (see DEVIATIONS).
        "rough_slope": HfRandomUniformTerrainCfg(
            proportion=0.1, noise_range=(0.01, 0.08), noise_step=0.005, downsampled_scale=0.2),
        # stairs: upstream step_height = +-(0.05 + 0.18*d), width 0.30, platform 3 m.
        # inverted = center platform low -> walking outward goes UP.
        "stairs_up": MeshInvertedPyramidStairsTerrainCfg(
            proportion=0.35, step_height_range=(0.05, 0.23), step_width=0.3,
            platform_width=3.0, holes=False),
        "stairs_down": MeshPyramidStairsTerrainCfg(
            proportion=0.2, step_height_range=(0.05, 0.23), step_width=0.3,
            platform_width=3.0, holes=False),
        # discrete: upstream 20 random rectangles 1-2 m, height 0.05 + 0.20*d, platform 3 m
        "discrete": HfDiscreteObstaclesTerrainCfg(
            proportion=0.25, obstacle_height_range=(0.05, 0.25),
            obstacle_width_range=(1.0, 2.0), num_obstacles=20, platform_width=3.0),
    },
)


NONSTAIR_TERRAINS = TerrainGeneratorCfg(
    seed=None,
    curriculum=True,
    size=(8.0, 8.0),
    border_width=25.0,
    num_rows=10,
    num_cols=20,
    horizontal_scale=0.2,
    vertical_scale=0.005,
    slope_threshold=0.75,
    use_cache=False,
    difficulty_range=(0.0, 1.0),
    sub_terrains={
        "smooth_slope": HfPyramidSlopedTerrainCfg(
            proportion=0.2, slope_range=(0.0, 0.4), platform_width=3.0),
        "smooth_slope_inv": HfInvertedPyramidSlopedTerrainCfg(
            proportion=0.2, slope_range=(0.0, 0.4), platform_width=3.0),
        "rough_slope": HfRandomUniformTerrainCfg(
            proportion=0.2, noise_range=(0.01, 0.08), noise_step=0.005, downsampled_scale=0.2),
        "discrete": HfDiscreteObstaclesTerrainCfg(
            proportion=0.4, obstacle_height_range=(0.05, 0.25),
            obstacle_width_range=(1.0, 2.0), num_obstacles=20, platform_width=3.0),
    },
)


SURFACE_TERRAINS = TerrainGeneratorCfg(
    seed=None,
    curriculum=True,
    size=(8.0, 8.0),
    border_width=25.0,
    num_rows=10,
    num_cols=20,
    horizontal_scale=0.2,
    vertical_scale=0.005,
    slope_threshold=0.75,
    use_cache=False,
    difficulty_range=(0.0, 1.0),
    sub_terrains={
        # sand: fine, shallow unevenness (soft surface proxy)
        "sand": HfRandomUniformTerrainCfg(
            proportion=0.20, noise_range=(0.005, 0.020), noise_step=0.005,
            downsampled_scale=0.2),
        # sand slope: smooth slope proxy (no slope+noise primitive)
        "sand_slope": HfPyramidSlopedTerrainCfg(
            proportion=0.20, slope_range=(0.0, 0.25), platform_width=3.0),
        # grass: slightly coarser, shallow unevenness
        "grass": HfRandomUniformTerrainCfg(
            proportion=0.15, noise_range=(0.010, 0.030), noise_step=0.005,
            downsampled_scale=0.2),
        "grass_slope": HfPyramidSlopedTerrainCfg(
            proportion=0.15, slope_range=(0.0, 0.30), platform_width=3.0),
        # gravel: coarse, higher-frequency bumps
        "gravel": HfRandomUniformTerrainCfg(
            proportion=0.15, noise_range=(0.010, 0.050), noise_step=0.005,
            downsampled_scale=0.2),
        "gravel_slope": HfPyramidSlopedTerrainCfg(
            proportion=0.15, slope_range=(0.0, 0.30), platform_width=3.0),
    },
)


# =============================================================================
# FLAT_MULTICMD_TERRAINS -- flat multi-command line (2026-11-30)
# =============================================================================
# Baseline: HIMLoco-for-Go2W go2w_config.py:45-51 -- the five-class skeleton
#   smooth slope (+/-) / rough slope / stairs up / stairs down / discrete
#   with proportions 0.1 / 0.1 / 0.35 / 0.2 / 0.25 (== STRICT_TERRAINS above).
# Added for this line: gravel / gravel_slope / sand / grass from SURFACE_TERRAINS,
#   so the policy also sees the "gravel & rough" surfaces the lead asked for.
# Proportions: the HIMLoco skeleton is scaled by 0.75 (which keeps its relative
#   weighting: stairs_up 3.5x, discrete 2.5x, slopes 1x), the four surfaces take
#   the remaining 0.25.  Sum = 0.75 + 0.25 = 1.0.
# Deviations from HIMLoco (recorded, NOT claimed identical):
#   * 25% of tiles are sand/grass/gravel surfaces HIMLoco does not have;
#   * rough_slope is noise-only (IsaacLab has no slope+noise primitive);
#   * discrete uses IsaacLab's heightfield RNG, not IsaacGym's exact RNG.
# The generator parameters are UNCHANGED from STRICT_TERRAINS except
# horizontal_scale: this line uses 0.1 m (== HIMLoco upstream, lead decision
# 2026-11-30 23:09; the stair line's 0.2 m is the speed deviation).
# FLATMC_HSCALE env var exists only for the lead-mandated >12 s/iter A/B.
FLATMC_HSCALE = float(os.environ.get("FLATMC_HSCALE", "0.1"))
FLAT_MULTICMD_TERRAINS = TerrainGeneratorCfg(
    seed=None,
    curriculum=True,
    size=(8.0, 8.0),
    border_width=25.0,
    num_rows=10,
    num_cols=20,
    horizontal_scale=FLATMC_HSCALE,
    vertical_scale=0.005,
    slope_threshold=0.75,
    use_cache=False,
    difficulty_range=(0.0, 1.0),
    sub_terrains={
        # --- HIMLoco skeleton, scaled 0.75 -----------------------------------
        "smooth_slope": HfPyramidSlopedTerrainCfg(
            proportion=0.0375, slope_range=(0.0, 0.4), platform_width=3.0),
        "smooth_slope_inv": HfInvertedPyramidSlopedTerrainCfg(
            proportion=0.0375, slope_range=(0.0, 0.4), platform_width=3.0),
        "rough_slope": HfRandomUniformTerrainCfg(
            proportion=0.075, noise_range=(0.01, 0.08), noise_step=0.005, downsampled_scale=0.2),
        "stairs_up": MeshInvertedPyramidStairsTerrainCfg(
            proportion=0.2625, step_height_range=(0.05, 0.23), step_width=0.3,
            platform_width=3.0, holes=False),
        "stairs_down": MeshPyramidStairsTerrainCfg(
            proportion=0.15, step_height_range=(0.05, 0.23), step_width=0.3,
            platform_width=3.0, holes=False),
        "discrete": HfDiscreteObstaclesTerrainCfg(
            proportion=0.1875, obstacle_height_range=(0.05, 0.25),
            obstacle_width_range=(1.0, 2.0), num_obstacles=20, platform_width=3.0),
        # --- gravel / sand / grass surfaces, 0.25 ----------------------------
        "gravel": HfRandomUniformTerrainCfg(
            proportion=0.07, noise_range=(0.010, 0.050), noise_step=0.005,
            downsampled_scale=0.2),
        "gravel_slope": HfPyramidSlopedTerrainCfg(
            proportion=0.06, slope_range=(0.0, 0.30), platform_width=3.0),
        "sand": HfRandomUniformTerrainCfg(
            proportion=0.06, noise_range=(0.005, 0.020), noise_step=0.005,
            downsampled_scale=0.2),
        "grass": HfRandomUniformTerrainCfg(
            proportion=0.06, noise_range=(0.010, 0.030), noise_step=0.005,
            downsampled_scale=0.2),
    },
)


# MERGE_TERRAINS -- single-policy merge line (2026-12-01): the REAL measured
# staircase (4 steps 0.17/0.15/0.15/0.13, tread 0.30, platform 0.40, 3 m ramp)
# is included from the start (45% of columns, registered as key "stairs_up" so the
# existing stair rewards apply), together with the HIMLoco surface terrain family.
# Height curriculum: real_course heights scale 0.5 -> 1.0 with difficulty.
MERGE_TERRAINS = TerrainGeneratorCfg(
    seed=None,
    curriculum=True,
    size=(8.0, 8.0),
    border_width=25.0,
    num_rows=10,
    num_cols=20,
    horizontal_scale=FLATMC_HSCALE,
    vertical_scale=0.005,
    slope_threshold=0.75,
    use_cache=False,
    difficulty_range=(0.0, 1.0),
    sub_terrains={
        # 9/20 columns: real measured staircase (ramp-down included in the tile)
        # MERGE_STAIR_MIN: curriculum start of the real-course heights (0.5 = 8.5 cm
        # first riser; 0.3 = ~5 cm for an easier bootstrap A/B, d17g)
        "stairs_up": RealCourseTerrainCfg(
            proportion=0.45,
            height_scale_min=float(os.environ.get("MERGE_STAIR_MIN", "0.5"))),
        # surfaces / obstacles keep the flat multi-command skills alive
        "rough_slope": HfRandomUniformTerrainCfg(
            proportion=0.10, noise_range=(0.01, 0.08), noise_step=0.005, downsampled_scale=0.2),
        "gravel": HfRandomUniformTerrainCfg(
            proportion=0.10, noise_range=(0.010, 0.050), noise_step=0.005,
            downsampled_scale=0.2),
        "gravel_slope": HfPyramidSlopedTerrainCfg(
            proportion=0.05, slope_range=(0.0, 0.30), platform_width=3.0),
        "discrete": HfDiscreteObstaclesTerrainCfg(
            proportion=0.10, obstacle_height_range=(0.05, 0.25),
            obstacle_width_range=(1.0, 2.0), num_obstacles=20, platform_width=3.0),
        "smooth_slope": HfPyramidSlopedTerrainCfg(
            proportion=0.05, slope_range=(0.0, 0.4), platform_width=3.0),
        "smooth_slope_inv": HfInvertedPyramidSlopedTerrainCfg(
            proportion=0.05, slope_range=(0.0, 0.4), platform_width=3.0),
        "sand": HfRandomUniformTerrainCfg(
            proportion=0.05, noise_range=(0.005, 0.020), noise_step=0.005,
            downsampled_scale=0.2),
        "stairs_down": MeshPyramidStairsTerrainCfg(
            proportion=0.05, step_height_range=(0.05, 0.17), step_width=0.3,
            platform_width=3.0, holes=False),
    },
)


ALL_TERRAINS = TerrainGeneratorCfg(
    seed=None,
    curriculum=True,
    size=(8.0, 8.0),
    border_width=25.0,
    num_rows=10,
    num_cols=20,
    horizontal_scale=0.2,
    vertical_scale=0.005,
    slope_threshold=0.75,
    use_cache=False,
    difficulty_range=(0.0, 1.0),
    sub_terrains={
        "smooth_slope": HfPyramidSlopedTerrainCfg(
            proportion=0.08, slope_range=(0.0, 0.4), platform_width=3.0),
        "smooth_slope_inv": HfInvertedPyramidSlopedTerrainCfg(
            proportion=0.08, slope_range=(0.0, 0.4), platform_width=3.0),
        "rough_slope": HfRandomUniformTerrainCfg(
            proportion=0.08, noise_range=(0.01, 0.08), noise_step=0.005, downsampled_scale=0.2),
        "sand": HfRandomUniformTerrainCfg(
            proportion=0.08, noise_range=(0.005, 0.020), noise_step=0.005, downsampled_scale=0.2),
        "sand_slope": HfPyramidSlopedTerrainCfg(
            proportion=0.08, slope_range=(0.0, 0.25), platform_width=3.0),
        "grass": HfRandomUniformTerrainCfg(
            proportion=0.08, noise_range=(0.010, 0.030), noise_step=0.005, downsampled_scale=0.2),
        "grass_slope": HfPyramidSlopedTerrainCfg(
            proportion=0.08, slope_range=(0.0, 0.30), platform_width=3.0),
        "gravel": HfRandomUniformTerrainCfg(
            proportion=0.08, noise_range=(0.010, 0.050), noise_step=0.005, downsampled_scale=0.2),
        "gravel_slope": HfPyramidSlopedTerrainCfg(
            proportion=0.08, slope_range=(0.0, 0.30), platform_width=3.0),
        "stairs_up": MeshInvertedPyramidStairsTerrainCfg(
            proportion=0.10, step_height_range=(0.05, 0.23), step_width=0.3,
            platform_width=3.0, holes=False),
        "stairs_down": MeshPyramidStairsTerrainCfg(
            proportion=0.06, step_height_range=(0.05, 0.23), step_width=0.3,
            platform_width=3.0, holes=False),
        "discrete": HfDiscreteObstaclesTerrainCfg(
            proportion=0.12, obstacle_height_range=(0.05, 0.25),
            obstacle_width_range=(1.0, 2.0), num_obstacles=20, platform_width=3.0),
    },
)


def tensor(value):
    return value.torch if hasattr(value, "torch") else value


@configclass
class StrictSceneCfg(InteractiveSceneCfg):
    robot: ArticulationCfg | None = None
    terrain: TerrainImporterCfg | None = None
    contacts: ContactSensorCfg | None = None
    height_scanner: RayCasterCfg | None = None


@configclass
class StrictCfg(DirectRLEnvCfg):
    decimation = C.DECIMATION
    episode_length_s = C.EPISODE_S
    action_space = C.NUM_ACTIONS
    observation_space = C.OBS_DIM
    state_space = C.PRIV_DIM

    add_noise: bool = False
    randomize: bool = False
    contact_friction_range: tuple[float, float] | None = None
    push: bool = False
    scan_every: int = 1          # height scan every N policy steps (critic-only obs)
    step_tread: float = 0.45
    riser_practice: bool = False
    # d17f (merge-v7): generalise the riser-practice clearance credit to non
    # single-step terrains (e.g. the real measured staircase, first riser at
    # relative x=practice_x0, tread=practice_tread, riser height=practice_height).
    practice_x0: float = 1.3
    practice_tread: float = 0.295
    practice_height: float = 0.20
    paired_riser_practice: bool = False
    flight_practice: bool = False
    practice_reset_only: bool = False
    forward_stair_commands: bool = False
    # d17e (2026-12-01 merge-v4): fraction of envs that receive straight-forward
    # commands only (vy=0, heading=0, vx in [0.20, 0.50]) while the rest get the
    # full multi-direction command distribution. Used to fine-tune a stair-capable
    # policy into multi-direction stairs without losing the climb skill.
    cmd_mix_forward: float = 0.0
    # d17h: lateral-only / yaw-only command mixes (stair multi-direction
    # curriculum: force side-step / turn attempts while 50% forward envs keep the
    # climb skill). Disjoint with cmd_mix_forward.
    cmd_mix_lateral: float = 0.0
    cmd_mix_yaw: float = 0.0
    qualify_flight_speed: bool = False
    flight_riser_peak_cost: float = 0.0
    flight_lift_landing_scale: float = 0.0
    flight_full_height_landing: bool = False
    flight_balanced_lift_scale: float = 0.0
    flight_check_leg_retraction: bool = False
    flight_landing_dwell_bonus: float = 0.0
    max_wheel_surface_speed_mps: float = 0.0
    leg_action_alpha: float = 1.0
    native_wheel_servo: bool = False
    tile_timeout: bool = False
    stair_wheel_brake: float = 0.0
    wheel_saturation_scale: float = 0.0
    stair_overspeed_scale: float = 0.0
    stair_peak_speed_cost: float = 0.0
    stair_transfer_speed_cost: float = 0.0
    stair_loaded_wheel_drive_cost: float = 0.0
    stair_overspeed_burst_cost: float = 0.0
    stair_top_approach_speed_cost: float = 0.0
    stair_speed_gate: float = 0.0
    stair_top_support_scale: float = 0.0
    stair_top_hold_bonus: float = 0.0
    qualify_top_hold: bool = False
    step_rewards: bool = False   # v2: feet_air_time / feet_height_air / feet_gait
    stair_rewards: bool = False  # v3: supported_stair_progress / stair_stall / wheel_contact_loss
    no_stairs: bool = False      # train non-stair terrain (slopes/rough/discrete) only
    surfaces: bool = False       # sand / sand slope / grass / grass slope / gravel / gravel slope
    fixed_level: int = -1        # >=0: pin all terrain to this level (no curriculum)
    all_terrain: bool = False    # slopes/rough/discrete + stairs + sand/grass/gravel
    # ---- flat multi-command terrain + extra DR (new env copy, 2026-11-30) ----
    # HIMLoco 5-class skeleton + gravel/gravel_slope/sand/grass (see FLAT_MULTICMD_TERRAINS)
    flat_multicmd_terrain: bool = False
    # merge line (2026-12-01): real measured staircase (45% columns) + HIMLoco
    # surface family, single-policy training for flat + stairs + composition.
    merge_terrain: bool = False
    # Every extra DR item is independently switchable so it can be smoke-tested
    # on its own before being enabled together ("one variable at a time").
    dr_restitution: bool = False          # restitution channel of the body material
    dr_other_mass: bool = False           # non-base rigid-body mass scale
    dr_joint_params: bool = False         # joint friction + armature
    dr_reset_joint_vel: bool = False      # joint velocity jitter on reset
    # Upstream HIMLoco re-samples friction on EVERY reset
    # (legged_robot.py:400-413 refresh_actor_rigid_shape_props, called from
    # _reset_idx:207). The strict env only sampled once at startup, which is the
    # one genuine HIMLoco DR gap; this flag restores the per-reset behaviour.
    dr_friction_resample: bool = False
    dr_restitution_range: tuple = (0.0, 0.15)
    dr_other_mass_range: tuple = (0.7, 1.3)
    dr_joint_friction_range: tuple = (0.0, 0.1)
    dr_armature_range: tuple = (0.0, 0.02)
    dr_reset_joint_vel_range: float = 0.5
    single_step: bool = False    # one 5 cm riser per tile, for U A/B
    single_step_height: float = 0.05
    single_step_min: float = 0.02
    single_step_max: float = 0.05
    single_step_n: int = 1
    deterministic: bool = False  # no action delay / reset jitter / root velocity
    stair_progress_scale: float = 0.5
    stair_stall_scale: float = -0.5
    stair_contact_scale: float = -0.2
    # d17i (2026-12-01): enforce the official stair gait PROCESS on stairs:
    # stair progress is only paid while the load pattern is compliant (>=3 wheels
    # loaded, or exactly 2 loaded that are a diagonal pair = "对边脚"); plus a
    # per-step bonus for compliant stair steps and a penalty for non-compliant
    # (same-axle / <=1 support / flight) stair motion.
    stair_process_gate: bool = False
    stair_process_good_scale: float = 2.0
    stair_process_bad_scale: float = -2.0
    # d17l (2026-12-01): partial credit under the process gate. Full gating
    # (1.0) pays stair progress ONLY on compliant support; at hard stair heights
    # the policy then learns to stop before the riser ("no progress = no risk").
    # 0.0 = STRICT gate (only compliant support pays stair progress; this is the
    # historical behaviour of --stair-process-gate); 0.5 = half credit for
    # non-compliant steps; 1.0 = gate effectively OFF.
    stair_process_partial: float = 0.0
    # d17j (2026-12-01, user): official stair gait is a HIGH posture (body held
    # near the factory stand height, legs extended, pitch used to shift the CoM).
    # Our policies were observed climbing at ~0.21-0.26 m above the step surface
    # (RESET_Z = 0.456) -> very crouched. Penalise the height deficit on stairs:
    #   penalty = -stair_posture_scale * clamp(target - h_rel, 0)^2
    # where h_rel = root_z - mean(loaded wheel surface height).
    stair_posture_target: float = 0.42
    # NOTE: default OFF (0.0) -- every experiment must opt in explicitly, otherwise
    # a "single-variable" run silently gets extra penalties (this contaminated
    # merge-v22 on 2026-12-01: posture 6.0 + leg_default 0.5 were auto-enabled).
    stair_posture_scale: float = 0.0
    # d17m (2026-12-01, user hard requirement): ON STAIRS the hip joints must move
    # in the SAME direction as the factory controller: FL/RL negative, FR/RR
    # positive (official stair means -0.177/+0.173/-0.171/+0.188, p5-p95 within
    # +-0.34..0.38). Our climb policies flip FL positive / FR negative (legs
    # splayed) while crouching; this hinge penalty forbids that sign flip.
    # penalty = scale * sum_legs( relu(0.02 - s*q) + relu(s*q - 0.40) )^2 on stairs
    # with s = -1 for FL/RL and +1 for FR/RR.
    stair_hip_band_scale: float = 0.0
    stair_hip_band_lo: float = 0.02
    stair_hip_band_hi: float = 0.40
    # d17n (2026-12-01, user: "应用官方楼梯姿态带（hip/thigh/calf）+ 抑制深蹲 +
    # 保持轮滚动 + 降步频 做约束"). All four levers are hinge/soft penalties that
    # ONLY act on stairs with a forward command (flat behaviour untouched):
    #   1) leg band: hinge violation of the factory p5-p95 band for all 12 leg
    #      joints (hip weighted stair_leg_band_hip_w x higher);
    #   2) deep squat: penalty for calf < calf_floor (factory mean -1.45, our
    #      climbers reach -2.3) and for root height above the loaded-wheel
    #      surface < root_floor (factory ~0.39 m, our climbers ~0.25 m);
    #   3) wheel roll: slip = |wheel_surface_speed - body_fwd_speed| plus a
    #      "stalled wheel" term -> keep the wheels rolling (factory 6-11 rad/s);
    #   4) step frequency: penalise lift cycles shorter than step_freq_min_s
    #      (factory front 0.43-0.45 s / rear 0.52-0.57 s; ours 0.22-0.27 s).
    stair_leg_band_scale: float = 0.0
    stair_leg_band_hip_w: float = 3.0
    stair_deep_squat_scale: float = 0.0
    stair_deep_squat_calf_floor: float = -1.90
    stair_deep_squat_root_floor: float = 0.34
    stair_wheel_roll_scale: float = 0.0
    stair_step_freq_scale: float = 0.0
    stair_step_freq_min_s: float = 0.35
    # d17o (2026-12-01): the MERGE real-course tile contains stairs + platform +
    # a 3 m DOWNHILL RAMP. on_stairs (root raised >0.10) is also true on the ramp,
    # so the d17n penalties were active while descending: the wheel-roll "slip"
    # term pushes the wheels to spin faster when the body outruns them downhill,
    # which caused forward tip-overs at x~4 m (v51 block0: 3/4 climb scenarios
    # fell at tilt 66-78 deg AFTER the platform). Limit the d17n constraint mask
    # to the stair+platform section: root x relative to the tile origin <
    # stair_mask_x_max (0 = no limit / old behaviour).
    stair_mask_x_max: float = 0.0
    # d17q (2026-12-01): per-step caps for the hinge penalties. A single episode
    # with an extreme joint spike produced rew_stair_leg_band = -126.98 while all
    # other iterations were -0.17..-1.01 (v52b 50-75, iter 6): one outlier episode
    # can otherwise poison the advantage/telemetry. Cap keeps the signal bounded.
    stair_leg_band_cap: float = 5.0
    stair_deep_squat_cap: float = 5.0
    # d17r (2026-12-01): lateral-command decoupling. Evidence: with a pure +vy
    # command the policies increasingly translate it into FORWARD motion
    # (v3 base mean_vx +0.04 -> v56 +0.06 -> v58 +0.12) while the lateral
    # amplitude barely moves (+0.02 -> +0.03). Penalise forward velocity when a
    # pure-lateral command is active (|vy|>0.1 and |vx|<0.05).
    lateral_clean_scale: float = 0.0
    # d18a (2026-12-01, user): adopt the official-posture FLAT-line reward design
    # (09-训练与仿真总结 源文档/01_训练流程.md §4.2) inside the HIMLoco stack:
    #   tilt penalty in rad^2 (much stronger than sin^2), roll-only penalty,
    #   upright reward, base-height target 0.45 m (official stand) and a
    #   max-based posture-keep penalty (single joint deviation cannot be averaged
    #   away). These are opt-in and additive to the existing contract rewards.
    official_tilt_scale: float = 0.0
    official_roll_scale: float = 0.0
    official_upright_scale: float = 0.0
    official_posture_max_scale: float = 0.0
    official_base_height_target: float = 0.0   # 0 = use contract default (0.429)
    # d18b (2026-12-01): 09-训练与仿真总结 §4.3 -- the flat line pays +8.0 for a
    # wheel that stays unloaded >0.03 s (air-time, not instantaneous height).
    # Our HIMLoco env only had the negative airborne term, so a high-stance policy
    # next to a riser had no incentive to lift a wheel ("stand still, don't push").
    lift_bonus_scale: float = 0.0
    lift_bonus_min_s: float = 0.03
    lift_bonus_cap_s: float = 0.15
    # d18b: hard floor on the body height above the local terrain (official stair
    # posture keeps root >= 0.34 m above the contact); the 4x hinge-only posture
    # set was found to LOWER the body instead of straightening it.
    stair_root_floor_scale: float = 0.0
    stair_root_floor_h: float = 0.36
    # d18c (2026-12-02): the official climb uses a LARGE nose-up pitch (-13..-32
    # deg). The flat-line 09 rewards penalise tilt/upright globally, which blocks
    # exactly that manoeuvre and caps the riser height (~13 cm). Gate the flat
    # tilt/upright rewards OFF on stairs and use a pitch BAND there instead.
    official_flat_only: bool = False
    stair_pitch_band_scale: float = 0.0
    stair_pitch_lo: float = -0.61   # -35 deg
    stair_pitch_hi: float = 0.35    # +20 deg
    # d18d (2026-12-02): the factory climb actively pitches the nose UP (-13..-32
    # deg) to shift weight and place the front wheels. The pitch BAND only caps
    # extremes; this adds a positive Gaussian reward around -20 deg on stairs.
    stair_nose_up_scale: float = 0.0
    stair_nose_up_target: float = -0.35   # rad, ~-20 deg
    stair_nose_up_sigma: float = 0.25
    # d18e (2026-12-02): imitation-style reference tracking. Track the factory
    # stair cycle (50 Hz joint trajectory extracted from log_ori 193050) with a
    # Gaussian joint-error reward, gated to stairs + forward command.
    stair_ref_track_scale: float = 0.0
    stair_ref_path: str = ""
    stair_ref_sigma: float = 0.35
    # d19 (2026-12-02, user): 70% stair / 30% flat scenario with vx/vy/wz flat
    # commands, factory posture (no deep squat) + the flat-line reward set.
    stair_flat_mix: bool = False
    stair_cmd_min: float = 0.40
    stair_cmd_max: float = 0.55
    flat_reward_scale: float = 1.0
    # d17k (2026-12-01, user): flat walking showed an ASYMMETRIC posture -- one
    # front leg (FL) stayed extended (calf -1.60 vs FR -2.08, thigh 0.45 vs 0.87)
    # and a rear hip abducted (RL -0.32 vs FL/FR/RR ~0): a leg "sticking out".
    # Official flat walk keeps a symmetric default-like leg posture.
    # Penalise the flat-ground deviation of thigh+calf from the default posture
    # (instantaneous L1; only when NOT on stairs, so climbing is unaffected).
    leg_default_scale: float = 0.0
    body_shape_scale: float = 0.0
    cmd_vx_range: tuple | None = None
    clip_min: float = 0.0
    whole_progress: bool = False
    contact_exempt: bool = False
    freeze_commands: bool = False      # eval only: keep the caller's command, no resample/heading
    reset_default_pose: bool = False  # eval only: no q_default*U(0.5,1.5) reset jitter
    # ---- support/gait shaping (2026-11-30, deviation d16) -------------------
    # keep >=3 wheels loaded on stairs and forbid the learned flight/hopping gait:
    #   support3        : +1 when >=3 wheels carry load
    #   airborne        : penalty when <=2 / <=1 wheels carry load (counts twice at <=1)
    #   same_axle_lift  : penalty when FL&FR or RL&RR are both unloaded (front/rear pair hop)
    #   diagonal_gait   : bonus for diagonal support pattern (FL+RR or FR+RL)
    support_rewards: bool = False
    support3_scale: float = 0.0
    airborne_scale: float = 0.0
    same_axle_scale: float = 0.0
    diagonal_scale: float = 0.0
    wheel_load_threshold: float = 5.0
    # d17: only pay the support bonus while the robot actually makes forward progress
    # (prevents the "3-point stepping in place at the riser" local optimum).
    support_gate_speed: float = 0.0
    # d17b (flat-multicmd v3, 2026-11-30): pay the support bonus only while the
    # commanded xy velocity is actually being tracked (|v_xy - cmd_xy| < threshold).
    # v2 used the d17a speed gate, which paid support3 for ANY motion -- on a vy/wz
    # command the policy farmed it by rolling forward on 4 wheels and dropped the
    # command tracking. 0 = off (d17a speed gate), >0 = tracking-error gate.
    support_gate_track: float = 0.0
    # d17d: progress floor for support rewards (0 = off). Support3/same_axle/
    # diagonal are only paid when the projected speed along the command is at
    # least this fraction of the commanded speed (and yaw rate for pure wz).
    support_gate_progress: float = 0.0
    # d17: allow more time to try a step-up before the stuck deadlock termination
    stuck_steps_limit: float = 100.0
    # d18: light penalty for 2-wheel support (official gait mostly lifts one leg;
    # brief front/rear-pair transitions are allowed but should not dominate)
    support2_scale: float = 0.0

    sim = sim.SimulationCfg(
        dt=C.PHYSICS_DT,
        render_interval=C.DECIMATION,
        # 3.6M-face terrain over 4096 envs overflows the default patch buffer
        # ("increase to at least 167862"); 2^20 gives ~6x margin.
        physics=PhysxCfg(
            gpu_found_lost_aggregate_pairs_capacity=2**27,
            gpu_max_rigid_patch_count=2**20,
        ),
        use_newton_actuators=False,
    )
    scene = StrictSceneCfg(num_envs=64, env_spacing=2.5, replicate_physics=True)

    def __post_init__(self):
        lim = {}
        for name in C.URDF_ORDER:
            key = name.split("_")[-1]
            lim[name] = C.EFFORT[key]
        vel = {name: C.VELOCITY[name.split("_")[-1]] for name in C.URDF_ORDER}
        self.scene.robot = ArticulationCfg(
            prim_path="{ENV_REGEX_NS}/Robot",
            spawn=sim.UrdfFileCfg(
                asset_path=C.ASSET_URDF,
                fix_base=False,
                merge_fixed_joints=True,
                usd_dir=C.ASSET_USD_DIR,
                usd_file_name=C.ASSET_USD_NAME,
                joint_drive=None,
                activate_contact_sensors=True,
            ),
            init_state=ArticulationCfg.InitialStateCfg(
                pos=(0.0, 0.0, C.RESET_Z),
                joint_pos={
                    "FL_hip": -C.DEFAULT_HIP_ABS, "FR_hip": C.DEFAULT_HIP_ABS,
                    "RL_hip": -C.DEFAULT_HIP_ABS, "RR_hip": C.DEFAULT_HIP_ABS,
                    ".*_thigh": C.DEFAULT_THIGH, ".*_calf": C.DEFAULT_CALF, ".*_foot": 0.0,
                },
            ),
            actuators={
                "legs": ImplicitActuatorCfg(
                    joint_names_expr=C.LEGS, stiffness=0.0, damping=0.0,
                    effort_limit_sim={n: lim[n] for n in C.LEGS},
                    velocity_limit_sim={n: vel[n] for n in C.LEGS},
                ),
                "wheels": ImplicitActuatorCfg(
                    joint_names_expr=C.WHEELS, stiffness=0.0, damping=0.0,
                    effort_limit_sim={n: lim[n] for n in C.WHEELS},
                    velocity_limit_sim={n: vel[n] for n in C.WHEELS},
                ),
            },
        )
        self.scene.contacts = ContactSensorCfg(
            prim_path="{ENV_REGEX_NS}/Robot/Geometry/.*", track_air_time=True)
        self.scene.terrain = TerrainImporterCfg(
            prim_path="/World/ground",
            terrain_type="generator",
            terrain_generator=(MERGE_TERRAINS if self.merge_terrain else
                               FLAT_MULTICMD_TERRAINS if self.flat_multicmd_terrain else
                               ALL_TERRAINS if self.all_terrain else
                               SURFACE_TERRAINS if self.surfaces else
                               NONSTAIR_TERRAINS if self.no_stairs else STRICT_TERRAINS),
            max_init_terrain_level=5,
            num_envs=self.scene.num_envs,
            env_spacing=self.scene.env_spacing,
            physics_material=sim.RigidBodyMaterialCfg(
                static_friction=0.8, dynamic_friction=0.8, restitution=0.0),
        )
        # upstream measured_points_x/y = 17 x 11 grid over +-0.8 x +-0.5 m, yaw-aligned
        self.scene.height_scanner = RayCasterCfg(
            prim_path="{ENV_REGEX_NS}/Robot/Geometry/base_link",
            offset=RayCasterCfg.OffsetCfg(pos=(0.0, 0.0, 20.0)),
            ray_alignment="yaw",
            pattern_cfg=patterns.GridPatternCfg(resolution=0.1, size=(1.6, 1.0)),
            mesh_prim_paths=["/World/ground"],
            max_distance=25.0,
            debug_vis=False,
            global_world_only=True,
        )


class StrictEnv(DirectRLEnv):
    def __init__(self, cfg: StrictCfg, **kwargs):
        if cfg.native_wheel_servo:
            cfg.scene.robot.actuators["wheels"].damping = C.KD_WHEEL
        super().__init__(cfg, **kwargs)
        self.n = self.num_envs
        self.dev = self.device

        names = list(self.robot.joint_names)
        self.perm = [names.index(n) for n in C.URDF_ORDER]
        self.inv_perm = [self.perm.index(i) for i in range(16)]
        self.wheel_sim_ids = [self.perm[i] for i in C.FOOT_IDX]

        self.q_default = tensor(self.robot.data.default_joint_pos)[0][self.perm].clone()
        self.kp = torch.tensor(
            [C.KP_WHEEL if n.endswith("foot") else C.KP_LEG for n in C.URDF_ORDER], device=self.dev)
        self.kd = torch.tensor(
            [C.KD_WHEEL if n.endswith("foot") else C.KD_LEG for n in C.URDF_ORDER], device=self.dev)
        self.tau_limit = torch.tensor(
            [C.EFFORT[n.split("_")[-1]] for n in C.URDF_ORDER], device=self.dev)

        # buffers (URDF order)
        self.command = torch.zeros(self.n, 4, device=self.dev)
        self.actions = torch.zeros(self.n, 16, device=self.dev)
        self.last_actions = torch.zeros_like(self.actions)
        self.last_last_actions = torch.zeros_like(self.actions)
        self.delayed = torch.zeros(self.n, C.DECIMATION, 16, device=self.dev)
        self.q = torch.zeros(self.n, 16, device=self.dev)
        self.dq = torch.zeros(self.n, 16, device=self.dev)
        self.last_dq = torch.zeros_like(self.dq)
        self.torques = torch.zeros(self.n, 16, device=self.dev)
        self.substep = 0

        self.history = torch.zeros(self.n, C.HISTORY, C.FRAME, device=self.dev)
        self.measured_heights = torch.zeros(self.n, C.NUM_HEIGHT_POINTS, device=self.dev)
        self._scanned = False
        self.disturbance = torch.zeros(self.n, 3, device=self.dev)
        self.terminal_critic = torch.zeros(self.n, C.PRIV_DIM, device=self.dev)

        self.Kp_fac = torch.ones(self.n, 1, device=self.dev)
        self.Kd_fac = torch.ones(self.n, 1, device=self.dev)

        # reward bookkeeping, scales already multiplied by dt (Q4)
        self.reward_scales = {k: v * self.step_dt for k, v in C.REWARD_SCALES.items()}
        if self.cfg.step_rewards:
            for k, v in C.STEP_REWARD_SCALES.items():
                self.reward_scales[k] = v * self.step_dt
        if self.cfg.stair_rewards:
            for k, v in C.STAIR_REWARD_SCALES.items():
                self.reward_scales[k] = v * self.step_dt
            self.reward_scales["supported_stair_progress"] = self.cfg.stair_progress_scale * self.step_dt
            self.reward_scales["stair_stall"] = self.cfg.stair_stall_scale * self.step_dt
            self.reward_scales["wheel_contact_loss"] = self.cfg.stair_contact_scale * self.step_dt
            if getattr(self.cfg, "stair_process_gate", False):
                self.reward_scales["stair_process_good"] = self.cfg.stair_process_good_scale * self.step_dt
                self.reward_scales["stair_process_bad"] = self.cfg.stair_process_bad_scale * self.step_dt
            if self.cfg.stair_posture_scale != 0.0:
                self.reward_scales["stair_posture"] = -abs(self.cfg.stair_posture_scale) * self.step_dt
            if getattr(self.cfg, "stair_hip_band_scale", 0.0) != 0.0:
                self.reward_scales["stair_hip_band"] = -abs(self.cfg.stair_hip_band_scale) * self.step_dt
            # d17n official-gait constraints (only registered when enabled, so the
            # reward bookkeeping/telemetry stays explicit and single-variable)
            if getattr(self.cfg, "stair_leg_band_scale", 0.0) != 0.0:
                self.reward_scales["stair_leg_band"] = -abs(self.cfg.stair_leg_band_scale) * self.step_dt
            if getattr(self.cfg, "stair_deep_squat_scale", 0.0) != 0.0:
                self.reward_scales["stair_deep_squat"] = -abs(self.cfg.stair_deep_squat_scale) * self.step_dt
            if getattr(self.cfg, "stair_wheel_roll_scale", 0.0) != 0.0:
                self.reward_scales["stair_wheel_roll"] = -abs(self.cfg.stair_wheel_roll_scale) * self.step_dt
            if getattr(self.cfg, "stair_step_freq_scale", 0.0) != 0.0:
                self.reward_scales["stair_step_freq"] = -abs(self.cfg.stair_step_freq_scale) * self.step_dt
            if self.cfg.leg_default_scale != 0.0:
                self.reward_scales["leg_default"] = -abs(self.cfg.leg_default_scale) * self.step_dt
            if self.cfg.body_shape_scale != 0.0:
                self.reward_scales["stair_body_progress"] = self.cfg.body_shape_scale * self.step_dt
        if self.cfg.support_rewards:
            self.reward_scales["support3"] = self.cfg.support3_scale * self.step_dt
            self.reward_scales["airborne"] = self.cfg.airborne_scale * self.step_dt
            self.reward_scales["same_axle_lift"] = self.cfg.same_axle_scale * self.step_dt
            self.reward_scales["diagonal_gait"] = self.cfg.diagonal_scale * self.step_dt
            self.reward_scales["support2"] = self.cfg.support2_scale * self.step_dt
        # d17r lateral-command decoupling (independent of stair/support switches)
        if getattr(self.cfg, "lateral_clean_scale", 0.0) != 0.0:
            self.reward_scales["lateral_clean"] = -abs(self.cfg.lateral_clean_scale) * self.step_dt
        # d18a official-posture reward set (09-训练与仿真总结 §4.2)
        if getattr(self.cfg, "official_tilt_scale", 0.0) != 0.0:
            self.reward_scales["official_tilt"] = -abs(self.cfg.official_tilt_scale) * self.step_dt
        if getattr(self.cfg, "official_roll_scale", 0.0) != 0.0:
            self.reward_scales["official_roll"] = -abs(self.cfg.official_roll_scale) * self.step_dt
        if getattr(self.cfg, "official_upright_scale", 0.0) != 0.0:
            self.reward_scales["official_upright"] = abs(self.cfg.official_upright_scale) * self.step_dt
        if getattr(self.cfg, "official_posture_max_scale", 0.0) != 0.0:
            self.reward_scales["official_posture_max"] = -abs(self.cfg.official_posture_max_scale) * self.step_dt
        if getattr(self.cfg, "official_base_height_target", 0.0) > 0.0:
            # reuse the contract's base-height penalty but with the official target
            self.reward_scales["base_height"] = self.reward_scales.get(
                "base_height", C.REWARD_SCALES["base_height"] * self.step_dt)
        # d18b lift / root-floor rewards
        if getattr(self.cfg, "lift_bonus_scale", 0.0) != 0.0:
            self.reward_scales["lift_bonus"] = abs(self.cfg.lift_bonus_scale) * self.step_dt
        if getattr(self.cfg, "stair_root_floor_scale", 0.0) != 0.0:
            self.reward_scales["stair_root_floor"] = -abs(self.cfg.stair_root_floor_scale) * self.step_dt
        if getattr(self.cfg, "stair_pitch_band_scale", 0.0) != 0.0:
            self.reward_scales["stair_pitch_band"] = -abs(self.cfg.stair_pitch_band_scale) * self.step_dt
        if getattr(self.cfg, "stair_nose_up_scale", 0.0) != 0.0:
            self.reward_scales["stair_nose_up"] = abs(self.cfg.stair_nose_up_scale) * self.step_dt
        if getattr(self.cfg, "stair_ref_track_scale", 0.0) != 0.0:
            self.reward_scales["stair_ref_track"] = abs(self.cfg.stair_ref_track_scale) * self.step_dt
            rp = str(getattr(self.cfg, "stair_ref_path", "") or "")
            if rp:
                import numpy as _np
                _d = _np.load(rp)
                self._ref_q = torch.as_tensor(_d["q12"][:, :12], dtype=torch.float32, device=self.dev)
                print(f"REF_TRACK loaded {rp} frames={self._ref_q.shape[0]}")
        self.episode_sums = {k: torch.zeros(self.n, device=self.dev) for k in self.reward_scales}
        self.cmd_ranges = {k: list(v) for k, v in C.CMD_RANGES.items()}
        self.common_step = 0
        self.push_every = int(round(C.DR["push_interval_s"] / self.step_dt))
        self.dist_every = int(C.DR["disturbance_interval_s"])   # Q5: STEPS, not seconds
        self.dr_applied = {}
        if self.cfg.randomize:
            self._init_dr()
        elif self.cfg.contact_friction_range is not None:
            self._init_contact_friction(self.cfg.contact_friction_range)

        # body / contact index maps (Isaac order)
        bn = list(self.contacts.body_names)
        self.base_body = bn.index("base_link")
        # articulation body index for the disturbance wrench (NOT the contact index)
        self.base_body_idx = self.robot.find_bodies("base_link")[0][0]
        self.foot_bodies = [bn.index(f"{leg}_foot") for leg in ("FL", "FR", "RL", "RR")]
        self.foot_body_ids = [self.robot.find_bodies(f"{leg}_foot")[0][0]
                              for leg in ("FL", "FR", "RL", "RR")]

        # v3 stair landing bookkeeping (w1w_2 style)
        self.wheel_best = torch.zeros(self.n, 4, device=self.dev)
        self.machine_best = torch.zeros(self.n, device=self.dev)
        self.last_contact = torch.zeros(self.n, 4, dtype=torch.bool, device=self.dev)
        self.requested_dist = torch.zeros(self.n, device=self.dev)
        self.moving_time = torch.zeros(self.n, device=self.dev)
        if self.cfg.flight_practice:
            shape = (self.n, 4, self.cfg.single_step_n)
            self.flight_clearance = torch.zeros(shape, device=self.dev)
            self.flight_landed = torch.zeros(shape, dtype=torch.bool, device=self.dev)
            self.flight_landing_ticks = torch.zeros(shape, dtype=torch.int32, device=self.dev)
            self.flight_landing_confirmed = torch.zeros_like(self.flight_landed)
            self.flight_peak_speed = torch.zeros((self.n, self.cfg.single_step_n), device=self.dev)
            self.flight_bearing_height = torch.zeros((self.n, 4), device=self.dev)
            self.flight_has_bearing = torch.zeros((self.n, 4), dtype=torch.bool, device=self.dev)
        self.top_hold_time = torch.zeros(self.n, device=self.dev)
        self.best_top_hold_time = torch.zeros_like(self.top_hold_time)
        self.practice_landed = torch.zeros(self.n, 4, dtype=torch.bool, device=self.dev)
        self.best_practice_clearance = torch.zeros(self.n, 4, device=self.dev)
        self.previous_wheel_clearance = torch.zeros(self.n, 4, device=self.dev)
        # P0: filtered contact, hysteresis, per-wheel lift fraction, deadlock timer
        self.force_lp = torch.zeros(self.n, 4, 3, device=self.dev)
        self.unload_run = torch.zeros(self.n, 4, device=self.dev)
        self.wheel_u = torch.zeros(self.n, 4, device=self.dev)
        self.stuck_steps = torch.zeros(self.n, device=self.dev)
        self.speed_gate_steps = torch.zeros(self.n, device=self.dev)
        self.climb_peak_ground_speed = torch.zeros_like(self.speed_gate_steps)
        self.previous_climb_ground_speed = torch.zeros_like(self.speed_gate_steps)
        self.stair_progress = torch.zeros(self.n, device=self.dev)
        self.stair_stall_pen = torch.zeros(self.n, device=self.dev)
        self.contact_loss = torch.zeros(self.n, device=self.dev)
        self.relief = torch.zeros(self.n, device=self.dev)
        self.prev_phi = torch.zeros(self.n, device=self.dev)
        self.phi_ready = torch.zeros(self.n, dtype=torch.bool, device=self.dev)
        self.stair_body_prog = torch.zeros(self.n, device=self.dev)
        # d17n: official stair posture-band / deep-squat / wheel-roll / step-freq
        lo, hi, w = [], [], []
        for _leg in ("FL", "FR", "RL", "RR"):
            for _part in ("hip", "thigh", "calf"):
                a, b = OFFICIAL_STAIR_BANDS[_part][_leg]
                lo.append(a)
                hi.append(b)
                w.append(float(self.cfg.stair_leg_band_hip_w) if _part == "hip" else 1.0)
        self._band_lo = torch.tensor(lo, device=self.dev)
        self._band_hi = torch.tensor(hi, device=self.dev)
        self._band_w = torch.tensor(w, device=self.dev)
        self._prev_loaded = torch.zeros(self.n, 4, dtype=torch.bool, device=self.dev)
        self._last_lift_step = torch.full((self.n, 4), -100000, dtype=torch.long, device=self.dev)
        self._lift_start_step = torch.full((self.n, 4), -100000, dtype=torch.long, device=self.dev)
        self.penalized_bodies = [i for i, n in enumerate(bn)
                                 if n == "base_link" or "thigh" in n or "calf" in n]

        # noise vector (57)
        nv = torch.zeros(C.FRAME, device=self.dev)
        nv[0:3] = C.NOISE["ang_vel"] * C.NOISE["level"] * C.OBS_SCALE["ang_vel"]
        nv[3:6] = C.NOISE["gravity"] * C.NOISE["level"]
        nv[6:9] = 0.0
        nv[9:25] = C.NOISE["dof_pos"] * C.NOISE["level"] * C.OBS_SCALE["dof_pos"]
        nv[25:41] = C.NOISE["dof_vel"] * C.NOISE["level"] * C.OBS_SCALE["dof_vel"]
        nv[41:57] = 0.0
        self.noise_vec = nv

        self.command[:] = 0.0
        self._refresh()          # populate derived buffers before the first reset/obs

    # ------------------------------------------------------------------ scene
    def _setup_scene(self):
        self.robot = self.scene["robot"]
        self.contacts = self.scene["contacts"]
        self.terrain = self.scene["terrain"]
        self.height_scanner = self.scene["height_scanner"]

        # per-column terrain type (v3 must not hardcode column indices: the
        # all-terrain layout puts stairs_up at 15-16 and stairs_down at 17)
        self.col_is_u = torch.zeros(20, dtype=torch.bool, device=self.device)
        self.col_is_d = torch.zeros(20, dtype=torch.bool, device=self.device)
        self.col_is_flat = torch.zeros(20, dtype=torch.bool, device=self.device)
        if self.terrain.cfg.terrain_type == "generator":
            gen = self.terrain.cfg.terrain_generator
            names = list(gen.sub_terrains.keys())
            cum = np.cumsum([gen.sub_terrains[n].proportion for n in names])
            cols = np.clip(np.searchsorted(cum, (np.arange(gen.num_cols) + 0.5) / gen.num_cols),
                           0, len(names) - 1)
            self.col_is_u = torch.tensor([names[i] == "stairs_up" for i in cols],
                                         dtype=torch.bool, device=self.device)
            self.col_is_d = torch.tensor([names[i] == "stairs_down" for i in cols],
                                         dtype=torch.bool, device=self.device)
            self.col_is_flat = torch.tensor([names[i] == "flat" for i in cols],
                                            dtype=torch.bool, device=self.device)

    # --------------------------------------------------------------- contacts
    def _contact(self):
        f = tensor(self.contacts.data.net_forces_w)
        if f.dim() == 2:
            f = f.view(self.n, -1, 3)
        return f

    # ------------------------------------------------------------ step pieces
    def _pre_physics_step(self, actions):
        actions = torch.clip(actions, -C.CLIP_ACTIONS, C.CLIP_ACTIONS)
        if self.cfg.leg_action_alpha < 1.0:
            alpha = self.cfg.leg_action_alpha
            actions[:, :12] = alpha * actions[:, :12] + (1-alpha) * self.last_actions[:, :12]
        if self.cfg.max_wheel_surface_speed_mps > 0:
            wheel_limit = self.cfg.max_wheel_surface_speed_mps / (C.WHEEL_RADIUS_M * C.VEL_SCALE)
            wheels = C.POLICY_FOOT_IDX
            request = actions[:, wheels]
            applied = request.clamp(-wheel_limit, wheel_limit)
            self.wheel_saturation_cost = (request - applied).square().mean(dim=1)
            actions[:, wheels] = applied
        if self.cfg.stair_wheel_brake > 0.0 and self.cfg.single_step:
            # Suppress fore-aft rolling only on LOADED wheels near the stairs.
            # An unloaded wheel is still allowed to spin so it can be placed on
            # the next tread; a loaded wheel is braked and must be lifted.
            rel_x = tensor(self.robot.data.root_pos_w)[:, 0] - tensor(self.terrain.env_origins)[:, 0]
            near = rel_x > 1.0
            loaded = self.contact[:, self.foot_bodies, :].norm(dim=-1) > 5.0
            brake = (1.0 - self.cfg.stair_wheel_brake * loaded.float()) * near[:, None]
            actions[:, C.POLICY_FOOT_IDX] *= brake
        self.actions = actions
        if self.cfg.deterministic:
            ds = torch.zeros(self.n, 1, dtype=torch.long, device=self.dev)
        else:
            ds = torch.randint(0, C.DECIMATION, (self.n, 1), device=self.dev)
        idx = torch.arange(C.DECIMATION, device=self.dev)[None, :]
        gate = (idx >= ds).float()[..., None]                      # (N,4,1)
        self.delayed = self.last_actions[:, None, :] + (actions - self.last_actions)[:, None, :] * gate
        self.substep = 0
        if self.cfg.randomize:
            if self.common_step % self.dist_every == 0:
                self._disturb()
                if "dist_first_step" not in self.dr_applied:
                    self.dr_applied["dist_first_step"] = int(self.common_step)
                    print(f"DR_DIST first at step {self.common_step}", flush=True)
            if self.common_step % self.push_every == 0:
                self._push()
                if "push_first_step" not in self.dr_applied:
                    self.dr_applied["push_first_step"] = int(self.common_step)
                    print(f"DR_PUSH first at step {self.common_step}", flush=True)

    def _apply_action(self):
        s = self.substep
        if s == 0:
            q, dq = self.q, self.dq
        else:
            q = tensor(self.robot.data.joint_pos)[:, self.perm]
            dq = tensor(self.robot.data.joint_vel)[:, self.perm]
        dof_err = self.q_default - q
        dof_err = dof_err.clone()
        dof_err[:, C.FOOT_IDX] = 0.0
        # policy action is POLICY_ORDER (contract: 12 legs leg-major, then 4 wheels);
        # tau's columns are URDF order.  a_urdf[j] = a_policy[URDF_TO_POLICY[j]].
        a = self.delayed[:, s][:, C.URDF_TO_POLICY]
        a_scaled = (a * C.ACTION_SCALE).clone()
        a_scaled[:, C.FOOT_IDX] = 0.0
        vel_ref = torch.zeros_like(a)
        vel_ref[:, C.FOOT_IDX] = a[:, C.FOOT_IDX] * C.VEL_SCALE
        dq_use = dq.clone()
        tau = (self.kp[None, :] * self.Kp_fac) * (a_scaled + dof_err) \
            + (self.kd[None, :] * self.Kd_fac) * (vel_ref - dq_use)
        tau = torch.clip(tau, -self.tau_limit[None, :], self.tau_limit[None, :])
        self.torques = tau
        effort = tau[:, self.inv_perm]
        if self.cfg.native_wheel_servo:
            effort[:, self.wheel_sim_ids] = 0.0
            self.robot.set_joint_velocity_target(
                vel_ref[:, C.FOOT_IDX], joint_ids=self.wheel_sim_ids)
        self.robot.set_joint_effort_target(effort, joint_ids=list(range(16)))
        self.substep = (s + 1) % C.DECIMATION

    # ------------------------------------------------------------------- DR
    def _dr_term(self, cls, params, call):
        """Run an Isaac Lab DR term class without an EventManager.

        This Isaac Lab build implements the event terms as ManagerTermBase
        classes, so calling ``mdp.randomize_*`` as a function raises TypeError
        (which is why the first runs silently skipped mass/CoM/friction).
        ManagerTermBase only needs (cfg, env); a DirectRLEnv is accepted, so we
        can instantiate the official implementation directly.
        """
        from isaaclab.managers import EventTermCfg

        cfg = EventTermCfg(func=cls, mode="startup", params=dict(params))
        term = cls(cfg, self)
        term(self, None, **call)
        return term

    def _init_contact_friction(self, friction_range, restitution_range=(0.0, 0.0)):
        from isaaclab.envs import mdp
        from isaaclab.managers import SceneEntityCfg

        robot_cfg = SceneEntityCfg("robot")
        robot_cfg.resolve(self.scene)
        material = dict(asset_cfg=robot_cfg, static_friction_range=friction_range,
                        dynamic_friction_range=friction_range,
                        restitution_range=restitution_range,
                        num_buckets=64, make_consistent=True)
        self._material_term = self._dr_term(mdp.randomize_rigid_body_material, material, material)
        self._material_call = {k: v for k, v in material.items()}
        self.dr_applied["friction"] = True
        import warp as wp
        view = self.robot.root_view
        material_readback = wp.to_torch(view.get_material_properties())
        values = material_readback[..., :3].reshape(-1, 3)
        limits = torch.stack((values.amin(dim=0), values.amax(dim=0))).cpu().tolist()
        self.dr_applied["contact_material_static_dynamic_restitution_min_max"] = limits
        print("CONTACT_MATERIAL_RANGE", friction_range, "restitution", restitution_range,
              "READBACK", limits, flush=True)

    def _resample_friction(self, env_ids):
        """Re-assign the 64 material buckets for the reset envs (upstream parity)."""
        term = getattr(self, "_material_term", None)
        if term is None:
            return
        term(self, env_ids, **self._material_call)


    def _init_dr(self):
        """Upstream domain randomisation. Every item reports success in self.dr_applied."""
        from isaaclab.envs import mdp
        from isaaclab.managers import SceneEntityCfg

        lo, hi = C.DR["kp"]
        self.Kp_fac = torch.rand(self.n, 1, device=self.dev) * (hi - lo) + lo
        lo, hi = C.DR["kd"]
        self.Kd_fac = torch.rand(self.n, 1, device=self.dev) * (hi - lo) + lo
        self.dr_applied["kp_kd_factors"] = True

        base = SceneEntityCfg("robot", body_names="base_link")
        base.resolve(self.scene)
        try:
            payload = C.DR["payload_mass"]
            self._dr_term(
                mdp.randomize_rigid_body_mass,
                {"asset_cfg": base, "mass_distribution_params": payload,
                 "operation": "add", "distribution": "uniform", "recompute_inertia": False},
                dict(asset_cfg=base, mass_distribution_params=payload, operation="add",
                     distribution="uniform", recompute_inertia=False))
            self.dr_applied["payload_mass"] = True
        except Exception as e:                      # noqa: BLE001
            self.dr_applied["payload_mass"] = f"FAILED: {type(e).__name__}: {e}"
        try:
            a = C.DR["com_displacement"][1]
            com_range = {"x": (-a, a), "y": (-a, a), "z": (-a, a)}
            self._dr_term(
                mdp.randomize_rigid_body_com,
                {"asset_cfg": base, "com_range": com_range},
                dict(asset_cfg=base, com_range=com_range))
            self.dr_applied["com"] = True
        except Exception as e:                      # noqa: BLE001
            self.dr_applied["com"] = f"FAILED: {type(e).__name__}: {e}"
        try:
            self._init_contact_friction(
                self.cfg.contact_friction_range or C.DR["friction"],
                self.cfg.dr_restitution_range if self.cfg.dr_restitution else (0.0, 0.0))
            if self.cfg.dr_restitution:
                self.dr_applied["restitution"] = list(self.cfg.dr_restitution_range)
        except Exception as e:                      # noqa: BLE001
            self.dr_applied["friction"] = f"FAILED: {type(e).__name__}: {e}"
        if self.cfg.dr_friction_resample:
            try:
                self._resample_friction(torch.arange(self.n, device=self.dev))
                self.dr_applied["friction_resample"] = "per_reset"
            except Exception as e:                  # noqa: BLE001
                self.dr_applied["friction_resample"] = f"FAILED: {type(e).__name__}: {e}"

        # ---- extra DR items added for the flat-multi-command line -----------
        # robot_lab reference: randomize_rigid_body_mass_others (scale 0.7-1.3 on
        # every body except the base), randomize_joint_parameters (joint friction /
        # armature), reset_joints_by_scale (velocity range), and the restitution
        # channel of randomize_rigid_body_material.
        if self.cfg.dr_other_mass:
            try:
                others = SceneEntityCfg("robot", body_names="^(?!.*base_link).*")
                others.resolve(self.scene)
                lo, hi = self.cfg.dr_other_mass_range
                self._dr_term(
                    mdp.randomize_rigid_body_mass,
                    {"asset_cfg": others, "mass_distribution_params": (lo, hi),
                     "operation": "scale", "distribution": "uniform",
                     "recompute_inertia": True},
                    dict(asset_cfg=others, mass_distribution_params=(lo, hi),
                         operation="scale", distribution="uniform", recompute_inertia=True))
                bm = tensor(self.robot.data.body_mass)
                self.dr_applied["other_mass_scale"] = {
                    "range": [lo, hi],
                    "readback_min_max": [round(float(bm.min()), 4), round(float(bm.max()), 4)]}
            except Exception as e:                  # noqa: BLE001
                self.dr_applied["other_mass_scale"] = f"FAILED: {type(e).__name__}: {e}"
        if self.cfg.dr_joint_params:
            try:
                jcfg = SceneEntityCfg("robot", joint_names=".*")
                jcfg.resolve(self.scene)
                # The default URDF has no armature/friction, so operation="abs"
                # (absolute range) is used instead of robot_lab's "scale".
                lo, hi = self.cfg.dr_joint_friction_range
                self._dr_term(
                    mdp.randomize_joint_parameters,
                    {"asset_cfg": jcfg, "friction_distribution_params": (lo, hi),
                     "operation": "abs", "distribution": "uniform"},
                    dict(asset_cfg=jcfg, friction_distribution_params=(lo, hi),
                         operation="abs", distribution="uniform"))
                lo, hi = self.cfg.dr_armature_range
                self._dr_term(
                    mdp.randomize_joint_parameters,
                    {"asset_cfg": jcfg, "armature_distribution_params": (lo, hi),
                     "operation": "abs", "distribution": "uniform"},
                    dict(asset_cfg=jcfg, armature_distribution_params=(lo, hi),
                         operation="abs", distribution="uniform"))
                fr = tensor(self.robot.data.joint_friction_coeff)
                ar = tensor(self.robot.data.joint_armature)
                self.dr_applied["joint_params"] = {
                    "friction_range": list(self.cfg.dr_joint_friction_range),
                    "friction_readback_min_max": [round(float(fr.min()), 5),
                                                  round(float(fr.max()), 5)],
                    "armature_range": list(self.cfg.dr_armature_range),
                    "armature_readback_min_max": [round(float(ar.min()), 5),
                                                  round(float(ar.max()), 5)]}
            except Exception as e:                  # noqa: BLE001
                self.dr_applied["joint_params"] = f"FAILED: {type(e).__name__}: {e}"
        if self.cfg.dr_reset_joint_vel:
            self.dr_applied["reset_joint_vel"] = self.cfg.dr_reset_joint_vel_range
        print("DR_APPLIED", self.dr_applied, flush=True)


    def _push(self):
        d = self.robot.data
        v = tensor(d.root_lin_vel_w) if hasattr(d, "root_lin_vel_w") else None
        vel = tensor(self.robot.data.root_vel_w).clone()
        m = C.DR["max_push_vel_xy"]
        vel[:, 0:2] = (torch.rand(self.n, 2, device=self.dev) * 2 - 1.0) * m
        self.robot.write_root_velocity_to_sim(vel)

    def _disturb(self):
        lo, hi = C.DR["disturbance"]
        f = (torch.rand(self.n, 1, 3, device=self.dev) * (hi - lo) + lo)
        z = torch.zeros_like(f)
        self.disturbance = f[:, 0, :].clone()      # critic privileged input
        try:
            self.robot.set_external_force_and_torque(f, z, body_ids=[self.base_body_idx])
        except Exception:                            # noqa: BLE001
            self.dr_applied["disturbance"] = "FAILED"

    # ------------------------------------------------------------------ frame
    def _refresh(self):
        d = self.robot.data
        self.q = tensor(d.joint_pos)[:, self.perm]
        self.dq = tensor(d.joint_vel)[:, self.perm]
        self.lin_vel_b = tensor(d.root_lin_vel_b)
        self.ang_vel_b = tensor(d.root_ang_vel_b)
        self.grav = tensor(d.projected_gravity_b)
        self.root_z = tensor(d.root_pos_w)[:, 2]
        self.contact = self._contact()

    def _heights(self):
        # upsteam _get_heights: 17 x 11 grid, yaw-aligned, ground z in world frame.
        # Misses are kept as NaN (not world z=0): in a deep stair pit, filling 0
        # biases the base-height estimate upward.  nanmean / nan_to_num are
        # applied by the reward and observation paths respectively.
        return tensor(self.height_scanner.data.ray_hits_w)[..., 2]

    def _frame(self):
        q = self.q.clone()
        q[:, C.FOOT_IDX] = 0.0                                     # Q2 (URDF wheels)
        dof_err = q - self.q_default
        prev = self.actions                                        # already POLICY_ORDER
        # The observation contract is POLICY_ORDER (12 legs leg-major + 4 wheels),
        # NOT the URDF order the internal tensors use.
        return torch.cat((
            self.ang_vel_b * C.OBS_SCALE["ang_vel"],
            self.grav,
            self.command[:, :3] * torch.tensor(C.COMMAND_SCALE, device=self.dev),
            dof_err[:, C.POLICY_TO_URDF] * C.OBS_SCALE["dof_pos"],
            self.dq[:, C.POLICY_TO_URDF] * C.OBS_SCALE["dof_vel"],
            prev,
        ), dim=-1)

    def _get_observations(self):
        frame = self._frame()
        if self.cfg.add_noise:
            frame = frame + (2 * torch.rand_like(frame) - 1) * self.noise_vec
        # height scan is critic-only; allow every N steps to cut raycast cost
        if not self._scanned or self.cfg.scan_every <= 1 or \
                (self.common_step % self.cfg.scan_every) == 0:
            self.measured_heights = self._heights()
            self._scanned = True

        # policy: 6 frames, newest first
        new_hist = self.history.clone()
        new_hist[:, 1:] = self.history[:, :-1]
        new_hist[:, 0] = frame
        fresh = (self.episode_length_buf == 0)[:, None, None]
        self.history = torch.where(fresh, frame[:, None, :].expand_as(new_hist), new_hist)
        policy = self.history.flatten(1)

        h = torch.nan_to_num(self.measured_heights, nan=0.0, posinf=0.0, neginf=0.0)
        heights = torch.clip(self.root_z.unsqueeze(1) - 0.5 - h, -1., 1.)
        heights = heights * C.OBS_SCALE["height"]
        cf = self.contact[:, self.foot_bodies, :].reshape(self.n, -1)
        cf = (cf - 25.0) * 0.04
        critic = self._make_critic(frame)
        return {"policy": policy, "critic": critic}

    def _make_critic(self, frame):
        h = torch.nan_to_num(self.measured_heights, nan=0.0, posinf=0.0, neginf=0.0)
        heights = torch.clip(self.root_z.unsqueeze(1) - 0.5 - h, -1., 1.)
        heights = heights * C.OBS_SCALE["height"]
        cf = self.contact[:, self.foot_bodies, :].reshape(self.n, -1)
        cf = (cf - 25.0) * 0.04
        return torch.cat((frame, self.lin_vel_b * C.OBS_SCALE["lin_vel"],
                          self.disturbance, heights, cf), dim=-1)

    # ---------------------------------------------------------------- stair rewards
    def _stair_root_above_surface(self):
        """h_rel = root_z - (mean loaded-wheel surface height) and on_stairs mask."""
        feet = tensor(self.robot.data.body_pos_w)[:, self.foot_body_ids]
        contact = self.contact[:, self.foot_bodies, :].norm(dim=-1)
        loaded = contact > 2.0
        n = loaded.sum(dim=1).clamp_min(1).float()
        surface = (feet[:, :, 2] * loaded).sum(dim=1) / n - 0.086
        root = tensor(self.robot.data.root_pos_w)
        origins = tensor(self.terrain.env_origins)
        on_stairs = ((root - origins)[:, 2] > 0.10).float()
        return root[:, 2] - surface, on_stairs

    def _stair_posture(self):
        """d17j: crouch penalty on stairs: height of the root above the surface
        under the loaded wheels, compared with the factory stand height."""
        h_rel, on_stairs = self._stair_root_above_surface()
        deficit = (self.cfg.stair_posture_target - h_rel).clamp_min(0.0)
        fwd = (self.command[:, 0].abs() > 0.1).float()
        return deficit * on_stairs * fwd

    # ------------------------------------------------ d17n official-gait constraints
    def _stair_constraint_mask(self):
        """d17o: on_stairs mask for the d17n official-gait constraints, optionally
        limited to the staircase+platform section so the downhill ramp is excluded.
        Returns (mask, fwd) both [n] float tensors."""
        _, on_stairs = self._stair_root_above_surface()
        x_max = float(getattr(self.cfg, "stair_mask_x_max", 0.0))
        if x_max > 0.0:
            root = tensor(self.robot.data.root_pos_w)
            origins = tensor(self.terrain.env_origins)
            x_rel = root[:, 0] - origins[:, 0]
            on_stairs = on_stairs * (x_rel < x_max).float()
        fwd = (self.command[:, 0].abs() > 0.1).float()
        return on_stairs, fwd

    def _lateral_clean(self):
        """d17r: penalise forward leakage under a pure-lateral command."""
        cmd = self.command
        lat = ((cmd[:, 1].abs() > 0.1) & (cmd[:, 0].abs() < 0.05)).float()
        return self.lin_vel_b[:, 0].abs() * lat

    # ------------------------------------------------ d18a official-posture rewards
    def _tilt_roll_rad(self):
        """Tilt (rad) and roll-only angle (rad) from the projected gravity."""
        g = self.grav
        cos_t = (-g[:, 2]).clamp(-1.0, 1.0)
        tilt = torch.acos(cos_t)
        roll = torch.atan2(g[:, 1], -g[:, 2])
        return tilt, roll

    def _official_tilt(self):
        tilt, _ = self._tilt_roll_rad()
        pen = tilt * tilt
        if getattr(self.cfg, "official_flat_only", False):
            on_stairs, _ = self._stair_constraint_mask()
            pen = pen * (1.0 - on_stairs)
        return pen

    def _pitch_rad(self):
        return torch.asin(self.grav[:, 0].clamp(-1.0, 1.0))

    def _stair_pitch_band(self):
        pitch = self._pitch_rad()
        lo, hi = float(self.cfg.stair_pitch_lo), float(self.cfg.stair_pitch_hi)
        viol = (lo - pitch).clamp_min(0.0) + (pitch - hi).clamp_min(0.0)
        on_stairs, fwd = self._stair_constraint_mask()
        return viol * viol * on_stairs * fwd

    def _stair_nose_up(self):
        pitch = self._pitch_rad()
        tgt = float(self.cfg.stair_nose_up_target)
        sig = max(1e-3, float(self.cfg.stair_nose_up_sigma))
        rew = torch.exp(-((pitch - tgt) ** 2) / (sig * sig))
        on_stairs, fwd = self._stair_constraint_mask()
        return rew * on_stairs * fwd

    def _stair_ref_track(self):
        ref = getattr(self, "_ref_q", None)
        if ref is None:
            return torch.zeros(self.n, device=self.dev)
        idx = int(self.common_step) % ref.shape[0]
        tgt = ref[idx].unsqueeze(0)
        err = ((self.q[:, :12] - tgt) ** 2).mean(dim=1)
        sig = max(1e-3, float(self.cfg.stair_ref_sigma))
        rew = torch.exp(-err / (sig * sig))
        on_stairs, fwd = self._stair_constraint_mask()
        return rew * on_stairs * fwd

    def _official_roll(self):
        _, roll = self._tilt_roll_rad()
        return roll * roll

    def _official_upright(self):
        tilt, _ = self._tilt_roll_rad()
        rew = torch.exp(-(tilt * tilt) / 0.09)   # sigma = 0.3 rad
        if getattr(self.cfg, "official_flat_only", False):
            on_stairs, _ = self._stair_constraint_mask()
            rew = rew * (1.0 - on_stairs)
        return rew

    def _official_base_height(self):
        h = torch.nanmean(self.root_z.unsqueeze(1) - self.measured_heights, dim=1)
        h = torch.nan_to_num(h, nan=0.0, posinf=0.0, neginf=0.0)
        return (h - float(self.cfg.official_base_height_target)) ** 2

    def _stair_root_floor(self):
        """d18b: penalise the body sinking below the official stair posture."""
        h = torch.nanmean(self.root_z.unsqueeze(1) - self.measured_heights, dim=1)
        h = torch.nan_to_num(h, nan=0.0, posinf=0.0, neginf=0.0)
        short = (float(self.cfg.stair_root_floor_h) - h).clamp_min(0.0)
        on_stairs, fwd = self._stair_constraint_mask()
        return short * short * on_stairs * fwd

    def _lift_bonus(self):
        """d18b: pay a wheel that stays unloaded > lift_bonus_min_s (air-time).

        Air-time (not instantaneous height) smooths single-frame noise; the
        duration is capped so a once-per-step twitch cannot farm the bonus.
        Gated to the stair/practice region with a forward command.
        """
        mag = self.force_lp.norm(dim=-1)
        fz = self.force_lp[..., 2]
        unloaded = (mag < 12.0) & (fz < 8.0)
        now = torch.full_like(self._lift_start_step, int(self.common_step))
        newly = unloaded & (~self._prev_loaded)
        self._lift_start_step = torch.where(newly, now, self._lift_start_step)
        self._lift_start_step = torch.where(~unloaded, torch.full_like(now, -100000),
                                            self._lift_start_step)
        self._prev_loaded = unloaded.clone()
        dur = ((now - self._lift_start_step).float() * float(self.step_dt))
        good = (unloaded & (dur >= float(self.cfg.lift_bonus_min_s))).float()
        cap = max(1e-6, float(self.cfg.lift_bonus_cap_s))
        amount = (dur / cap).clamp(0.0, 1.0) * good
        # stair/practice region: root x relative to the tile origin. The
        # "_stair_root_above_surface" mask is False exactly at the first riser
        # approach, so it cannot be used here.
        root_rel = tensor(self.robot.data.root_pos_w)[:, 0] - tensor(self.terrain.env_origins)[:, 0]
        near = ((root_rel > 0.60) & (root_rel < 3.60)).float()
        fwd = (self.command[:, 0].abs() > 0.1).float()
        if getattr(self.cfg, "stair_flat_mix", False):
            flat_env = self.col_is_flat[self.terrain.terrain_types].float()
            gate = torch.maximum(near, flat_env)
        else:
            gate = near
        return amount.sum(dim=1) * gate * fwd

    def _official_posture_max(self):
        """max-based posture keep: the worst leg-joint deviation from the default
        stance is penalised (mean would average away a single flying joint)."""
        idx = torch.as_tensor(_OFFICIAL_BAND_IDX, device=self.device, dtype=torch.long)
        dev = (self.q[:, idx] - self.q_default[idx]).abs().max(dim=1).values
        return dev * dev

    def _stair_leg_band(self):
        """d17n: hinge penalty outside the factory stair p5-p95 posture band.

        Applies to all 12 leg joints (hip weighted x stair_leg_band_hip_w).
        Only on stairs with a forward command, so flat walking is untouched.
        """
        idx = torch.as_tensor(_OFFICIAL_BAND_IDX, device=self.device, dtype=torch.long)
        q12 = self.q[:, idx]
        viol = torch.relu(self._band_lo - q12) + torch.relu(q12 - self._band_hi)
        pen = (viol * viol * self._band_w).sum(dim=1)
        pen = pen.clamp_max(float(getattr(self.cfg, "stair_leg_band_cap", 5.0)))
        on_stairs, fwd = self._stair_constraint_mask()
        return pen * on_stairs * fwd

    def _stair_deep_squat(self):
        """d17n: forbid the deep crouch that all our climbers settle into.

        Two hinges: calf below the floor (factory mean -1.45, p5 -2.0; we use
        -1.90 as the hard floor) and root height above the loaded-wheel surface
        below the floor (factory 0.39 m; we use 0.34 m as the hard floor).
        """
        calf = self.q[:, _URDF_CALF_IDX]
        v = torch.relu(float(self.cfg.stair_deep_squat_calf_floor) - calf)
        calf_pen = (v * v).mean(dim=1)
        h_rel, on_stairs = self._stair_root_above_surface()
        r = torch.relu(float(self.cfg.stair_deep_squat_root_floor) - h_rel)
        pen = calf_pen + r * r
        pen = pen.clamp_max(float(getattr(self.cfg, "stair_deep_squat_cap", 5.0)))
        fwd = (self.command[:, 0].abs() > 0.1).float()
        return pen * on_stairs * fwd

    def _stair_wheel_roll(self):
        """d17n: keep the wheels rolling in sync with the body (factory 6-11 rad/s).

        penalty = mean(|wheel surface speed - body forward speed|)
                + 0.5 * mean(relu(2.0 - |wheel speed|))   (stalled-wheel term)
        """
        wdq = self.dq[:, C.FOOT_IDX]
        surf = wdq * 0.086
        v = self.lin_vel_b[:, :1]
        slip = (surf - v).abs().clamp_max(1.5)
        stalled = torch.relu(2.0 - wdq.abs())
        pen = slip.mean(dim=1) + 0.5 * stalled.mean(dim=1)
        on_stairs, fwd = self._stair_constraint_mask()
        return pen * on_stairs * fwd

    def _stair_step_freq(self):
        """d17n: prefer the factory step cadence (front 0.43-0.45 s / rear
        0.52-0.57 s) by penalising lift cycles shorter than step_freq_min_s.

        A lift = the filtered contact crossing into "unloaded". We read force_lp
        directly (instead of calling _wheel_contact) so the shared EMA is not
        advanced twice per step.
        """
        mag = self.force_lp.norm(dim=-1)
        fz = self.force_lp[..., 2]
        unloaded = (mag < 12.0) & (fz < 8.0)
        lifted = unloaded & (~self._prev_loaded)
        self._prev_loaded = unloaded.clone()
        now = torch.full_like(self._last_lift_step, int(self.common_step))
        min_steps = float(self.cfg.stair_step_freq_min_s) / float(self.step_dt)
        dt_steps = (now - self._last_lift_step).float()
        too_fast = lifted & (dt_steps > 0) & (dt_steps < min_steps)
        pen = too_fast.float().sum(dim=1)
        self._last_lift_step = torch.where(lifted, now, self._last_lift_step)
        on_stairs, fwd = self._stair_constraint_mask()
        return pen * on_stairs * fwd


    def _stair_hip_band(self):
        """d17m: forbid the hip sign flip on stairs (factory direction required).

        Factory stair means: FL/RL negative, FR/RR positive. We require the
        signed value x = s*q to stay inside [lo, hi] with s = -1 for FL/RL and
        s = +1 for FR/RR, and penalise the hinge violation (both sign flip and
        excessive abduction). Only active on stairs with a forward command.
        """
        idx = torch.as_tensor(C.HIP_IDX, device=self.device, dtype=torch.long)
        q = self.q[:, idx]                             # URDF order: FL, FR, RL, RR hip
        s = torch.tensor([-1.0, 1.0, -1.0, 1.0], device=self.device)
        x = s * q
        lo = float(getattr(self.cfg, "stair_hip_band_lo", 0.02))
        hi = float(getattr(self.cfg, "stair_hip_band_hi", 0.40))
        viol = torch.relu(lo - x) + torch.relu(x - hi)
        _, on_stairs = self._stair_process_masks()
        fwd = (self.command[:, 0].abs() > 0.1).float()
        return (viol * viol).sum(dim=1) * on_stairs * fwd

    def _stair_process_masks(self):
        """d17i: compliant load pattern (official stair gait) and on-stairs mask.

        compliant = >=3 wheels loaded, or exactly 2 loaded forming a diagonal
        pair ("时刻3点着地，或者对边脚移动"). on_stairs = root raised > 0.10 m
        above the tile origin (i.e. actually on the staircase, not the flat).
        """
        fw = self.contact[:, self.foot_bodies, :].norm(dim=-1)
        loaded = fw > 1.0
        cnt = loaded.sum(dim=1)
        diag = (loaded[:, 0] & loaded[:, 3]) | (loaded[:, 1] & loaded[:, 2])
        comp = ((cnt >= 3) | diag).float()
        roots = tensor(self.robot.data.root_pos_w) - tensor(self.terrain.env_origins)
        on_stairs = (roots[:, 2] > 0.10).float()
        return comp, on_stairs

    def _stair_step(self):
        """w1w_2-style landing/stall/contact-loss bookkeeping (v3)."""
        if self.cfg.single_step:
            n = self.n
            d = self.terrain.terrain_levels.float() / (self.terrain.terrain_origins.shape[0] - 1)
            h = self.cfg.single_step_min + d * (self.cfg.single_step_max - self.cfg.single_step_min)
            up = torch.ones(n, dtype=torch.bool, device=self.dev)
            down = torch.zeros_like(up)
            stair = up
        else:
            d = self.terrain.terrain_levels.float() / (self.terrain.terrain_origins.shape[0] - 1)
            h = C.STAIR_STEP_RANGE[0] + d * (C.STAIR_STEP_RANGE[1] - C.STAIR_STEP_RANGE[0])
            types = self.terrain.terrain_types
            up = self.col_is_u[types]
            down = self.col_is_d[types]
            stair = up | down
        direction = torch.where(up, 1.0, -1.0)

        feet = tensor(self.robot.data.body_pos_w)[:, self.foot_body_ids]
        origins = tensor(self.terrain.env_origins)
        radial = (feet[:, :, :2] - origins[:, None, :2]).abs().amax(dim=2)
        k = torch.floor((radial - C.STAIR_PLATFORM_HALF) / C.STAIR_TREAD) + 1.0
        k = torch.where(radial < C.STAIR_PLATFORM_HALF, torch.zeros_like(k), k)
        if self.cfg.single_step:
            x = feet[:, :, 0] - origins[:, 0:1]
            k = torch.floor((x - 1.3) / self.cfg.step_tread) + 1
        k = k.clamp(0.0, C.STAIR_MAX_STEPS)
        if self.cfg.single_step:
            k = k.clamp(max=float(self.cfg.single_step_n))
        ground_rel = direction[:, None] * k * h[:, None]
        foot_rel_z = feet[:, :, 2] - origins[:, 2:3]
        contact = self.contact[:, self.foot_bodies, :].norm(dim=-1)
        on_surface = torch.abs(foot_rel_z - ground_rel - 0.086) < 0.05
        # must actually be above the tread, not merely standing on the lower
        # floor next to the riser (that was a false "reached step 1" positive)
        above_tread = foot_rel_z > (ground_rel + 0.086 - 0.03)
        grounded = on_surface & above_tread & (contact > 1.0) & stair[:, None]

        cand = torch.where(grounded, k, self.wheel_best)
        gain = (cand - self.wheel_best).clamp(min=0.0)
        self.wheel_best = torch.maximum(self.wheel_best, cand)
        if self.cfg.whole_progress:
            # reward only when the WHOLE robot gains a level (all four wheels)
            m = self.wheel_best.min(dim=1).values
            mg = (m - self.machine_best).clamp(min=0.0)
            self.machine_best = torch.maximum(self.machine_best, m)
            self.stair_progress = mg * h / self.step_dt
        else:
            self.stair_progress = gain.mean(1) / self.step_dt
        if getattr(self.cfg, "stair_process_gate", False):
            comp, _ = self._stair_process_masks()
            partial = float(getattr(self.cfg, "stair_process_partial", 1.0))
            weight = partial + (1.0 - partial) * comp
            self.stair_progress = self.stair_progress * weight

        # whole-body potential shaping toward the top of the flight
        goal_x = self.terrain.env_origins[:, 0] + 1.3 + float(self.cfg.single_step_n) * self.cfg.step_tread
        phi = -torch.abs(tensor(self.robot.data.root_pos_w)[:, 0] - goal_x)
        new = ~self.phi_ready
        self.stair_body_prog = torch.where(
            new, torch.zeros_like(phi), (phi - self.prev_phi) / self.step_dt)
        self.prev_phi = phi
        self.phi_ready = torch.ones_like(new)

        speed = self.command[:, :2].norm(dim=1)
        travel = (self.lin_vel_b[:, :2] * self.command[:, :2]).sum(1) / speed.clamp(min=0.1)
        near = radial.max(1).values > (C.STAIR_PLATFORM_HALF - 0.5)
        active = stair & (speed > 0.1) & near & (self.moving_time > 1.0)
        self.stair_stall_pen = ((0.5 * speed - travel) / speed.clamp(min=0.1)).clamp(0.0, 1.0) \
            * active.float()
        self.moving_time += (self.command[:, :3].norm(dim=1) > 0.1).float() * self.step_dt
        self.requested_dist += speed * self.step_dt

        mh = torch.nan_to_num(self.measured_heights, nan=0.0, posinf=0.0, neginf=0.0)
        span = mh.max(1).values - mh.min(1).values
        stable = (-self.grav[:, 2] > 0.85) & (self.ang_vel_b.norm(dim=1) < 1.5)
        self.relief = (((span - 0.03) / 0.17).clamp(0.0, 1.0)
                       * (torch.clamp(-self.grav[:, 2], 0.0, 0.7) / 0.7)
                       * (self.command[:, :3].norm(dim=1) > 0.1).float()
                       * stable.float() * (grounded.sum(1) >= 3).float())

        c = contact > 1.0
        filt = c | self.last_contact
        self.last_contact = c
        airborne = (~filt).float().sum(1)
        gate = (self.command[:, :3].norm(dim=1) > 0.1).float() \
            * torch.clamp(-self.grav[:, 2], 0.0, 0.7) / 0.7
        # near a riser, do not punish the single wheel that must be lifted
        relief_factor = torch.where(airborne == 1, 1.0 - 0.5 * self.relief,
                                    torch.ones_like(airborne))
        # only on stair columns: normal lift on slopes/discrete must not be penalized
        # stairs need one wheel in the air; optionally drop the penalty entirely
        if self.cfg.contact_exempt:
            self.contact_loss = torch.zeros_like(airborne)
        else:
            self.contact_loss = airborne * gate * relief_factor * stair.float()

    # ---------------------------------------------------------------- rewards
    def _get_rewards(self):
        self._refresh()
        # upstream _post_physics_step_callback: resample every 10 s, heading every step
        # NOTE: with freeze_commands the caller owns the command; we must not
        # resample nor recompute the heading, otherwise the policy sees a command
        # it was not given (this silently changed vy in the cross-engine diff).
        if not self.cfg.freeze_commands:
            resample_every = int(round(C.CMD_RESAMPLE_S / self.step_dt))
            ids = (self.episode_length_buf.remainder(resample_every) == 0).nonzero(as_tuple=True)[0]
            self._sample_commands(ids)
            self._update_heading()
        cmd = self.command
        v, w, g = self.lin_vel_b, self.ang_vel_b, self.grav
        q, dq = self.q, self.dq
        delta = self.actions - self.last_actions
        jerk = delta - (self.last_actions - self.last_last_actions)
        if self.cfg.stair_rewards:
            self._stair_step()

        def r_tracking_lin_vel():
            err = ((cmd[:, :2] - v[:, :2]) ** 2).sum(1)
            return torch.exp(-err / C.TRACKING_SIGMA)

        def r_tracking_ang_vel():
            return torch.exp(-((cmd[:, 2] - w[:, 2]) ** 2) / C.TRACKING_SIGMA)

        def r_lin_vel_z():
            return v[:, 2] ** 2

        def r_ang_vel_xy():
            return (w[:, :2] ** 2).sum(1)

        def r_orientation():
            return (g[:, :2] ** 2).sum(1)

        def r_base_height():
            # ignore missed rays instead of treating them as world z=0
            h = torch.nanmean(self.root_z.unsqueeze(1) - self.measured_heights, dim=1)
            h = torch.nan_to_num(h, nan=0.0, posinf=0.0, neginf=0.0)
            tgt = float(getattr(self.cfg, "official_base_height_target", 0.0))
            target = tgt if tgt > 0.0 else C.BASE_HEIGHT_TARGET
            return (h - target) ** 2

        def r_hip_default():
            idx = C.HIP_IDX
            return ((q[:, idx] - self.q_default[idx]) ** 2).sum(1) * (1.0 - 0.5 * self.relief)

        def r_stand_still():
            e = (q - self.q_default).clone()
            e[:, C.FOOT_IDX] = 0.0
            return e.abs().sum(1) * (cmd[:, :2].norm(dim=1) < 0.1)

        def r_collision():
            f = self.contact[:, self.penalized_bodies, :].norm(dim=-1)
            return (f > 0.1).float().sum(1)

        def r_feet_stumble():
            f = self.contact[:, self.foot_bodies, :]
            return (f[:, :, :2].norm(dim=-1) > 3.0 * f[:, :, 2].abs()).any(dim=1).float()

        def r_action_rate():
            return (delta ** 2).sum(1)

        def r_torques():
            return (self.torques ** 2).sum(1)

        def r_dof_vel():
            return (self.dq[:, C.POLICY_TO_URDF[:12]] ** 2).sum(1)

        def r_dof_acc():
            legs = C.POLICY_TO_URDF[:12]
            return (((self.last_dq[:, legs] - self.dq[:, legs]) / self.step_dt) ** 2).sum(1)

        def r_run_still():
            e = (q - self.q_default).clone()
            e[:, C.FOOT_IDX] = 0.0
            return e.abs().sum(1) * (cmd[:, :2].norm(dim=1) > 0.1)

        # ---- v2 step / leg-lift rewards (robot_lab Go2 rough, adapted to wheels) ----
        if self.cfg.step_rewards:
            air = tensor(self.contacts.data.last_air_time)[:, self.foot_bodies]
            first = self.contacts.compute_first_contact(self.step_dt)[:, self.foot_bodies]
            foot_f = self.contact[:, self.foot_bodies, :].norm(dim=-1)
            in_air = (foot_f < 1.0).float()
            # Gate on ACTUAL forward motion, not just the command: otherwise the
            # policy farms air_time by lifting wheels while standing at a stair
            # wall (observed: air 10%->21% but stair dx unchanged ~1 m).
            fwd_cmd = (cmd[:, 0] > 0.1).float()
            fwd_act = (self.lin_vel_b[:, 0] > 0.1).float()
            cmd_gate = fwd_cmd * fwd_act * torch.clamp(-g[:, 2], 0.0, 0.7) / 0.7
            foot_pos = tensor(self.robot.data.body_pos_w)[:, self.foot_body_ids]
            rel = foot_pos - tensor(self.robot.data.root_pos_w)[:, None, :]
            quat = tensor(self.robot.data.root_quat_w)[:, None, :].expand(-1, 4, -1)
            rel_b = quat_apply_inverse(quat, rel)

            def r_feet_air_time():
                # reward per landing: how long the wheel stayed off the ground
                return ((air - C.STEP_AIR_THRESHOLD).clamp(min=0.0) * first.float()).sum(1) * cmd_gate

            def r_feet_air_time_variance():
                return torch.var(air.clamp(max=0.5), dim=1) * cmd_gate

            def r_feet_height_air():
                # only penalize INSUFFICIENT lift while airborne; lifting higher is allowed
                deficit = (C.STEP_HEIGHT_TARGET - rel_b[:, :, 2]).clamp(min=0.0)
                return (deficit * in_air).sum(1) * cmd_gate

            def r_feet_gait():
                d1 = in_air[:, [0, 3]].amax(dim=1)
                d2 = in_air[:, [1, 2]].amax(dim=1)
                return (d1 != d2).float() * cmd_gate

        if self.cfg.stair_rewards:
            def r_supported_stair_progress():
                return self.stair_progress

            def r_stair_stall():
                return self.stair_stall_pen

            def r_wheel_contact_loss():
                return self.contact_loss

            def r_stair_body_progress():
                return self.stair_body_prog

        if self.cfg.support_rewards:
            # contact net-force magnitude per wheel (Isaac contact sensor, same as v2/v3 rewards)
            fw = self.contact[:, self.foot_bodies, :].norm(dim=-1)
            loaded = fw > self.cfg.wheel_load_threshold
            support = loaded.float().sum(dim=1)
            # d17a (flat-multicmd v2, 2026-11-30): the old command gate was
            # |cmd_x| > 0.05 only, so pure vy / wz commands (cmd_x ~ 0) never paid
            # ANY support reward. Generalised to "the command asks for motion":
            #   |cmd_xy| > 0.05  OR  |cmd_wz| > 0.05
            gate = ((cmd[:, :2].norm(dim=1) > 0.05) | (cmd[:, 2].abs() > 0.05)).float()
            # d17a: the d17 anti-farm gate was measured vx > support_gate_speed; a pure
            # vy/wz command has vx ~ 0, so it blocked the reward exactly where the
            # stepping gait is needed. Generalised to the actual body speed:
            #   sqrt(vx^2 + vy^2) + |wz| > support_gate_speed
            # (still refuses to pay support rewards while the robot is stalled in place)
            if self.cfg.support_gate_track > 0.0:
                # d17b/d17c: support rewards only while the COMMANDED motion is
                # actually tracked -- xy velocity AND yaw rate. Without the yaw
                # term a pure wz command (cmd_xy=0) could farm support3 by standing
                # still on 4 wheels (lin_err ~ 0), which is the same failure mode
                # as v2 in another direction.
                lin_err = torch.sqrt(((self.lin_vel_b[:, :2] - cmd[:, :2]) ** 2).sum(dim=1))
                ang_err = (self.ang_vel_b[:, 2] - cmd[:, 2]).abs()
                move_gate = ((lin_err < self.cfg.support_gate_track)
                             & (ang_err < self.cfg.support_gate_track)).float()
            elif self.cfg.support_gate_speed > 0.0:
                # d17a fallback: pay while the body actually moves (any direction)
                speed = torch.sqrt(self.lin_vel_b[:, 0] ** 2 + self.lin_vel_b[:, 1] ** 2) \
                    + self.ang_vel_b[:, 2].abs()
                move_gate = (speed > self.cfg.support_gate_speed).float()
            else:
                move_gate = torch.ones_like(gate)

            if self.cfg.support_gate_progress > 0.0:
                # d17d (flat-multicmd v4 lesson, 2026-12-01): a pure error gate still
                # pays support3 for "barely moving" when the command is small (e.g.
                # vy=0.20, standing-still error 0.20 < gate 0.30). Require an actual
                # progress floor in the commanded direction: projected xy speed >=
                # progress * |cmd_xy| (and |yaw rate| >= progress * |cmd_wz|).
                cmd_xy = cmd[:, :2]
                cmd_speed = cmd_xy.norm(dim=1)
                v_xy = self.lin_vel_b[:, :2]
                proj = (v_xy * cmd_xy).sum(dim=1) / cmd_speed.clamp_min(1e-3)
                xy_gate = (proj >= self.cfg.support_gate_progress * cmd_speed).float()
                cmd_wz = cmd[:, 2].abs()
                yaw_gate = (self.ang_vel_b[:, 2].abs()
                            >= self.cfg.support_gate_progress * cmd_wz).float()
                floor_gate = torch.where(cmd_speed > 0.05, xy_gate,
                                         torch.ones_like(xy_gate))
                floor_gate = floor_gate * torch.where(cmd_wz > 0.05, yaw_gate,
                                                      torch.ones_like(yaw_gate))
                move_gate = move_gate * floor_gate

            def r_support3():
                return (support >= 3).float() * gate * move_gate

            def r_airborne():
                # official gait allows brief 2-wheel support transitions (front/rear pair),
                # so only penalise true flight (0 wheels) and single-wheel support.
                return ((support == 0).float() * 2.0 + (support == 1).float()) * gate

            def r_same_axle_lift():
                front_both = (~loaded[:, 0]) & (~loaded[:, 1])
                rear_both = (~loaded[:, 2]) & (~loaded[:, 3])
                return (front_both.float() + rear_both.float()) * gate * move_gate

            def r_diagonal_gait():
                d1 = loaded[:, 0] & loaded[:, 3] & (~loaded[:, 1]) & (~loaded[:, 2])
                d2 = loaded[:, 1] & loaded[:, 2] & (~loaded[:, 0]) & (~loaded[:, 3])
                return (d1 | d2).float() * gate * move_gate

            def r_support2():
                return (support == 2).float() * gate * move_gate

        fns = {
            "tracking_lin_vel": r_tracking_lin_vel, "tracking_ang_vel": r_tracking_ang_vel,
            "lin_vel_z": r_lin_vel_z, "ang_vel_xy": r_ang_vel_xy, "orientation": r_orientation,
            "base_height": r_base_height, "hip_default": r_hip_default,
            "stand_still": r_stand_still, "collision": r_collision,
            "feet_stumble": r_feet_stumble, "action_rate": r_action_rate,
            "torques": r_torques, "dof_vel": r_dof_vel, "dof_acc": r_dof_acc,
            "run_still": r_run_still,
        }
        if self.cfg.step_rewards:
            fns.update({
                "feet_air_time": r_feet_air_time,
                "feet_air_time_variance": r_feet_air_time_variance,
                "feet_height_air": r_feet_height_air,
                "feet_gait": r_feet_gait,
            })
        if self.cfg.stair_rewards:
            fns.update({
                "supported_stair_progress": r_supported_stair_progress,
                "stair_stall": r_stair_stall,
                "wheel_contact_loss": r_wheel_contact_loss,
            })
            if self.cfg.body_shape_scale != 0.0:
                fns["stair_body_progress"] = r_stair_body_progress
            if getattr(self.cfg, "stair_process_gate", False):
                def r_stair_process_good():
                    comp, on_stairs = self._stair_process_masks()
                    fwd = (self.command[:, 0].abs() > 0.1).float()
                    return comp * on_stairs * fwd

                def r_stair_process_bad():
                    comp, on_stairs = self._stair_process_masks()
                    fwd = (self.command[:, 0].abs() > 0.1).float()
                    return (1.0 - comp) * on_stairs * fwd

                fns["stair_process_good"] = r_stair_process_good
                fns["stair_process_bad"] = r_stair_process_bad
            if self.cfg.stair_posture_scale != 0.0:
                def r_stair_posture():
                    return self._stair_posture()

                fns["stair_posture"] = r_stair_posture
            if getattr(self.cfg, "stair_hip_band_scale", 0.0) != 0.0:
                def r_stair_hip_band():
                    return self._stair_hip_band()

                fns["stair_hip_band"] = r_stair_hip_band
            # d17n official-gait constraints
            if getattr(self.cfg, "stair_leg_band_scale", 0.0) != 0.0:
                def r_stair_leg_band():
                    return self._stair_leg_band()

                fns["stair_leg_band"] = r_stair_leg_band
            if getattr(self.cfg, "stair_deep_squat_scale", 0.0) != 0.0:
                def r_stair_deep_squat():
                    return self._stair_deep_squat()

                fns["stair_deep_squat"] = r_stair_deep_squat
            if getattr(self.cfg, "stair_wheel_roll_scale", 0.0) != 0.0:
                def r_stair_wheel_roll():
                    return self._stair_wheel_roll()

                fns["stair_wheel_roll"] = r_stair_wheel_roll
            if getattr(self.cfg, "stair_step_freq_scale", 0.0) != 0.0:
                def r_stair_step_freq():
                    return self._stair_step_freq()

                fns["stair_step_freq"] = r_stair_step_freq
            if self.cfg.leg_default_scale != 0.0:
                def r_leg_default():
                    # URDF order: thigh [1,5,9,13], calf [2,6,10,14]
                    ti = [1, 5, 9, 13]
                    ci = [2, 6, 10, 14]
                    dev = ((q[:, ti] - self.q_default[ti]).abs().sum(dim=1)
                           + (q[:, ci] - self.q_default[ci]).abs().sum(dim=1))
                    roots = tensor(self.robot.data.root_pos_w) - tensor(self.terrain.env_origins)
                    flat = (roots[:, 2] <= 0.10).float()
                    return dev * flat

                fns["leg_default"] = r_leg_default
        if self.cfg.support_rewards:
            fns.update({
                "support3": r_support3,
                "airborne": r_airborne,
                "same_axle_lift": r_same_axle_lift,
                "diagonal_gait": r_diagonal_gait,
                "support2": r_support2,
            })
        # d17r lateral-command decoupling (independent of stair/support switches)
        if getattr(self.cfg, "lateral_clean_scale", 0.0) != 0.0:
            def r_lateral_clean():
                return self._lateral_clean()

            fns["lateral_clean"] = r_lateral_clean
        # d18a official-posture reward set
        if getattr(self.cfg, "official_tilt_scale", 0.0) != 0.0:
            def r_official_tilt():
                return self._official_tilt()

            fns["official_tilt"] = r_official_tilt
        if getattr(self.cfg, "official_roll_scale", 0.0) != 0.0:
            def r_official_roll():
                return self._official_roll()

            fns["official_roll"] = r_official_roll
        if getattr(self.cfg, "official_upright_scale", 0.0) != 0.0:
            def r_official_upright():
                return self._official_upright()

            fns["official_upright"] = r_official_upright
        if getattr(self.cfg, "official_posture_max_scale", 0.0) != 0.0:
            def r_official_posture_max():
                return self._official_posture_max()

            fns["official_posture_max"] = r_official_posture_max
        if getattr(self.cfg, "lift_bonus_scale", 0.0) != 0.0:
            def r_lift_bonus():
                return self._lift_bonus()

            fns["lift_bonus"] = r_lift_bonus
        if getattr(self.cfg, "stair_root_floor_scale", 0.0) != 0.0:
            def r_stair_root_floor():
                return self._stair_root_floor()

            fns["stair_root_floor"] = r_stair_root_floor
        if getattr(self.cfg, "stair_pitch_band_scale", 0.0) != 0.0:
            def r_stair_pitch_band():
                return self._stair_pitch_band()

            fns["stair_pitch_band"] = r_stair_pitch_band
        if getattr(self.cfg, "stair_nose_up_scale", 0.0) != 0.0:
            def r_stair_nose_up():
                return self._stair_nose_up()

            fns["stair_nose_up"] = r_stair_nose_up
        if getattr(self.cfg, "stair_ref_track_scale", 0.0) != 0.0:
            def r_stair_ref_track():
                return self._stair_ref_track()

            fns["stair_ref_track"] = r_stair_ref_track
        total = torch.zeros(self.n, device=self.dev)
        self.last_terms = {}
        for name, fn in fns.items():
            rew = fn() * self.reward_scales[name]
            self.last_terms[name] = rew.detach()
            self.episode_sums[name] += rew
            total += rew
        floor = self.cfg.clip_min
        if C.ONLY_POSITIVE_REWARDS and floor >= 0.0:
            floor = 0.0
        if (self.cfg.single_step or self.cfg.riser_practice) and self.cfg.stair_rewards:
            total += self._wheel_lift_reward()
        if self.cfg.stair_overspeed_scale > 0:
            speed_limit = self.command[:, 0].abs() + 0.15
            speed = self.lin_vel_b[:, 0]
            if self.cfg.forward_stair_commands:
                speed = tensor(self.robot.data.root_lin_vel_w)[:, :2].norm(dim=1)
            overspeed = (speed - speed_limit).clamp_min(0)
            total -= self.cfg.stair_overspeed_scale * self.step_dt * overspeed.square()
        if self.cfg.stair_top_support_scale > 0 or self.cfg.stair_top_hold_bonus > 0:
            feet = tensor(self.robot.data.body_pos_w)[:, self.foot_body_ids]
            relative = feet - tensor(self.terrain.env_origins)[:, None, :]
            levels = self.terrain.terrain_levels.float() / (
                self.terrain.terrain_origins.shape[0] - 1)
            height = self.cfg.single_step_min + levels * (
                self.cfg.single_step_max - self.cfg.single_step_min)
            top_x = 1.3 + (self.cfg.single_step_n - 1) * self.cfg.step_tread
            top_z = height[:, None] * self.cfg.single_step_n + 0.086
            supported = ((relative[:, :, 0] >= top_x + 0.05)
                         & ((relative[:, :, 2] - top_z).abs() <= 0.03)
                         & (self.contact[:, self.foot_bodies, 2] > 5.0))
            support_fraction = supported.float().mean(dim=1)
            stable = (-self.grav[:, 2] > 0.94) & (self.ang_vel_b.norm(dim=1) < 1.0)
            # Partial support provides a gradient and the all-wheel term
            # makes completing the transfer more valuable.
            support = support_fraction.square() + supported.all(dim=1).float()
            total += self.step_dt * self.cfg.stair_top_support_scale * support * stable
            if self.cfg.stair_top_hold_bonus > 0:
                ground_speed = tensor(self.robot.data.root_lin_vel_w)[:, :2].norm(dim=1)
                all_loaded = stable & supported.all(dim=1)
                hold = all_loaded & (ground_speed <= self.command[:, 0].abs() + 0.15)
                self.top_hold_time = torch.where(
                    hold, (self.top_hold_time + self.step_dt).clamp_max(0.5), 0.0)
                previous_best = self.best_top_hold_time
                self.best_top_hold_time = torch.maximum(previous_best, self.top_hold_time)
                # Reward a new longest unbroken hold once per episode.
                improvement = (self.best_top_hold_time.square() - previous_best.square()) / 0.25
                if self.cfg.qualify_top_hold:
                    full_flight_peak = self.flight_peak_speed.amax(dim=1)
                    excess = (full_flight_peak - self.command[:, 0].abs() - 0.15).clamp_min(0)
                    improvement *= torch.exp(-60.0 * excess.square())
                total += self.cfg.stair_top_hold_bonus * improvement
        if self.cfg.wheel_saturation_scale > 0:
            total -= self.cfg.wheel_saturation_scale * self.step_dt * self.wheel_saturation_cost
        total = torch.clip(total, min=floor)
        if (self.cfg.stair_peak_speed_cost > 0 or self.cfg.stair_transfer_speed_cost > 0
                or self.cfg.stair_top_approach_speed_cost > 0
                or self.cfg.stair_loaded_wheel_drive_cost > 0
                or self.cfg.stair_overspeed_burst_cost > 0):
            root_x = tensor(self.robot.data.root_pos_w)[:, 0] - self.terrain.env_origins[:, 0]
            last_riser = 1.3 + (self.cfg.single_step_n - 1) * self.cfg.step_tread
            in_climb = (root_x >= 1.3 - 0.55) & (root_x <= last_riser + 0.35)
            speed = tensor(self.robot.data.root_lin_vel_w)[:, :2].norm(dim=1)
            old_peak = self.climb_peak_ground_speed
            self.climb_peak_ground_speed = torch.maximum(
                old_peak, torch.where(in_climb, speed, 0.0))
            limit = self.command[:, 0].abs() + 0.15
            peak_increase = (self.climb_peak_ground_speed - limit).clamp_min(0)
            peak_increase -= (old_peak - limit).clamp_min(0)
            total -= self.cfg.stair_peak_speed_cost * peak_increase
            if self.cfg.stair_loaded_wheel_drive_cost > 0:
                loaded = self.contact[:, self.foot_bodies, 2] > 15
                # Estimate positive wheel drive from velocity error and signed wheel speed.
                # Do not penalize braking torque or restrict the learned swing action.
                wheel_power = (self.torques[:, C.FOOT_IDX] * self.dq[:, C.FOOT_IDX]).clamp_min(0)
                power = (wheel_power * loaded).sum(dim=1) / 100.0
                excess = (speed - self.command[:, 0].abs() - 0.08).clamp_min(0)
                total -= self.cfg.stair_loaded_wheel_drive_cost * self.step_dt * power * excess * in_climb
            if self.cfg.stair_top_approach_speed_cost > 0:
                near_top = (root_x >= last_riser - 0.55) & (root_x <= last_riser + 0.35)
                excess = (speed - self.command[:, 0].abs() - 0.08).clamp_min(0)
                total -= self.cfg.stair_top_approach_speed_cost * self.step_dt * excess * near_top
            if self.cfg.stair_transfer_speed_cost > 0 or self.cfg.stair_overspeed_burst_cost > 0:
                # Penalize acceleration bursts during 0–2-wheel support while
                # allowing slow forward drive and normal support exchanges.
                bearing_count = (self.contact[:, self.foot_bodies, 2] > 15).sum(dim=1)
                soft_limit = self.command[:, 0].abs() + 0.08
                previous_excess = (self.previous_climb_ground_speed - soft_limit).clamp_min(0)
                excess_gain = ((speed - soft_limit).clamp_min(0) - previous_excess).clamp_min(0)
                transfer = in_climb & (bearing_count < 3) & (self.episode_length_buf > 1)
                total -= self.cfg.stair_transfer_speed_cost * excess_gain * transfer
                valid_burst = in_climb & (self.episode_length_buf > 1)
                total -= self.cfg.stair_overspeed_burst_cost * excess_gain * valid_burst
                self.previous_climb_ground_speed = speed
        # d21: 30% flat mix -- flat tasks pay posture/tracking rewards that are not
        # comparable to stair rewards; scale the flat-env total reward down so the
        # stair gradient is not diluted (v89 lost the climb skill by ~iter 2600).
        if getattr(self.cfg, "flat_reward_scale", 1.0) != 1.0:
            flat = self.col_is_flat[self.terrain.terrain_types]
            total = torch.where(flat, total * float(self.cfg.flat_reward_scale), total)
        self.last_dq = self.dq.clone()
        self.last_last_actions = self.last_actions.clone()
        self.last_actions = self.actions.clone()
        self.common_step += 1
        return total

    def _wheel_contact(self):
        """P0 unified wheel-contact state.

        EMA 40 ms, three-axis magnitude for unload, vertical-dominant bearing
        for support, face test for lateral wall push.  Training and eval should
        use the same definitions; this helper is the single source of truth.
        """
        f = self.contact[:, self.foot_bodies, :]
        self.force_lp = 0.67 * self.force_lp + 0.33 * f
        mag = self.force_lp.norm(dim=-1)
        fz = self.force_lp[..., 2]
        fxy = self.force_lp[..., :2].norm(dim=-1)
        bearing = (fz > 20.0) & (fz > 2.0 * fxy)
        face = (fxy > 15.0) & (fxy > 2.5 * fz.abs())
        unload_raw = (mag < 12.0) & (fz < 8.0)
        self.unload_run = torch.where(
            unload_raw, self.unload_run + 1.0, torch.zeros_like(self.unload_run))
        unloaded = self.unload_run >= 2.0
        return mag, fz, fxy, bearing, face, unloaded

    def _wheel_lift_reward(self):
        feet = tensor(self.robot.data.body_pos_w)[:, self.foot_body_ids]
        relative = feet - tensor(self.terrain.env_origins)[:, None, :]
        x, z = relative[:, :, 0], relative[:, :, 2]
        tread = self.cfg.step_tread
        level = (torch.floor((x - 1.3) / tread) + 1).clamp(0, self.cfg.single_step_n)
        distance = 1.3 + level * tread - x
        difficulty = self.terrain.terrain_levels.float() / (self.terrain.terrain_origins.shape[0] - 1)
        height = self.cfg.single_step_min + difficulty * (self.cfg.single_step_max - self.cfg.single_step_min)
        clearance = (z - 0.086 - level * height[:, None]).clamp_min(0)
        clearance = torch.minimum(clearance, height[:, None] + 0.01)
        gain = (clearance - self.previous_wheel_clearance).clamp(-0.025, 0.025)
        self.previous_wheel_clearance = clearance
        near = (distance >= 0.086) & (distance <= 0.25) & (level < self.cfg.single_step_n)
        mag, normal, fxy, bearing, face, unloaded = self._wheel_contact()
        # P0: support = at least two vertical-dominant bearings, not 3 z-force wheels
        supported = bearing.sum(dim=1, keepdim=True) >= 2
        # P0: remember how far this wheel actually rose, to gate landing credit
        self.wheel_u = torch.maximum(
            self.wheel_u,
            (clearance / height[:, None].clamp_min(1e-3)).clamp(0.0, 1.0))
        lift = near & unloaded & supported & (self.episode_length_buf[:, None] > 1)
        effort = self.torques[:, C.FOOT_IDX].abs()
        wheel_speed = self.dq[:, C.FOOT_IDX]
        speed = wheel_speed.abs() * 0.086
        stall = near & (effort > 13) & (speed < 0.1) & (self.command[:, :1] > 0.1)
        spin = near & unloaded & (speed > 2)
        if self.cfg.riser_practice:
            # One-time clearance credit per wheel on the (first) training riser.
            # d17f: geometry is parameterised so this works on the real measured
            # staircase too (practice_x0=1.0, tread=0.30, height=0.17).
            px0 = float(self.cfg.practice_x0)
            ptread = float(self.cfg.practice_tread)
            pheight = torch.full((x.shape[0], 1), float(self.cfg.practice_height),
                                 device=x.device, dtype=x.dtype)
            plevel = (torch.floor((x - px0) / ptread) + 1).clamp_min(0)
            pdistance = px0 + plevel * ptread - x
            pclear = (z - 0.086 - plevel * pheight).clamp_min(0)
            pclear = torch.minimum(pclear, pheight + 0.01)
            before_face = (pdistance >= 0.02) & (pdistance <= 0.32) & (plevel == 0)
            practice = before_face & unloaded & supported & (self.command[:, :1] > 0.1)
            credit = torch.where(practice, pclear, self.best_practice_clearance)
            gain = (credit - self.best_practice_clearance).clamp_min(0)
            self.best_practice_clearance = torch.maximum(self.best_practice_clearance, credit)
            lift = practice
            if not self.cfg.single_step:
                # practice on a general terrain (real course tile): the stall/spin
                # masks below use single-step geometry -> disable them here.
                stall = torch.zeros_like(stall)
                spin = torch.zeros_like(spin)
        if self.cfg.flight_practice:
            riser = torch.arange(self.cfg.single_step_n, device=self.dev)
            dx = (x[:, :, None] - (1.3 + riser * tread))
            reward_quality = 1.0
            riser_peak_cost = 0.0
            if self.cfg.qualify_flight_speed:
                root_x = tensor(self.robot.data.root_pos_w)[:, 0] - self.terrain.env_origins[:, 0]
                root_dx = root_x[:, None] - (1.3 + riser * tread)
                measured = tensor(self.robot.data.root_lin_vel_w)[:, :2].norm(dim=1)
                in_window = (root_dx >= -0.55) & (root_dx <= 0.35)
                speed_sample = torch.where(in_window, measured[:, None], 0.0)
                previous_peak = self.flight_peak_speed
                self.flight_peak_speed = torch.maximum(previous_peak, speed_sample)
                overspeed = (self.flight_peak_speed - self.command[:, :1].abs() - 0.15).clamp_min(0)
                # Retain some learning signal for earlier policies that still rush.
                reward_quality = (0.10 + 0.90 * torch.exp(-16.0 * overspeed.square()))[:, None, :]
                if self.cfg.flight_riser_peak_cost > 0:
                    previous_excess = (previous_peak - self.command[:, :1].abs() - 0.15).clamp_min(0)
                    increments = (overspeed - previous_excess).clamp_min(0)
                    # Windows overlap, so charge a peak increase once per step.
                    riser_peak_cost = self.cfg.flight_riser_peak_cost * increments.amax(dim=1)
            floor = height[:, None, None] * riser + 0.086
            rise = (z[:, :, None] - floor).clamp_min(0)
            rise = torch.minimum(rise, height[:, None, None] + 0.01)
            ready = torch.cat((torch.ones_like(self.flight_landed[:, :, :1]),
                               self.flight_landed[:, :, :-1]), dim=2)
            lifting = ((dx >= -0.30) & (dx <= -0.02) & ready
                       & unloaded[:, :, None] & supported[:, :, None])
            if self.cfg.flight_check_leg_retraction:
                base_pos = tensor(self.robot.data.root_pos_w)
                base_quat = tensor(self.robot.data.root_quat_w)[:, None, :].expand(-1, 4, -1)
                wheel_height_b = quat_apply_inverse(base_quat, feet - base_pos[:, None, :])[:, :, 2]
                self.flight_bearing_height = torch.where(
                    bearing, wheel_height_b, self.flight_bearing_height)
                self.flight_has_bearing |= bearing
                retraction = (wheel_height_b - self.flight_bearing_height).clamp_min(0)
                # Reject pure chassis heave while retaining modest knee/hip motion.
                rise = torch.minimum(rise, 2.0 * retraction[:, :, None])
                lifting &= self.flight_has_bearing[:, :, None]
            credit = torch.where(lifting, rise, self.flight_clearance)
            previous_clearance = self.flight_clearance
            lift_gain = (credit - previous_clearance).clamp_min(0)
            self.flight_clearance = torch.maximum(previous_clearance, credit)
            on_tread = ((dx >= 0.05) & ((z[:, :, None] - floor - height[:, None, None]).abs() <= 0.025)
                        & (normal[:, :, None] > 10) & (-self.grav[:, 2:3, None] > 0.90))
            on_tread[:, :, :-1] &= dx[:, :, :-1] < tread
            old_landed = self.flight_landed
            self.flight_landed = old_landed | (on_tread & ready)
            # P0: remove the same-axle pair double payment and gate the
            # landing credit on an actual per-riser rise (flight_clearance).
            newly = (self.flight_landed & ~old_landed).float()
            required_rise = (height[:, None, None] - 0.02).clamp_min(0.02)
            if self.cfg.flight_full_height_landing:
                required_rise = height[:, None, None]
            lifted = self.flight_clearance >= required_rise
            lifted_land = lifted.float()
            per_wheel = 0.10 + 0.25 * lifted_land
            riser_reward = 6.0 * lift_gain + newly * per_wheel
            if self.cfg.flight_lift_landing_scale > 0:
                newly_landed = self.flight_landed & ~old_landed
                # Require meaningful unloaded rise before the wheel supports
                # weight on this tread.
                lifted_landing = newly_landed & lifted
                riser_reward += self.cfg.flight_lift_landing_scale * lifted_landing
            if self.cfg.flight_landing_dwell_bonus > 0:
                stable_tread = on_tread & ready & bearing[:, :, None]
                self.flight_landing_ticks = torch.where(
                    stable_tread, (self.flight_landing_ticks + 1).clamp_max(3), 0)
                confirmed = self.flight_landing_ticks >= 3
                first_dwell = confirmed & ~self.flight_landing_confirmed
                self.flight_landing_confirmed |= confirmed
                riser_reward += self.cfg.flight_landing_dwell_bonus * first_dwell * lifted_land
            if self.cfg.flight_balanced_lift_scale > 0:
                # Credit only new progress in the least-raised wheel on each riser.
                step_height = height[:, None]
                previous_min = torch.minimum(previous_clearance.amin(dim=1), step_height)
                current_min = torch.minimum(self.flight_clearance.amin(dim=1), step_height)
                balanced_gain = (current_min - previous_min) / step_height.clamp_min(1e-3)
                riser_reward = riser_reward + 0.25 * self.cfg.flight_balanced_lift_scale * balanced_gain[:, None, :]
            return ((riser_reward * reward_quality).sum(dim=(1, 2)) - riser_peak_cost
                    - self.step_dt * (0.5 * stall.float().mean(dim=1)
                                      + 0.25 * spin.float().mean(dim=1)))
        paired_landing = torch.zeros(self.n, device=self.dev)
        if self.cfg.paired_riser_practice:
            # P0: bearing = vertical-dominant support; landing credit is gated
            # on the wheel actually rising first (wheel_u), and the old
            # same-axle pair bonus is removed (it double-paid the same landing).
            loaded = ((x >= 1.35) & ((z - height[:, None] - 0.086).abs() <= 0.025)
                      & bearing & (-self.grav[:, 2:3] > 0.90))
            old_landed = self.practice_landed
            self.practice_landed = old_landed | loaded
            newly = (self.practice_landed & ~old_landed).float()
            per_wheel = torch.where(self.wheel_u >= 0.5, 0.35, 0.10)
            paired_landing = (newly * per_wheel).sum(1)
        scale = 24.0 if self.cfg.riser_practice else 8.0
        return paired_landing + scale * (gain * lift).mean(dim=1) - self.step_dt * (
            0.5 * stall.float().mean(dim=1) + 0.25 * spin.float().mean(dim=1))

    # ------------------------------------------------------------------ dones
    def _get_dones(self):
        # use the current physics state for termination + terminal critic,
        # not the previous reward pass's cached q/dq
        self._refresh()
        base_f = self.contact[:, self.base_body, :].norm(dim=-1)
        dead = base_f > 1.0
        # P0: early-stop the "wheel pinned on the riser, no progress" deadlock
        # so a 20 s episode does not spend ~850 steps in one failed attempt.
        root_rel = tensor(self.robot.data.root_pos_w)[:, 0] - tensor(self.terrain.env_origins)[:, 0]
        near_face = (root_rel > 0.70) & (root_rel < 1.25)
        wheel_tau = self.torques[:, C.FOOT_IDX].abs().amax(dim=1)
        speed = self.lin_vel_b[:, 0].abs()
        stuck = near_face & (wheel_tau > 13.0) & (speed < 0.05) & (self.command[:, 0] > 0.1)
        self.stuck_steps = torch.where(stuck, self.stuck_steps + 1.0,
                                       torch.zeros_like(self.stuck_steps))
        dead = dead | (self.stuck_steps > self.cfg.stuck_steps_limit)
        if self.cfg.stair_speed_gate > 0.0:
            root_speed = tensor(self.robot.data.root_lin_vel_w)[:, :2].norm(dim=1)
            on_climb = root_rel > 0.70
            over = on_climb & (root_speed > (self.command[:, 0].abs() + self.cfg.stair_speed_gate))
            self.speed_gate_steps = torch.where(over, self.speed_gate_steps + 1.0,
                                                torch.zeros_like(self.speed_gate_steps))
            dead = dead | (self.speed_gate_steps > 10.0)
        timeout = self.episode_length_buf >= self.max_episode_length - 1
        if self.cfg.tile_timeout:
            pos = tensor(self.robot.data.root_pos_w)[:, :2] - self.terrain.env_origins[:, :2]
            half_x, half_y = (v / 2 for v in self.cfg.scene.terrain.terrain_generator.size)
            timeout |= (pos[:, 0].abs() >= half_x) | (pos[:, 1].abs() >= half_y)
        self.terminal_critic = self._make_critic(self._frame())
        return dead, timeout

    # ------------------------------------------------------------------ reset
    def _sample_commands(self, ids, resample=True):
        if not resample:
            return
        n = len(ids)
        if n == 0:
            return
        cmd = torch.zeros(n, 4, device=self.dev)
        # d19: 70/30 stair+flat mix. Stair envs get forward-only commands in the
        # factory speed band; flat envs get the full vx/vy/wz multi-command.
        if getattr(self.cfg, "stair_flat_mix", False):
            flat_env = self.col_is_flat[self.terrain.terrain_types[ids]]
            st = ~flat_env
            nst = int(st.sum().item())
            nfl = int(flat_env.sum().item())
            if nst > 0:
                cmd[st, 0] = (torch.rand(nst, device=self.dev)
                              * (self.cfg.stair_cmd_max - self.cfg.stair_cmd_min)
                              + self.cfg.stair_cmd_min)
                cmd[st, 1] = 0.0
                cmd[st, 3] = 0.0
            if nfl > 0:
                if self.cfg.cmd_vx_range is not None:
                    lo, hi = self.cfg.cmd_vx_range
                else:
                    lo, hi = -0.4, 0.4
                cmd[flat_env, 0] = torch.rand(nfl, device=self.dev) * (hi - lo) + lo
                cmd[flat_env, 1] = ((torch.rand(nfl, device=self.dev) * 2 - 1.0)
                                    * self.cmd_ranges["lin_vel_y"][1])
                cmd[flat_env, 3] = ((torch.rand(nfl, device=self.dev) * 2 - 1.0)
                                    * C.CMD_RANGES["heading"][1])
            small = cmd[:, :2].norm(dim=1) > 0.2
            cmd[:, :2] = cmd[:, :2] * small[:, None]
            self.command[ids] = cmd
            return
        if self.cfg.cmd_vx_range is not None:
            lo, hi = self.cfg.cmd_vx_range
            cmd[:, 0] = torch.rand(n, device=self.dev) * (hi - lo) + lo
        else:
            cmd[:, 0] = torch.rand(n, device=self.dev) * 2 - 1.0
        if self.cfg.forward_stair_commands:
            self.command[ids] = cmd
            return
        cmd[:, 1] = (torch.rand(n, device=self.dev) * 2 - 1.0) * self.cmd_ranges["lin_vel_y"][1]
        cmd[:, 3] = (torch.rand(n, device=self.dev) * 2 - 1.0) * C.CMD_RANGES["heading"][1]

        # d17e: forward-only command mix (fine-tune a stair-capable policy without
        # losing the climb skill); these envs get vx in [0.20, 0.50], vy=0, heading=0
        fwd = torch.zeros(n, dtype=torch.bool, device=self.dev)
        if self.cfg.cmd_mix_forward > 0.0:
            fwd = torch.rand(n, device=self.dev) < self.cfg.cmd_mix_forward
            nf = int(fwd.sum().item())
            if nf > 0:
                cmd[fwd, 0] = torch.rand(nf, device=self.dev) * 0.30 + 0.20
                cmd[fwd, 1] = 0.0
                cmd[fwd, 3] = 0.0

        # d17h: lateral-only and yaw-only command mixes (disjoint with forward mix)
        lat = torch.zeros(n, dtype=torch.bool, device=self.dev)
        yaw_only = torch.zeros(n, dtype=torch.bool, device=self.dev)
        if self.cfg.cmd_mix_lateral > 0.0:
            lat = (torch.rand(n, device=self.dev) < self.cfg.cmd_mix_lateral) & (~fwd)
            nl = int(lat.sum().item())
            if nl > 0:
                sgn = torch.where(torch.rand(nl, device=self.dev) < 0.5,
                                  -torch.ones(nl, device=self.dev),
                                  torch.ones(nl, device=self.dev))
                cmd[lat, 0] = 0.0
                cmd[lat, 1] = sgn * (0.10 + torch.rand(nl, device=self.dev) * 0.20)
                cmd[lat, 3] = 0.0
        if self.cfg.cmd_mix_yaw > 0.0:
            yaw_only = (torch.rand(n, device=self.dev) < self.cfg.cmd_mix_yaw) & (~fwd) & (~lat)
            ny = int(yaw_only.sum().item())
            if ny > 0:
                sgn = torch.where(torch.rand(ny, device=self.dev) < 0.5,
                                  -torch.ones(ny, device=self.dev),
                                  torch.ones(ny, device=self.dev))
                cmd[yaw_only, 0] = 0.0
                cmd[yaw_only, 1] = 0.0
                cmd[yaw_only, 3] = sgn * (0.15 + torch.rand(ny, device=self.dev) * 0.25)

        # upstream :497-503 -- envs with index < 20% get the curriculum vx; their vy is zeroed
        high = (ids < (self.n * C.HIGH_VEL_FRACTION)) & (~fwd) & (~lat) & (~yaw_only)
        hid = ids[high]
        if len(hid) > 0 and self.cfg.cmd_vx_range is None:
            lo, hi = self.cmd_ranges["lin_vel_x"]
            cmd[high, 0] = torch.rand(len(hid), device=self.dev) * (hi - lo) + lo
            cmd[high, 1] = cmd[high, 1] * (cmd[high, 0].abs() < 1.0).float()
        # upstream :506 -- small commands are zeroed
        small = cmd[:, :2].norm(dim=1) > 0.2
        cmd[:, :2] = cmd[:, :2] * small[:, None]
        self.command[ids] = cmd

    def _update_heading(self):
        if self.cfg.forward_stair_commands:
            return
        # upstream: commands[:,2] = clip(0.5 * wrap(heading - yaw), -2, 2)
        d = self.robot.data
        qw = tensor(d.root_quat_w)
        x, y, z, w = qw[:, 0], qw[:, 1], qw[:, 2], qw[:, 3]
        yaw = torch.atan2(2.0 * (w * z + x * y), 1.0 - 2.0 * (y * y + z * z))
        err = self.command[:, 3] - yaw
        err = (err + math.pi) % (2 * math.pi) - math.pi
        wz = torch.clip(C.HEADING_GAIN * err, -C.HEADING_CLIP, C.HEADING_CLIP)
        if getattr(self.cfg, "stair_flat_mix", False):
            # d20: keep the original stair control loop (no heading feedback on
            # stair tiles); only flat tiles use the yaw command.
            flat = self.col_is_flat[self.terrain.terrain_types]
            wz = torch.where(flat, wz, torch.zeros_like(wz))
        self.command[:, 2] = wz

    def _reset_idx(self, env_ids):
        if env_ids is None:
            env_ids = torch.arange(self.n, device=self.dev)
        if len(env_ids) == 0:
            return
        # episode log (upstream extras['episode'] -> TensorBoard 'Episode/rew_*')
        ep_len = torch.clamp(self.episode_length_buf[env_ids].float(), min=1.0)
        ep = {}
        for k, v in self.episode_sums.items():
            ep[f"rew_{k}"] = float((v[env_ids] / ep_len / self.step_dt).mean())
        if self.terrain is not None and self.terrain.cfg.terrain_type == "generator":
            ep["terrain_level"] = float(self.terrain.terrain_levels.float().mean())
        ep["max_command_x"] = float(self.cmd_ranges["lin_vel_x"][1])
        if self.cfg.stair_rewards:
            ep["stair_best_min"] = float(self.wheel_best[env_ids].min(dim=1).values.mean())
            ep["stair_best_mean"] = float(self.wheel_best[env_ids].mean())
            ep["stair_reached_1"] = float(
                (self.wheel_best[env_ids].min(dim=1).values >= 1).float().mean())
        if self.cfg.flight_practice:
            height = self.cfg.single_step_height
            landed = self.flight_landed[env_ids]
            required_rise = height if self.cfg.flight_full_height_landing else max(height - 0.02, 0.02)
            raised = self.flight_clearance[env_ids] >= required_rise
            ep["flight_wheel_landings"] = float(landed.sum(dim=(1, 2)).float().mean())
            ep["flight_wheel_lift_landings"] = float((landed & raised).sum(dim=(1, 2)).float().mean())
        if self.cfg.stair_top_hold_bonus > 0:
            ep["best_top_hold_seconds"] = float(self.best_top_hold_time[env_ids].mean())
        self.extras["episode"] = ep
        stair_mask = stair_up = stair_down = None
        if self.cfg.stair_rewards:
            base_f = self.contact[env_ids, self.base_body, :].norm(dim=-1)
            tilt = torch.rad2deg(torch.acos(torch.clamp(-self.grav[env_ids, 2], -1.0, 1.0)))
            failed = (base_f > 1.0) | (tilt > 60)
            mature = self.episode_length_buf[env_ids].float() * self.step_dt >= 0.8 * C.EPISODE_S
            if self.cfg.single_step:
                practiced = self.requested_dist[env_ids] >= 1.0
                completed = self.wheel_best[env_ids].min(dim=1).values >= 1.0
                up = practiced & completed & mature & ~failed
                down = practiced & (failed | (~completed)) & ~up
                stair_mask = torch.ones(len(env_ids), dtype=torch.bool, device=self.dev)
                stair_up, stair_down = up, down
            else:
                lv = self.terrain.terrain_levels[env_ids]
                req = torch.tensor(C.STAIR_REQUIRED, device=self.dev)[lv]
                practiced = self.requested_dist[env_ids] >= 2.0
                completed = self.wheel_best[env_ids].min(dim=1).values >= req
                up = practiced & completed & mature & ~failed
                down = practiced & (failed | (~completed)) & ~up
                types = self.terrain.terrain_types[env_ids]
                stair_mask = self.col_is_u[types] | self.col_is_d[types]
                stair_up = up & stair_mask
                stair_down = down & stair_mask
        super()._reset_idx(env_ids)
        if self.cfg.dr_friction_resample and not self.cfg.deterministic:
            try:
                self._resample_friction(env_ids)
            except Exception as e:                  # noqa: BLE001
                key = "friction_resample"
                if key not in self.dr_applied or not str(self.dr_applied[key]).startswith("FAILED"):
                    self.dr_applied[key] = f"FAILED_AT_RESET: {type(e).__name__}: {e}"
        d = self.robot.data
        q = self.q_default[None, :].expand(len(env_ids), 16) * (
            torch.rand(len(env_ids), 16, device=self.dev) * (C.DR["initial_joint_pos"][1] - C.DR["initial_joint_pos"][0])
            + C.DR["initial_joint_pos"][0])
        if self.cfg.reset_default_pose:
            q = self.q_default[None, :].expand(len(env_ids), 16).clone()
        q = q[:, self.inv_perm]                                     # back to Isaac order
        # dq is in the same (Isaac) joint order as q; zeros == HIMLoco parity.
        dq_reset = torch.zeros_like(q)
        if self.cfg.dr_reset_joint_vel and not self.cfg.deterministic:
            j = self.cfg.dr_reset_joint_vel_range
            dq_reset = (torch.rand(len(env_ids), 16, device=self.dev) * 2 - 1.0) * j
        self.robot.write_joint_state_to_sim(q, dq_reset, env_ids=env_ids)


        # terrain curriculum (upstream legged_robot.py:590-610):
        #   move up if walked > env_length/2, down if < 0.5 * commanded distance
        if self.cfg.fixed_level >= 0:
            self.terrain.terrain_levels[env_ids] = self.cfg.fixed_level
            self.terrain.env_origins[env_ids] = self.terrain.terrain_origins[
                self.cfg.fixed_level, self.terrain.terrain_types[env_ids]]
        elif self.terrain.cfg.terrain_type == "generator":
            pos = tensor(d.root_pos_w)[env_ids, :2]
            dist = torch.norm(pos - self.terrain.env_origins[env_ids, :2], dim=1)
            move_up = dist > (self.terrain.cfg.terrain_generator.size[0] / 2.0)
            cmd_dist = torch.norm(self.command[env_ids, :2], dim=1) * C.EPISODE_S * 0.5
            move_down = (dist < cmd_dist) & ~move_up
            if stair_mask is not None:
                move_up = torch.where(stair_mask, stair_up, move_up)
                move_down = torch.where(stair_mask, stair_down & ~stair_up, move_down)
            self.terrain.update_env_origins(env_ids, move_up, move_down)
        origins = self.terrain.env_origins[env_ids]

        pose = tensor(d.default_root_state)[env_ids].clone()
        pose[:, :3] += origins
        jitter = 0.0 if self.cfg.deterministic else C.DR["reset_xy_jitter"]
        pose[:, 0:2] += (torch.rand(len(env_ids), 2, device=self.dev) * 2 - 1.0) * jitter
        if self.cfg.riser_practice or self.cfg.flight_practice or self.cfg.practice_reset_only:
            pose[:, 0] += torch.empty(len(env_ids), device=self.dev).uniform_(0.15, 0.65)
        if self.cfg.paired_riser_practice or self.cfg.flight_practice or self.cfg.practice_reset_only:
            yaw = torch.empty(len(env_ids), device=self.dev).uniform_(-0.25, 0.25)
            # Isaac Lab 3 root pose writes use quaternion order (x, y, z, w).
            pose[:, 3:5] = 0
            pose[:, 5] = torch.sin(yaw / 2)
            pose[:, 6] = torch.cos(yaw / 2)
        pose[:, 2] = origins[:, 2] + C.RESET_Z
        self.robot.write_root_pose_to_sim(pose[:, :7], env_ids)
        vel_scale = 0.0 if self.cfg.deterministic else C.DR["reset_root_vel"]
        vel = (torch.rand(len(env_ids), 6, device=self.dev) * 2 - 1.0) * vel_scale
        self.robot.write_root_velocity_to_sim(vel, env_ids)

        self.actions[env_ids] = 0.0
        self.last_actions[env_ids] = 0.0
        self.last_last_actions[env_ids] = 0.0
        self.last_dq[env_ids] = 0.0
        self.dq[env_ids] = 0.0
        self.wheel_best[env_ids] = 0.0
        self.machine_best[env_ids] = 0.0
        self.last_contact[env_ids] = False
        self._scanned = False
        # do not let a persistent external wrench or its critic input survive a reset
        self.disturbance[env_ids] = 0.0
        try:
            z = torch.zeros(len(env_ids), 1, 3, device=self.dev)
            self.robot.set_external_force_and_torque(
                z, z, body_ids=[self.base_body_idx], env_ids=env_ids)
        except Exception:  # noqa: BLE001
            pass
        for buf in (self.requested_dist, self.moving_time, self.stair_progress,
                    self.stair_stall_pen, self.contact_loss, self.relief,
                    self.stair_body_prog):
            buf[env_ids] = 0.0
        self.phi_ready[env_ids] = False
        if self.cfg.flight_practice:
            self.flight_clearance[env_ids] = 0
            self.flight_landed[env_ids] = False
            self.flight_landing_ticks[env_ids] = 0
            self.flight_landing_confirmed[env_ids] = False
            self.flight_peak_speed[env_ids] = 0
            self.flight_bearing_height[env_ids] = 0
            self.flight_has_bearing[env_ids] = False
        self.top_hold_time[env_ids] = 0
        self.best_top_hold_time[env_ids] = 0
        self.practice_landed[env_ids] = False
        self.best_practice_clearance[env_ids] = 0
        self.previous_wheel_clearance[env_ids] = 0
        self.force_lp[env_ids] = 0
        self.unload_run[env_ids] = 0
        self.wheel_u[env_ids] = 0
        self.stuck_steps[env_ids] = 0
        self.speed_gate_steps[env_ids] = 0
        self.climb_peak_ground_speed[env_ids] = 0
        self.previous_climb_ground_speed[env_ids] = 0
        self._prev_loaded[env_ids] = False
        self._last_lift_step[env_ids] = -100000
        self._lift_start_step[env_ids] = -100000
        if self.cfg.randomize:
            m = len(env_ids)
            lo, hi = C.DR["kp"]
            self.Kp_fac[env_ids] = torch.rand(m, 1, device=self.dev) * (hi - lo) + lo
            lo, hi = C.DR["kd"]
            self.Kd_fac[env_ids] = torch.rand(m, 1, device=self.dev) * (hi - lo) + lo
        for k in self.episode_sums:
            self.episode_sums[k][env_ids] = 0.0
        if not self.cfg.freeze_commands:
            self._sample_commands(env_ids)
            self._update_heading()
        self._refresh()

