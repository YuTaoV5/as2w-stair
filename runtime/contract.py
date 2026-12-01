"""Upstream HIMLoco-for-Go2W contract, transcribed 1:1.

Every value carries a citation: file:line in
/root/gpufree-data/refs/HIMLoco-for-Go2W-ref/upstream/
Do NOT edit a value here without editing the citation.
"""
import os

# ---------------------------------------------------------------- observation
# legged_robot.py:251-257   ang_vel*0.25, gravity, cmd*[2,2,0.25], dof_err, dof_vel*0.05, last_action
FRAME = 57
# go2w_config.py:38-39
FRAME_PARTS = {"ang_vel": 3, "gravity": 3, "command": 3, "dof_err": 16, "dof_vel": 16, "last_action": 16}
HISTORY = 6                      # legged_robot.py:275  (newest frame first)
OBS_DIM = FRAME * HISTORY        # 342   go2w_config.py:39
# go2w_config.py:40  57 + 3 + 3 + 11*17 + 12
PRIV_DIM = FRAME + 3 + 3 + 11 * 17 + 12   # 262
NUM_ACTIONS = 16                 # go2w_config.py:42

OBS_SCALE = {"lin_vel": 2.0, "ang_vel": 0.25, "dof_pos": 1.0, "dof_vel": 0.05, "height": 5.0}  # config:189-194
COMMAND_SCALE = (2.0, 2.0, 0.25)  # legged_robot.py:705
CLIP_OBS = 100.0                 # config:195
CLIP_ACTIONS = 100.0             # config:196

# ------------------------------------------------------------------- noise
NOISE = {"dof_pos": 0.01, "dof_vel": 1.5, "lin_vel": 0.1, "ang_vel": 0.2,
         "gravity": 0.05, "height": 0.1, "level": 1.0}   # config:198-207

# ------------------------------------------------------------- action / PD
ACTION_SCALE = 0.25              # go2w_config.py:97
VEL_SCALE = 10.0                 # go2w_config.py:98
WHEEL_RADIUS_M = 0.086
KP_LEG = 55.0                    # decided: 40 * (27.512/19.523) = 56.4 -> 55
KD_LEG = 2.0
KP_WHEEL = 0.0
KD_WHEEL = 2.0
DECIMATION = 4                   # go2w_config.py:99
POLICY_DT = 0.02
PHYSICS_DT = 0.005               # config:216
EPISODE_S = 20.0                 # config:43
MAX_EPISODE_STEPS = int(EPISODE_S / POLICY_DT)   # 1000
DELAY_SUBSTEPS = True            # legged_robot.py:91-95 (uniform over decimation)

# ---------------------------------------------------------------- rewards
# go2w_config.py:117-141 ; scale is multiplied by dt in legged_robot.py:772
REWARD_SCALES = {
    "tracking_lin_vel": 1.5,
    "tracking_ang_vel": 0.75,
    "lin_vel_z": -1.0,
    "ang_vel_xy": -0.05,
    "orientation": -0.5,
    "base_height": -10.0,
    "hip_default": -0.5,
    "stand_still": -0.5,
    "collision": -1.0,
    "feet_stumble": -0.1,
    "action_rate": -0.01,
    "torques": -5.0e-4,
    "dof_vel": -1e-7,
    "dof_acc": -1e-7,
    "run_still": -0.05,
}
TRACKING_SIGMA = 0.25            # config:136
ONLY_POSITIVE_REWARDS = True     # config:135
BASE_HEIGHT_TARGET = 0.4290      # decided: real stand-up at 55/2 (standup_tab.py:155)
SOFT_DOF_POS_LIMIT = 1.0
MAX_CONTACT_FORCE = 100.0
CONTACT_FORCE_RANGE = (0.0, 50.0)   # config:188

# ---------------------------------------------------- step / leg-lift rewards (v2)
# Go2 rough-terrain reference: robot_lab
#   .../config/quadruped/unitree_go2/rough_env_cfg.py:128-149
#   .../velocity/mdp/rewards.py:353-410 (feet_air_time / variance), 538-561 (feet_height_body)
# Adapted for AS2-W wheels:
#   * "foot" = wheel link; air time threshold 0.5 s -> 0.08 s
#   * feet_height_body's foot-velocity gate is replaced by a contact gate, because a
#     rolling wheel has high xy speed while grounded (the Go2 gate would penalize stance)
#   * target height is the wheel centre in body frame: default ~-0.37 m, lift 7 cm -> -0.30
STEP_REWARD_SCALES = {
    "feet_air_time": 12.0,
    "feet_air_time_variance": -0.2,
    "feet_height_air": -1.0,
    "feet_gait": 0.2,
}
STEP_AIR_THRESHOLD = 0.08
STEP_HEIGHT_TARGET = -0.30

# ------------------------------------------------ stair landing rewards (w1w_2 style)
# uw-himloco/wheel: supported_stair_progress +0.5, stair_stall -0.5,
# wheel_contact_loss -0.2; feet_air_time / foot_clearance explicitly 0.
STAIR_REWARD_SCALES = {
    "supported_stair_progress": 0.5,
    "stair_stall": -0.5,
    "wheel_contact_loss": -0.2,
}
STAIR_PLATFORM_HALF = 1.295
STAIR_TREAD = 0.295
STAIR_MAX_STEPS = 9
STAIR_STEP_RANGE = (0.05, 0.23)
STAIR_REQUIRED = [3, 4, 6, 7, 8, 9, 9, 9, 9, 9]   # 10 rows

# --------------------------------------------------------------- commands
CMD_RANGES = {"lin_vel_x": (-1.0, 1.0), "lin_vel_y": (-0.6, 0.6),
              "ang_vel_yaw": (-1.0, 1.0), "heading": (-3.14, 3.14)}   # go2w_config.py:62-65
CMD_RESAMPLE_S = 10.0            # go2w_config.py:59
HEADING_COMMAND = True           # go2w_config.py:60
HEADING_GAIN = 0.5               # legged_robot.py:475
HEADING_CLIP = 2.0
CMD_CURRICULUM = True            # go2w_config.py:56
MAX_CURRICULUM = 1.5             # go2w_config.py:57
HIGH_VEL_FRACTION = 0.2          # legged_robot.py:497

# ------------------------------------------------------------ domain rand
DR = {
    "payload_mass": (-1.0, 2.0),        # config:125
    "com_displacement": (-0.05, 0.05),  # config:128
    "friction": (0.25, 1.25),           # config:134
    "motor_strength": (0.9, 1.1),       # config:140  (dead code upstream, kept for parity)
    "kp": (0.9, 1.1),                   # config:143
    "kd": (0.9, 1.1),                   # config:146
    "initial_joint_pos": (0.5, 1.5),    # config:149
    "disturbance": (-30.0, 30.0),       # config:152
    "disturbance_interval_s": 8,        # config:153
    "push_interval_s": 15,              # config:156
    "max_push_vel_xy": 1.0,             # config:157
    "delay": True,                      # config:159
    "reset_root_vel": 0.5,              # legged_robot.py:570
    "reset_xy_jitter": 1.0,             # legged_robot.py:565
}

# ------------------------------------------------------------- terrain
TERRAIN_PROPORTIONS = (0.1, 0.1, 0.35, 0.2, 0.25)   # go2w_config.py:51
TERRAIN_FRICTION = (0.8, 0.8)                        # go2w_config.py:47-48
TERRAIN = {"num_rows": 10, "num_cols": 20, "length": 8.0, "width": 8.0,
           "horizontal_scale": 0.1, "vertical_scale": 0.005, "border_size": 25.0,
           "slope_threshold": 0.75, "max_init_level": 5}
HEIGHT_POINTS_X = [-0.8, -0.7, -0.6, -0.5, -0.4, -0.3, -0.2, -0.1, 0.,
                   0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8]   # config:56
HEIGHT_POINTS_Y = [-0.5, -0.4, -0.3, -0.2, -0.1, 0., 0.1, 0.2, 0.3, 0.4, 0.5]  # config:57
NUM_HEIGHT_POINTS = len(HEIGHT_POINTS_X) * len(HEIGHT_POINTS_Y)   # 187

# --------------------------------------------------------------- asset
# measured from as2w-t2-v2.urdf, see asset config table v1
ASSET_URDF = os.environ.get(
    "AS2W_ASSET_URDF", "/root/gpufree-data/as2w-strict-work/assets/as2w_wheelcyl.urdf")
ASSET_USD_DIR = os.environ.get(
    "AS2W_ASSET_USD_DIR", "/root/gpufree-data/as2w-strict-work/assets")
ASSET_USD_NAME = os.environ.get("AS2W_ASSET_USD_NAME", "as2w_wheelcyl.usda")
LEGS = [f"{leg}_{p}" for leg in ("FL", "FR", "RL", "RR") for p in ("hip", "thigh", "calf")]
WHEELS = [f"{leg}_foot" for leg in ("FL", "FR", "RL", "RR")]

# ---------------------------------------------------------------------------
# THREE joint orders exist.  Mixing them is the "FOOT_IDX" class of bug.
#
# (1) URDF_ORDER  : the asset's own order, feet interleaved per leg
#                   -> wheels at 3,7,11,15.  Only ever used INSIDE the PD /
#                   reward math, where q, dq, dof_err and tau all share it.
# (2) ISAAC_ORDER : the order Isaac actually reports in `joint_names` (DOFs
#                   are grouped by joint TYPE) -> wheels at 12..15.  Only used
#                   as the permutation source when writing to the simulator.
# (3) POLICY_ORDER: the AS2-W deployment contract (leg-major, wheels last):
#                   FL(h,t,c) FR(h,t,c) RL(h,t,c) RR(h,t,c) | 4 feet
#                   -> wheels at 12,13,14,15.  This is what the policy sees
#                   and emits, and what the C++ deploy / MuJoCo replay use.
#                   Source: 04-部署/硬件合同与映射/AS2W-16动作合同说明-20261126.md
#                           + AS2W_OBSTACLE_57v16_DEPLOY_20261126/.../CPP_PATCH_SPEC.md §4.5
#                           + as2w-v2-step-20261120/runtime/obs_contract.md
#
# RULE: policy-facing tensors (actions, observation dof blocks, last_action)
#       are POLICY_ORDER.  Internal PD/reward tensors are URDF_ORDER.  Never
#       index one order's tensor with the other order's index list.
# ---------------------------------------------------------------------------
URDF_ORDER = [f"{leg}_{p}" for leg in ("FL", "FR", "RL", "RR") for p in ("hip", "thigh", "calf", "foot")]
POLICY_ORDER = LEGS + WHEELS
assert len(POLICY_ORDER) == 16

HIP_IDX = [0, 4, 8, 12]          # URDF order: FL/FR/RL/RR hip
FOOT_IDX = [3, 7, 11, 15]        # URDF order: FL/FR/RL/RR foot  -- URDF tensors ONLY
URDF_HIP_IDX = HIP_IDX
URDF_FOOT_IDX = FOOT_IDX
POLICY_HIP_IDX = [POLICY_ORDER.index(f"{leg}_hip") for leg in ("FL", "FR", "RL", "RR")]  # [0,3,6,9]
POLICY_FOOT_IDX = [POLICY_ORDER.index(n) for n in WHEELS]                               # [12,13,14,15]
# POLICY_TO_URDF[k] = URDF slot of the joint that occupies policy slot k
POLICY_TO_URDF = [URDF_ORDER.index(n) for n in POLICY_ORDER]
#  [0,1,2,4,5,6,8,9,10,12,13,14,3,7,11,15]
URDF_TO_POLICY = [POLICY_ORDER.index(n) for n in URDF_ORDER]   # inverse
LEG_IDX = [i for i in range(16) if i not in FOOT_IDX]

# Isaac reorders DOFs by JOINT TYPE, not by URDF link order.  Measured on this stack
# (probe_joint_order2.py, 2026-11-27): hips, thighs, calves, feet.
ISAAC_ORDER = (
    [f"{leg}_hip" for leg in ("FL", "FR", "RL", "RR")]
    + [f"{leg}_thigh" for leg in ("FL", "FR", "RL", "RR")]
    + [f"{leg}_calf" for leg in ("FL", "FR", "RL", "RR")]
    + [f"{leg}_foot" for leg in ("FL", "FR", "RL", "RR")]
)
# PERM[i] = index in the Isaac tensor of the joint that must occupy URDF slot i.
PERM = [ISAAC_ORDER.index(n) for n in URDF_ORDER]   # [0,4,8,12,1,5,9,13,2,6,10,14,3,7,11,15]
INV_PERM = [PERM.index(i) for i in range(16)]
TOTAL_MASS = 27.512
DEFAULT_HIP_ABS = 0.15           # official stance: hip -/+0.15
DEFAULT_THIGH = 0.60
DEFAULT_CALF = -1.20
RESET_Z = 0.45593                # FK contact height for the T1 stance
EFFORT = {"hip": 60.0, "thigh": 60.0, "calf": 90.0, "foot": 15.0}
VELOCITY = {"hip": 25.0, "thigh": 25.0, "calf": 16.67, "foot": 98.47}
PENALIZE_CONTACT = ("thigh", "calf", "base")
TERMINATE_CONTACT = ("base",)

# --------------------------------------------------------------- PPO
PPO = {"init_noise_std": 1.0, "entropy_coef": 0.005, "learning_rate": 1e-3,
       "num_steps_per_env": 48, "max_iterations": 20000, "save_interval": 1000,
       "seed": 1, "actor_hidden": (512, 256, 128), "critic_hidden": (512, 256, 128)}

# ------------------------------------------------- deliberate deviations
# Every entry is a NEW version: record it in the report, never claim "identical to upstream".
DEVIATIONS = {
    "d1_nonwheel_collision": "base/hip/thigh/calf keep STL mesh collisions (upstream uses primitives)",
    "d2_wheel_length": "cylinder L=0.051815 measured (upstream 0.045)",
    "d3_gains": "legs kp55/kd2, wheels kp0/kd2.0 (upstream 40/40/40, kd1, wheel kd0.5)",
    "d4_stance": "hip -/+0.15, thigh 0.60, calf -1.20; reset z 0.45593 (upstream hip0/0.8/-1.5, z0.45)",
    "d5_base_height_target": "0.4290 (real stand-up at 55/2), upstream 0.4",
    "d6_estimator_cmd_blind": "the HIM velocity encoder must NOT see the command channels",
    "d7_contact_params": "Newton backend has no contact_offset/rest_offset/bounce_threshold",
    "d9_terrain": "terrain aligned to upstream go2w_config (trimesh, 8x8 m, 10 rows x 20 cols, "
                  "proportions 0.1/0.1/0.35/0.2/0.25, border 25 m, 0.005 m vertical, slope threshold 0.75, "
                  "terrain friction 0.8/0.8) + upstream curriculum (init level 0-5, up if walked > 4 m, "
                  "down if < 0.5*commanded distance) + 17x11 yaw-aligned height scan into the critic.  "
                  "Speed deviations: horizontal_scale 0.2 m (upstream 0.1) and height scan every 2 steps "
                  "(critic-only).  Residual: rough-slope sub-terrain is noise-only (Isaac Lab has no "
                  "slope+noise primitive); discrete uses Isaac Lab's random-obstacle height field rather "
                  "than IsaacGym's exact RNG",
    "d10_dr_full": "DR (2026-11-27): kp/kd factors, payload mass (base, add U(-1,+2) kg, "
                   "inertia recomputed), CoM (+-0.05 m), friction U(0.25,1.25) (64 buckets), "
                   "push, disturbance, reset jitter, action delay, obs noise.  "
                   "mass/CoM/friction use the official ManagerTermBase terms instantiated "
                   "directly -- the mdp.* FUNCTION form is not callable in this Lab build "
                   "(they are ManagerTermBase classes) and DirectRLEnv has no EventManager.  "
                   "Runs before 2026-11-27 15:00 only had kp/kd (see pre-DR run configs).",
    "d11_sim2sim_mjcf": "MuJoCo MJCF for sim2sim is derived from the inherited as2w_v41_26kg_cylwheel.xml: base_link mass 10.58->12.092 (adds JT128 0.5 kg that MuJoCo gave 0 mass), actuators -> motor (PD in python), armature 0.01->0, frictionloss -> 0, 153 robot body-pair excludes. Isaac side has wheel = STL mesh + cylinder collision; the MJCF has cylinder only (see d12)",
    "d12_delay_coverage": "upstream legged_robot.py:91-95 delays actions only at SUB-STEP granularity (0-15 ms). The real robot's end-to-end delay is 40-80 ms (2-4 policy beats). Measured: with 2 beats (40 ms) injected, zero-command tilt p95 goes 2.59 deg -> 31.62 deg. The strict port reproduces the upstream training gap; it is a property of the upstream CONTRACT, not of this implementation",
    "d13_wheel_collision_repr": "Isaac side: the wheel link carries BOTH an STL mesh collision and the cylinder (d2). The MuJoCo MJCF carries only the cylinder. The two sides are therefore not collision-representation-equivalent; this is a known sim2sim deviation",
    "d14_step_rewards": "v2 optional (cfg.step_rewards=True): four step/leg-lift terms ported from "
                        "robot_lab Go2 rough (feet_air_time 8.0/threshold 0.08 s, "
                        "feet_air_time_variance -0.5, feet_height_air -5.0 with target -0.30 m in body "
                        "frame, feet_gait 0.3 diagonal).  The Go2 feet_height_body foot-velocity gate is "
                        "replaced by a contact gate because a rolling wheel has high xy speed while "
                        "grounded.  Upstream HIMLoco has no lift reward, so this is a deliberate deviation "
                        "and a new policy version",
    "d15_stair_rewards": "v3 (cfg.stair_rewards=True): w1w_2-style landing/stall/contact-loss rewards "
                         "(supported_stair_progress +0.5 per four-wheel riser, stair_stall -0.5, "
                         "wheel_contact_loss -0.2).  feet_air_time/feet_height_air/feet_gait are disabled. "
                         "Stair geometry from the same MeshInvertedPyramidStairs config (platform half 1.295 m, "
                         "tread 0.295 m, 9 steps); progress is per-wheel first landing on a higher riser, "
                         "rewarded only when grounded (contact >1 N and wheel centre near the local tread)",
}

# d6 implementation: zero the 3 command channels of every history frame before the encoder.
# The actor still receives the full 57-dim current frame (it needs the command).
CMD_SLICE = slice(6, 9)          # command occupies frame[6:9] (after ang_vel 0:3 and gravity 3:6)
ENCODER_MASK = [True] * (FRAME * HISTORY)
for _k in range(HISTORY):
    for _i in range(CMD_SLICE.start, CMD_SLICE.stop):
        ENCODER_MASK[_k * FRAME + _i] = False


def encoder_mask(device=None):
    import torch
    return torch.tensor(ENCODER_MASK, dtype=torch.bool, device=device)


def default_joint_pos():
    out = {}
    for leg in ("FL", "FR", "RL", "RR"):
        out[f"{leg}_hip"] = -DEFAULT_HIP_ABS if leg in ("FL", "RL") else DEFAULT_HIP_ABS
        out[f"{leg}_thigh"] = DEFAULT_THIGH
        out[f"{leg}_calf"] = DEFAULT_CALF
        out[f"{leg}_foot"] = 0.0
    return out


if __name__ == "__main__":
    assert OBS_DIM == 342, OBS_DIM
    assert PRIV_DIM == 262, PRIV_DIM
    assert sum(FRAME_PARTS.values()) == FRAME == 57
    assert NUM_HEIGHT_POINTS == 187
    assert len(REWARD_SCALES) == 15
    assert MAX_EPISODE_STEPS == 1000
    assert sorted(POLICY_TO_URDF) == list(range(16))
    assert all(URDF_TO_POLICY[POLICY_TO_URDF[k]] == k for k in range(16))
    assert [POLICY_ORDER[k] for k in POLICY_FOOT_IDX] == WHEELS
    assert [POLICY_ORDER[k] for k in POLICY_HIP_IDX] == ["FL_hip", "FR_hip", "RL_hip", "RR_hip"]
    assert [URDF_ORDER[k] for k in FOOT_IDX] == WHEELS
    print("CONTRACT OK",
          f"obs={OBS_DIM} priv={PRIV_DIM} actions={NUM_ACTIONS} rewards={len(REWARD_SCALES)}",
          f"dt={POLICY_DT} steps={MAX_EPISODE_STEPS} heights={NUM_HEIGHT_POINTS}",
          f"policy_wheels={POLICY_FOOT_IDX} urdf_wheels={FOOT_IDX}")
