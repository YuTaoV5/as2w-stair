"""MuJoCo runner for the STRICT 342 contract.

Differences from the old as2w-himloco-eval harness (which served the old 60/68-frame
policies) -- every one of these follows contract.py, not the old harness:

  obs order   : ang_vel*0.25, gravity, cmd*[2,2,0.25], dof_err, dq*0.05, last_action
                (the old harness put cmd FIRST and added phase / terrain channels)
  frame size  : 57  -> 6 frames -> 342
  wheel dof   : dof_pos zeroed, dof_vel follows export.json
  action      : leg target = default + 0.25 * a[:12]
                wheel target = 10.0 * a[12:]            (upstream vel_scale)
                NO tanh, NO feed-forward, NO low-pass filter
  clipping    : the RAW action is clipped to +-100, the TARGET is what the PD sees
                (package lesson A3 / D2)
  gains       : legs kp55/kd2, wheels kp0/kd2.0
  stance      : hip -/+0.15, thigh 0.60, calf -1.20
  self-coll   : robot contype=2 conaffinity=1, floor contype=1 conaffinity=1
                (package lesson D2 defect 2)
  wheel damp  : joint damping = 0 (the actuator kv is the only damping)
                (package lesson D2 defect 3)
"""
import json
import math
import sys
from pathlib import Path

import numpy as np

import mujoco

# ---------------------------------------------------------------- contract
FRAME = 57
HISTORY = 6
OBS_DIM = FRAME * HISTORY
NUM_ACTIONS = 16
ACTION_SCALE = 0.25
VEL_SCALE = 10.0
KP_LEG, KD_LEG = 55.0, 2.0
KP_WHEEL, KD_WHEEL = 0.0, 2.0
POLICY_DT = 0.02
PHYSICS_DT = 0.005
OBS_SCALE_ANG = 0.25
OBS_SCALE_DQ = 0.05
CMD_SCALE = (2.0, 2.0, 0.25)
CLIP_ACTIONS = 100.0
DEFAULT_HIP = 0.15
DEFAULT_THIGH = 0.60
DEFAULT_CALF = -1.20
RESET_Z = 0.45593

LEGS = ["FL_hip", "FL_thigh", "FL_calf", "FR_hip", "FR_thigh", "FR_calf",
        "RL_hip", "RL_thigh", "RL_calf", "RR_hip", "RR_thigh", "RR_calf"]
WHEELS = ["FL_foot", "FR_foot", "RL_foot", "RR_foot"]
# The 16 joints in URDF order -- this is the order the 57-dim frame and the 16-dim
# action use.  LEGS + WHEELS is a DIFFERENT order (all legs, then all wheels) and
# mixing the two silently shifts every index after the first wheel.
URDF_ORDER = [f"{leg}_{p}" for leg in ("FL", "FR", "RL", "RR")
              for p in ("hip", "thigh", "calf", "foot")]
# The 16-dim ACTION / observation dof blocks are in the AS2-W deployment contract
# order (leg-major, wheels last):
#   FL(h,t,c) FR(h,t,c) RL(h,t,c) RR(h,t,c) | FL_foot FR_foot RL_foot RR_foot
# -> wheels at 12,13,14,15.  This is what the C++ deploy uses
# (04-部署/.../CPP_PATCH_SPEC.md §4.5) and what strict_env trains on
# (contract.POLICY_ORDER).  Do NOT use the Isaac joint_names order here -- that
# type-grouped order caused the "wheels never receive velocity commands" bug.
ACTION_ORDER = LEGS + WHEELS
ACTION_TO_URDF = [URDF_ORDER.index(n) for n in ACTION_ORDER]
# dof_err / dof_vel blocks of the frame use the ACTION order too
FOOT_IDX = [12, 13, 14, 15]        # action slots of the four wheels (policy order)
LEG_IDX = list(range(12))
HIP_IDX = [ACTION_ORDER.index(f"{leg}_hip") for leg in ("FL", "FR", "RL", "RR")]  # [0,3,6,9]
_EFFORT = {"hip": 60.0, "thigh": 60.0, "calf": 90.0, "foot": 15.0}


def default_pos(order=None):
    """Default joint positions in `order` (default: the contract/policy order)."""
    order = ACTION_ORDER if order is None else order
    d = {}
    for leg in ("FL", "FR", "RL", "RR"):
        d[f"{leg}_hip"] = -DEFAULT_HIP if leg in ("FL", "RL") else DEFAULT_HIP
        d[f"{leg}_thigh"] = DEFAULT_THIGH
        d[f"{leg}_calf"] = DEFAULT_CALF
        d[f"{leg}_foot"] = 0.0
    return np.array([d[n] for n in order], np.float64)


class StrictMujoco:
    def __init__(self, xml, policy_onnx=None, seed=0, order=None, servo=False):
        self.model = mujoco.MjModel.from_xml_path(xml)
        self.data = mujoco.MjData(self.model)
        self.rng = np.random.default_rng(seed)
        # servo=True: the MJCF carries <position>/<velocity> actuators (deployment-
        # equivalent servo); apply() writes targets instead of explicit torques.
        self.servo = servo
        # joint order used for q/dq/obs/action (default: contract POLICY_ORDER;
        # pass URDF_ORDER to reproduce the pre-fix training order)
        self.order = list(ACTION_ORDER if order is None else order)
        assert sorted(self.order) == sorted(URDF_ORDER)
        self.foot_idx = [self.order.index(n) for n in WHEELS]
        self.leg_idx = [i for i in range(16) if i not in self.foot_idx]
        self.kp = np.array([KP_WHEEL if n.endswith("foot") else KP_LEG for n in self.order])
        self.kd = np.array([KD_WHEEL if n.endswith("foot") else KD_LEG for n in self.order])
        self.eff = np.array([_EFFORT[n.split("_")[-1]] for n in self.order])
        # a wheel is velocity-driven when its actuator is a native <velocity>
        # (gainprm[0] = kv) rather than a <motor> (gainprm[0] = gear)
        self.wheel_is_velocity = False
        for n in WHEELS:
            aid = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_ACTUATOR, "a_" + n)
            if aid < 0:
                continue
            gp = np.asarray(self.model.actuator(aid).gainprm).ravel()
            fr = np.asarray(self.model.actuator(aid).forcerange).ravel()
            # a velocity actuator has kv in gainprm[0] and a non-empty forcerange
            if abs(gp[0] - 1.0) > 1e-6 and abs(fr[1] - fr[0]) > 1e-9:
                self.wheel_is_velocity = True
        self.jid = {n: mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_JOINT, n)
                    for n in URDF_ORDER}
        self.aid = {n: mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_ACTUATOR, "a_" + n)
                    for n in URDF_ORDER}
        self.default = default_pos(self.order)
        self.history = np.zeros((HISTORY, FRAME), np.float32)
        self._history_valid = False
        self.last_action = np.zeros(NUM_ACTIONS, np.float32)
        self.sess = None
        self.inp = None
        self.wheel_feedback = False
        if policy_onnx:
            metadata = Path(policy_onnx).with_name("export.json")
            if metadata.is_file():
                mode = json.loads(metadata.read_text()).get("wheel_velocity_observation", "zero")
                if mode not in ("zero", "signed measured joint velocity"):
                    raise ValueError(f"Unknown wheel velocity observation mode: {mode}")
                self.wheel_feedback = mode == "signed measured joint velocity"
            import onnxruntime as ort
            self.sess = ort.InferenceSession(policy_onnx, providers=["CPUExecutionProvider"])
            self.inp = self.sess.get_inputs()[0].name
        self._place_default()

    # ------------------------------------------------------------------ setup
    def _place_default(self):
        """Place the robot in the STRICT DEFAULT stance (no reset randomisation).

        For an apples-to-apples comparison the MuJoCo side starts from the exact
        default pose; the Isaac side can be told to do the same (env side).  The
        upstream reset distribution (q_default * U(0.5,1.5)) is NOT applied here:
        that would make the two sides start from different states.
        """
        self.set_qpos(self.default)
        self.data.qpos[2] = RESET_Z
        self.data.qvel[:] = 0
        mujoco.mj_forward(self.model, self.data)

    def set_qpos(self, q):
        """q is in `self.order`."""
        for i, n in enumerate(self.order):
            jid = self.jid[n]
            self.data.qpos[self.model.jnt_qposadr[jid]] = q[i]

    def get_q(self):
        q = np.zeros(16)
        for i, n in enumerate(self.order):
            jid = self.jid[n]
            q[i] = self.data.qpos[self.model.jnt_qposadr[jid]]
        return q

    def get_dq(self):
        dq = np.zeros(16)
        for i, n in enumerate(self.order):
            jid = self.jid[n]
            dq[i] = self.data.qvel[self.model.jnt_dofadr[jid]]
        return dq

    # ------------------------------------------------------------------- obs
    def frame(self, cmd):
        d = self.data
        q = self.get_q()
        dq = self.get_dq()
        q_obs = q.copy()
        q_obs[self.foot_idx] = 0.0                 # Q2: wheel dof_pos zeroed
        dq_obs = dq.copy()
        if not self.wheel_feedback:
            dq_obs[self.foot_idx] = 0.0
        dof_err = q_obs - self.default
        gyro = d.qvel[3:6].copy()                  # free joint qvel is already in body frame
        grav = self._projected_gravity()
        return np.concatenate([
            gyro * OBS_SCALE_ANG,
            grav,
            np.asarray(cmd, np.float32) * np.asarray(CMD_SCALE, np.float32),
            dof_err.astype(np.float32),
            dq_obs.astype(np.float32) * OBS_SCALE_DQ,
            self.last_action,
        ]).astype(np.float32)

    def _projected_gravity(self):
        m = self.data
        R = np.zeros(9)
        mujoco.mju_quat2Mat(R, m.qpos[3:7])
        R = R.reshape(3, 3)
        g_world = np.array([0.0, 0.0, -1.0])
        return (R.T @ g_world).astype(np.float32)

    def build_obs(self, cmd):
        fr = self.frame(cmd)
        # On reset the Isaac side fills ALL history frames with the current frame
        # (strict_env._get_observations: torch.where(fresh, frame.expand, ...)).
        # The MuJoCo side must do the same, otherwise the estimator sees a
        # different 342-vector and the policy produces a different action.
        if not self._history_valid:
            self.history[:] = fr
            self._history_valid = True
        else:
            self.history = np.roll(self.history, 1, axis=0)
            self.history[0] = fr
        return self.history.reshape(-1)[None].astype(np.float32)

    def reset_history(self):
        self.history[:] = 0.0
        self._history_valid = False

    # ------------------------------------------------------------------ act
    def act(self, obs, cmd):
        """Returns (raw_action, leg_target, wheel_target).

        The training env computes the torque from the RAW ACTION:
            a_scaled = a * 0.25                (legs)
            dof_err  = q_default - q
            tau      = kp*(a_scaled + dof_err) + kd*(vel_ref - dq)
        so the caller must pass the raw action back to apply().  Returning the
        targets as well is only for telemetry.
        """
        raw = self.sess.run(None, {self.inp: obs})[0][0].astype(np.float64)
        a = np.clip(raw, -CLIP_ACTIONS, CLIP_ACTIONS)     # clip the ACTION, not the target
        a_leg = a.copy()
        a_leg[self.foot_idx] = 0.0
        leg_target = self.default + ACTION_SCALE * a_leg
        wheel_target = np.zeros(16)
        wheel_target[self.foot_idx] = VEL_SCALE * a[self.foot_idx]   # upstream vel_scale, no ff
        self.last_action = a.astype(np.float32)
        return a, leg_target, wheel_target

    def apply(self, a, leg_target=None, wheel_target=None):
        """Compute the torque exactly like the training env and apply it.

        training env (strict_env._apply_action):
            dof_err  = q_default - q ; dof_err[feet] = 0
            a_scaled = a * 0.25 ; a_scaled[feet] = 0
            vel_ref  = 0 for legs, a[feet]*10 for wheels
            tau      = kp*(a_scaled + dof_err) + kd*(vel_ref - dq)
            tau      = clip(tau, +-effort_limit)

        WHEEL SERVO (B3 fix, opt-in):
        The explicit PD above is UNSTABLE for the wheels: with the measured
        J_eff = 2.577e-3 kg m^2 and kd = 2.0, the expert's stability condition
        gives  h_u*kd/J_eff = 3.88 > 2 at the 5 ms physics sub-step, so the
        explicit damper diverges (measured: +-16.4 rad/s oscillation, saturated
        at the 15 Nm limit).  Isaac/PhysX solves the same damper IMPLICITLY
        inside the solver, which is what a native MuJoCo <velocity> actuator
        does.  With servo='velocity' the wheel actuators are <velocity> and we
        write the TARGET rad/s (gear=1 => ctrl is rad/s), letting MuJoCo apply
        kv = kd with an implicit damper and forcerange = +-15 Nm.
        The legs keep the explicit torque path (their inertia is 100x larger:
        J_eff = 0.321 kg m^2 -> ratio 0.031, comfortably stable).
        """
        q = self.get_q()
        dq = self.get_dq()
        if self.servo:
            # deployment-equivalent servo path: legs = position target,
            # wheels = velocity target (the MJCF actuators hold kp55/kv2).
            ctrl = np.zeros(16)
            ctrl[self.leg_idx] = self.default[self.leg_idx] + ACTION_SCALE * a[self.leg_idx]
            ctrl[self.foot_idx] = VEL_SCALE * a[self.foot_idx]
            for i, n in enumerate(self.order):
                self.data.ctrl[self.aid[n]] = ctrl[i]
            self.tau = np.zeros(16)
            return
        dof_err = self.default - q
        dof_err[self.foot_idx] = 0.0
        a_scaled = ACTION_SCALE * a
        a_scaled[self.foot_idx] = 0.0
        vel_ref = np.zeros(16)
        vel_ref[self.foot_idx] = VEL_SCALE * a[self.foot_idx]
        tau = self.kp * (a_scaled + dof_err) + self.kd * (vel_ref - dq)
        tau = np.clip(tau, -self.eff, self.eff)
        self.tau = tau
        for i, n in enumerate(self.order):
            if self.wheel_is_velocity and n in WHEELS:
                # native <velocity>: ctrl = target rad/s (gear=1)
                self.data.ctrl[self.aid[n]] = vel_ref[i]
            else:
                self.data.ctrl[self.aid[n]] = tau[i]

    def step(self, n_sub=4):
        for _ in range(n_sub):
            mujoco.mj_step(self.model, self.data)

    # ------------------------------------------------------------- telemetry
    def tilt_deg(self):
        g = self._projected_gravity()
        return float(np.degrees(np.arccos(np.clip(-g[2], -1.0, 1.0))))

    def foot_load(self):
        out = np.zeros(4)
        for c in range(self.data.ncon):
            con = self.data.contact[c]
            for gi in (con.geom1, con.geom2):
                name = mujoco.mj_id2name(self.model, mujoco.mjtObj.mjOBJ_GEOM, gi) or ""
                if name.endswith("_foot_wheel_cyl"):
                    leg = name.split("_foot")[0]
                    out[WHEELS.index(leg + "_foot")] += con.geom[0]
        return out
