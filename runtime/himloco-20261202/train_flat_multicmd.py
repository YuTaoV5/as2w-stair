"""Long-training entry for the strict port.

Adapter maps Isaac Lab's DirectRLEnv onto the upstream HIMOnPolicyRunner VecEnv
protocol.  The algorithm (HIMPPO / HIMActorCritic / HIMEstimator) is imported
from upstream and only the estimator is subclassed for deviation d6.
"""
import argparse
import json
import os
import sys
import time
from pathlib import Path

from isaaclab.app import AppLauncher

parser = argparse.ArgumentParser()
parser.add_argument("--iters", type=int, default=20000)
parser.add_argument("--envs", type=int, default=4096)
parser.add_argument("--seed", type=int, default=1)
parser.add_argument("--save-interval", type=int, default=200)
parser.add_argument("--out", type=Path, required=True)
parser.add_argument("--steps", type=int, default=48)
parser.add_argument("--no-dr", action="store_true", help="disable domain randomisation (deviation)")
parser.add_argument("--resume", type=Path, default=None,
                    help="checkpoint to resume from (model + both optimizers)")
parser.add_argument("--start-iter", type=int, default=0,
                    help="iteration number of --resume (the ckpt 'iter' field is 0: "
                         "the runner only updates it after the loop)")
parser.add_argument("--scan-every", type=int, default=1,
                    help="height-scan period in policy steps (critic-only obs; >1 speeds up)")
parser.add_argument("--init-level", type=int, default=None,
                    help="override terrain max_init_terrain_level (curriculum start)")
parser.add_argument("--step-rewards", action="store_true",
                    help="v2: add feet_air_time / feet_height_air / feet_gait lift rewards")
parser.add_argument("--stair-rewards", action="store_true",
                    help="v3: add supported_stair_progress / stair_stall / wheel_contact_loss")
parser.add_argument("--stair-process-gate", action="store_true",
                    help="d17i: enforce the official stair gait process on stairs "
                         "(progress only paid with >=3-point or diagonal support; "
                         "bonus/penalty for compliant/non-compliant stair steps)")
parser.add_argument("--stair-process-partial", type=float, default=0.0,
                    help="d17l: fraction of stair progress paid even when "
                         "non-compliant (0.0 = STRICT gate: only compliant steps "
                         "pay; 0.5 = half credit; 1.0 = gate effectively OFF)")
parser.add_argument("--stair-process-bad-scale", type=float, default=-2.0,
                    help="d17l: scale of the non-compliant stair-step penalty "
                         "(default -2.0; use -0.5 for a softer gate)")
parser.add_argument("--stair-posture-target", type=float, default=0.42,
                    help="d17j: target root height above the loaded-wheel surface on "
                         "stairs (factory stand height is ~0.456 m; official climbs "
                         "high, our policies were crouching at ~0.21-0.26 m)")
parser.add_argument("--stair-posture-scale", type=float, default=0.0,
                    help="d17j: crouch-penalty coefficient on stairs (default 0 = "
                         "OFF; explicit opt-in, e.g. 6.0); "
                         "penalty = scale * clamp(target - h_rel, 0) per step")
parser.add_argument("--stair-hip-band-scale", type=float, default=0.0,
                    help="d17m: hinge penalty enforcing the factory hip direction ON "
                         "STAIRS: FL/RL negative, FR/RR positive (default 0 = OFF; "
                         "e.g. 5.0). User hard requirement 2026-12-01.")
parser.add_argument("--stair-hip-band-lo", type=float, default=0.02,
                    help="d17m: lower bound of s*q (s=-1 for FL/RL, +1 for FR/RR)")
parser.add_argument("--stair-hip-band-hi", type=float, default=0.40,
                    help="d17m: upper bound of s*q")
parser.add_argument("--stair-leg-band-scale", type=float, default=0.0,
                    help="d17n: hinge penalty on the factory stair p5-p95 posture "
                         "band for all 12 leg joints (hip weighted x hip-w); "
                         "default 0 = OFF. Source: 官方楼梯步态基准-AGENT必读.md §2")
parser.add_argument("--stair-leg-band-hip-w", type=float, default=3.0,
                    help="d17n: extra weight of the hip band relative to thigh/calf")
parser.add_argument("--stair-deep-squat-scale", type=float, default=0.0,
                    help="d17n: anti-deep-squat hinge on stairs (calf below "
                         "--stair-deep-squat-calf-floor and root below --stair-deep-"
                         "squat-root-floor); default 0 = OFF")
parser.add_argument("--stair-deep-squat-calf-floor", type=float, default=-1.90,
                    help="d17n: calf hard floor (factory stair mean -1.45, p5 -2.0)")
parser.add_argument("--stair-deep-squat-root-floor", type=float, default=0.34,
                    help="d17n: root-above-loaded-wheel-surface hard floor (factory "
                         "stair ~0.39 m, our climbers ~0.25 m)")
parser.add_argument("--stair-wheel-roll-scale", type=float, default=0.0,
                    help="d17n: keep the wheels rolling on stairs: slip penalty "
                         "(|wheel surface speed - body fwd speed|) + stalled-wheel "
                         "term; default 0 = OFF")
parser.add_argument("--stair-step-freq-scale", type=float, default=0.0,
                    help="d17n: penalise stair lift cycles shorter than "
                         "--stair-step-freq-min-s (factory front 0.43-0.45 s / rear "
                         "0.52-0.57 s; our climbers 0.22-0.27 s); default 0 = OFF")
parser.add_argument("--stair-step-freq-min-s", type=float, default=0.35,
                    help="d17n: minimum per-leg lift cycle [s] before penalty")
parser.add_argument("--stair-mask-x-max", type=float, default=0.0,
                    help="d17o: limit the d17n d17n constraints to root x (rel. to "
                         "tile origin) < this value, excluding the downhill ramp; "
                         "0 = no limit. For the MERGE real-course tile use ~2.55.")
parser.add_argument("--lateral-clean-scale", type=float, default=0.0,
                    help="d17r: penalise forward velocity leakage under a pure "
                         "lateral command (|vy|>0.1, |vx|<0.05); default 0 = OFF")
parser.add_argument("--official-tilt-scale", type=float, default=0.0,
                    help="d18a: tilt penalty in rad^2 (official flat line: 4.0)")
parser.add_argument("--official-roll-scale", type=float, default=0.0,
                    help="d18a: roll-only penalty in rad^2 (official flat line: 2.0)")
parser.add_argument("--official-upright-scale", type=float, default=0.0,
                    help="d18a: upright exp reward (official flat line: 0.25)")
parser.add_argument("--official-posture-max-scale", type=float, default=0.0,
                    help="d18a: max-based leg-joint posture-keep penalty "
                         "(official flat line: 0.5)")
parser.add_argument("--official-base-height-target", type=float, default=0.0,
                    help="d18a: override the base-height target [m] (official flat "
                         "line uses 0.45; 0 = contract default)")
parser.add_argument("--official-flat-only", action="store_true",
                    help="d18c: apply the official tilt/upright rewards on FLAT only, "
                         "so the stair nose-up pitch (-13..-32 deg) is not penalised")
parser.add_argument("--stair-pitch-band-scale", type=float, default=0.0,
                    help="d18c: hinge penalty when stair pitch leaves the official "
                         "range (-35..+20 deg); only on stairs + forward")
parser.add_argument("--stair-pitch-lo", type=float, default=-0.61)
parser.add_argument("--stair-pitch-hi", type=float, default=0.35)
parser.add_argument("--stair-nose-up-scale", type=float, default=0.0,
                    help="d18d: positive Gaussian reward for the factory nose-up "
                         "pitch on stairs (~-20 deg)")
parser.add_argument("--stair-nose-up-target", type=float, default=-0.35)
parser.add_argument("--stair-nose-up-sigma", type=float, default=0.25)
parser.add_argument("--stair-ref-track-scale", type=float, default=0.0,
                    help="d18e: imitation-style tracking reward against the factory "
                         "stair cycle (joint Gaussian error)")
parser.add_argument("--stair-ref-path", type=str, default="")
parser.add_argument("--stair-ref-sigma", type=float, default=0.35)
parser.add_argument("--stair-flat-mix", action="store_true",
                    help="d19: 70%% stair + 30%% flat terrain; stair envs get "
                         "forward-only commands, flat envs get vx/vy/wz commands")
parser.add_argument("--stair-cmd-min", type=float, default=0.40)
parser.add_argument("--stair-cmd-max", type=float, default=0.55)
parser.add_argument("--flat-reward-scale", type=float, default=1.0,
                    help="d21: scale the total reward of flat-mix envs so their "
                         "posture/tracking rewards do not dilute the stair gradient")
parser.add_argument("--lift-bonus-scale", type=float, default=0.0,
                    help="d18b: positive air-time reward for lifting a wheel "
                         "(09 训练总结 §4.3: +8.0 upstream)")
parser.add_argument("--lift-bonus-min-s", type=float, default=0.03)
parser.add_argument("--lift-bonus-cap-s", type=float, default=0.15)
parser.add_argument("--stair-root-floor-scale", type=float, default=0.0,
                    help="d18b: penalty for the body sinking below the official "
                         "stair posture height")
parser.add_argument("--stair-root-floor-h", type=float, default=0.36)
parser.add_argument("--leg-default-scale", type=float, default=0.0,
                    help="d17k: flat-ground leg-posture regularisation (default 0 = "
                         "OFF; explicit opt-in, e.g. 0.5)")
parser.add_argument("--no-stairs", action="store_true",
                    help="non-stair terrain only (slopes/rough/discrete)")
parser.add_argument("--surfaces", action="store_true",
                    help="sand/sand slope/grass/grass slope/gravel/gravel slope terrain")
parser.add_argument("--fixed-level", type=int, default=-1,
                    help="pin terrain level (>=0), no curriculum")
parser.add_argument("--all-terrain", action="store_true",
                    help="all terrain types (slopes/rough/discrete/stairs/sand/grass/gravel)")
parser.add_argument("--flat-multicmd", action="store_true",
                    help="FLAT_MULTICMD_TERRAINS: HIMLoco 5-class skeleton (0.75) + "
                         "gravel/rough/sand/grass surfaces (flat multi-command line)")
parser.add_argument("--merge-terrain", action="store_true",
                    help="MERGE_TERRAINS: real measured staircase (45%) + HIMLoco "
                         "surface family (single-policy flat+stairs merge line)")
# extra DR items (new env copy; each independently switchable for smoke tests)
parser.add_argument("--dr-restitution", action="store_true",
                    help="randomize the restitution channel of the body material")
parser.add_argument("--dr-other-mass", action="store_true",
                    help="randomize non-base rigid-body mass (scale 0.7-1.3)")
parser.add_argument("--dr-joint-params", action="store_true",
                    help="randomize joint friction + armature")
parser.add_argument("--dr-reset-joint-vel", action="store_true",
                    help="joint velocity jitter on reset (+-0.5 rad/s)")
parser.add_argument("--dr-friction-resample", action="store_true",
                    help="re-sample the material buckets on every reset (upstream HIMLoco parity)")
parser.add_argument("--dr-extras-all", action="store_true",
                    help="enable every extra DR item above (final training config)")
parser.add_argument("--single-step", action="store_true",
                    help="one 5 cm riser per tile, for U A/B")
parser.add_argument("--single-step-height", type=float, default=0.05)
parser.add_argument("--step-min", type=float, default=0.02,
                    help="minimum riser height of the single-step terrain")
parser.add_argument("--step-n", type=int, default=1,
                    help="number of consecutive risers in single-step terrain")
parser.add_argument("--deterministic", action="store_true",
                    help="no action delay / reset jitter / root velocity")
parser.add_argument("--progress-scale", type=float, default=0.5)
parser.add_argument("--stall-scale", type=float, default=-0.5)
parser.add_argument("--contact-scale", type=float, default=-0.2)
parser.add_argument("--body-shape", type=float, default=0.0,
                    help="whole-body potential shaping toward the flight top")
parser.add_argument("--cmd-min", type=float, default=None)
parser.add_argument("--cmd-max", type=float, default=None)
parser.add_argument("--clip-min", type=float, default=0.0,
                    help="floor for total reward; <0 disables ONLY_POSITIVE clipping")
parser.add_argument("--whole-progress", action="store_true",
                    help="stair progress only when all four wheels gain a level")
parser.add_argument("--contact-exempt", action="store_true",
                    help="drop wheel_contact_loss on stairs")
parser.add_argument("--support-rewards", action="store_true",
                    help="d16: support/gait shaping (>=3 wheels loaded, no flight, no same-axle hop)")
parser.add_argument("--support3-scale", type=float, default=0.0)
parser.add_argument("--airborne-scale", type=float, default=0.0)
parser.add_argument("--same-axle-scale", type=float, default=0.0)
parser.add_argument("--diagonal-scale", type=float, default=0.0)
parser.add_argument("--wheel-load-threshold", type=float, default=5.0)
parser.add_argument("--support-gate-speed", type=float, default=0.0,
                    help="d17: support3/same-axle rewards only when vx is above this (0=off)")
parser.add_argument("--support-gate-track", type=float, default=0.0,
                    help="d17b: support3/same-axle rewards only while |v_xy - cmd_xy| is "
                         "below this (0=off; use ~0.30 to stop support3 farming by rolling)")
parser.add_argument("--support-gate-progress", type=float, default=0.0,
                    help="d17d: support rewards only when the projected speed along the "
                         "command is at least this fraction of the commanded speed "
                         "(0=off; use ~0.5 to stop support3 farming at small vy/wz cmd)")
parser.add_argument("--stuck-steps-limit", type=float, default=100.0,
                    help="d17: steps of wheel-pinned deadlock before termination")
parser.add_argument("--support2-scale", type=float, default=0.0,
                    help="d18: penalty weight for 2-wheel support (0=off)")
parser.add_argument("--riser-practice", action="store_true")
parser.add_argument("--paired-riser-practice", action="store_true")
parser.add_argument("--practice-x0", type=float, default=1.3,
                    help="d17f: relative x of the first riser for riser-practice")
parser.add_argument("--practice-tread", type=float, default=0.295,
                    help="d17f: tread used by riser-practice")
parser.add_argument("--practice-height", type=float, default=0.20,
                    help="d17f: first riser height used by riser-practice")
parser.add_argument("--stair-overspeed-scale", type=float, default=0.0)
parser.add_argument("--stair-speed-gate", type=float, default=0.0,
                    help="terminate if root speed exceeds |cmd|+gate on the climb")
parser.add_argument("--stair-top-support-scale", type=float, default=0.0)
parser.add_argument("--flight-practice", action="store_true")
parser.add_argument("--forward-stair-commands", action="store_true")
parser.add_argument("--cmd-mix-forward", type=float, default=0.0,
                    help="d17e: fraction of envs commanded straight-forward only "
                         "(vx 0.20-0.50, vy=0, heading=0) for stair-skill fine-tuning")
parser.add_argument("--cmd-mix-lateral", type=float, default=0.0,
                    help="d17h: fraction of envs commanded lateral-only (vx=0, "
                         "|vy| 0.10-0.30, heading=0) for stair side-step training")
parser.add_argument("--cmd-mix-yaw", type=float, default=0.0,
                    help="d17h: fraction of envs commanded yaw-only (vx=0, vy=0, "
                         "|heading| 0.15-0.40) for stair turn training")
parser.add_argument("--qualify-flight-speed", action="store_true")
parser.add_argument("--max-wheel-surface-speed", type=float, default=0.0)
parser.add_argument("--stair-wheel-brake", type=float, default=0.0,
                    help="0-1: brake loaded wheels near stairs, force leg lift")
parser.add_argument("--flight-balanced-lift-scale", type=float, default=0.0)
parser.add_argument("--flight-full-height-landing", action="store_true")
parser.add_argument("--flight-lift-landing-scale", type=float, default=0.0)
parser.add_argument("--wheel-saturation-scale", type=float, default=0.0)
parser.add_argument("--stair-top-hold-bonus", type=float, default=0.0)
parser.add_argument("--flight-check-leg-retraction", action="store_true")
parser.add_argument("--step-tread", type=float, default=0.45)
parser.add_argument("--stair-peak-speed-cost", type=float, default=0.0)
parser.add_argument("--flight-riser-peak-cost", type=float, default=0.0)
parser.add_argument("--fixed-learning-rate", type=float, default=None)
parser.add_argument("--resume-exploration-scale", type=float, default=1.0)
parser.add_argument("--contact-friction-range", type=float, nargs=2, default=None)
parser.add_argument("--stair-transfer-speed-cost", type=float, default=0.0)
parser.add_argument("--leg-action-alpha", type=float, default=1.0)
parser.add_argument("--stair-top-approach-speed-cost", type=float, default=0.0)
parser.add_argument("--qualify-top-hold", action="store_true")
parser.add_argument("--flight-landing-dwell-bonus", type=float, default=0.0)
parser.add_argument("--native-wheel-servo", action="store_true")
parser.add_argument("--stair-loaded-wheel-drive-cost", type=float, default=0.0)
parser.add_argument("--stair-overspeed-burst-cost", type=float, default=0.0)
parser.add_argument("--keep-resume-optimizer", action="store_true")
parser.add_argument("--tile-timeout", action="store_true")
args = parser.parse_args()
if args.tile_timeout and not args.single_step:
    parser.error("--tile-timeout requires stepped terrain")
if args.keep_resume_optimizer and args.resume is None:
    parser.error("--keep-resume-optimizer requires --resume")
if not (0 <= args.stair_overspeed_burst_cost < float("inf")) or (
    args.stair_overspeed_burst_cost and not args.single_step
):
    parser.error("--stair-overspeed-burst-cost requires finite nonnegative cost and stepped terrain")
if not (0 <= args.stair_loaded_wheel_drive_cost < float("inf")) or (
    args.stair_loaded_wheel_drive_cost and not args.single_step
):
    parser.error("--stair-loaded-wheel-drive-cost requires finite nonnegative cost and stepped terrain")
if not (0 <= args.flight_landing_dwell_bonus < float("inf")) or (
    args.flight_landing_dwell_bonus and not args.flight_practice
):
    parser.error("--flight-landing-dwell-bonus requires a finite nonnegative value and --flight-practice")
if args.qualify_top_hold and not (args.qualify_flight_speed and args.stair_top_hold_bonus > 0):
    parser.error("--qualify-top-hold requires --qualify-flight-speed and a positive hold bonus")
if not (0 <= args.stair_top_approach_speed_cost < float("inf")) or (
    args.stair_top_approach_speed_cost and not args.single_step
):
    parser.error("--stair-top-approach-speed-cost requires finite nonnegative cost and stepped terrain")
if not 0 < args.leg_action_alpha <= 1:
    parser.error("--leg-action-alpha must lie in (0, 1]")
if not (0 <= args.stair_transfer_speed_cost < float("inf")) or (
    args.stair_transfer_speed_cost and not args.single_step
):
    parser.error("--stair-transfer-speed-cost requires a finite nonnegative value and stepped terrain")
if args.contact_friction_range is not None:
    lo, hi = args.contact_friction_range
    if not (0 < lo <= hi < float("inf")):
        parser.error("--contact-friction-range requires 0 < minimum <= maximum < infinity")
if not (0 < args.resume_exploration_scale <= 2.0) or (args.resume_exploration_scale != 1 and not args.resume):
    parser.error("--resume-exploration-scale requires a checkpoint and a value in (0,1]")
if args.fixed_learning_rate is not None and not (0 < args.fixed_learning_rate < float("inf")):
    parser.error("--fixed-learning-rate requires a positive finite value")
if not (0 <= args.flight_riser_peak_cost < float("inf")) or (
    args.flight_riser_peak_cost and not args.qualify_flight_speed
):
    parser.error("--flight-riser-peak-cost requires a finite nonnegative value and --qualify-flight-speed")
if not (0 < args.step_tread < float("inf")) or (args.step_tread != 0.45 and not args.single_step):
    parser.error("--step-tread requires a positive finite length and stepped terrain")
if not (0 <= args.stair_peak_speed_cost < float("inf")) or (
    args.stair_peak_speed_cost and not args.single_step
):
    parser.error("--stair-peak-speed-cost requires a finite nonnegative value and stepped terrain")
if args.flight_check_leg_retraction and not args.flight_practice:
    parser.error("--flight-check-leg-retraction requires --flight-practice")
if not (0 <= args.stair_top_hold_bonus < float("inf")) or (
    args.stair_top_hold_bonus and not args.single_step
):
    parser.error("--stair-top-hold-bonus requires a finite nonnegative value and stepped terrain")
if not (0 <= args.wheel_saturation_scale < float("inf")) or (
    args.wheel_saturation_scale and not args.max_wheel_surface_speed
):
    parser.error("--wheel-saturation-scale requires a finite nonnegative value and a wheel speed cap")
if not (0 <= args.flight_balanced_lift_scale < float("inf")) or (
    args.flight_balanced_lift_scale and not args.flight_practice
):
    parser.error("--flight-balanced-lift-scale requires a finite nonnegative value and --flight-practice")
if args.flight_full_height_landing and not args.flight_practice:
    parser.error("--flight-full-height-landing requires --flight-practice")
if not (0 <= args.flight_lift_landing_scale < float("inf")) or (
    args.flight_lift_landing_scale and not args.flight_practice
):
    parser.error("--flight-lift-landing-scale requires a finite nonnegative value and --flight-practice")
if not (0 <= args.max_wheel_surface_speed < float("inf")):
    parser.error("--max-wheel-surface-speed must be finite and nonnegative")
if not (0.0 <= args.stair_wheel_brake <= 1.0):
    parser.error("--stair-wheel-brake must be in [0, 1]")
if args.qualify_flight_speed and not (args.flight_practice and args.forward_stair_commands):
    parser.error("--qualify-flight-speed requires --flight-practice and --forward-stair-commands")
if args.forward_stair_commands and not args.stair_flat_mix and not (args.single_step and args.cmd_min is not None
                                       and args.cmd_max is not None and args.cmd_min > 0
                                       and args.cmd_max >= args.cmd_min):
    parser.error("--forward-stair-commands requires stepped terrain and a positive speed range")
if args.flight_practice and not (args.single_step and args.step_n > 1 and args.stair_rewards
                                 and not args.riser_practice):
    parser.error("--flight-practice requires multiple single-step terrain risers and --stair-rewards")
if args.stair_top_support_scale < 0 or (args.stair_top_support_scale and not args.single_step):
    parser.error("--stair-top-support-scale must be nonnegative and requires --single-step")
if args.stair_overspeed_scale < 0 or (args.stair_overspeed_scale and not args.single_step):
    parser.error("--stair-overspeed-scale must be nonnegative and requires --single-step")
if args.paired_riser_practice and not args.riser_practice:
    parser.error("--paired-riser-practice requires --riser-practice")
if args.riser_practice and not (((args.single_step and args.step_n == 1) or args.merge_terrain)
                                 and args.stair_rewards):
    parser.error("--riser-practice requires (--single-step --step-n 1 or --merge-terrain) "
                 "and --stair-rewards")

app = AppLauncher(headless=True).app

import torch

import contract as C
from strict_env_flat_multicmd import (ALL_TERRAINS, FLAT_MULTICMD_TERRAINS,
                        MERGE_TERRAINS, NONSTAIR_TERRAINS, STRICT_TERRAINS,
                        SURFACE_TERRAINS, StrictCfg, StrictEnv)

sys.path.insert(0, os.environ.get(
    "HIM_RSL_PATH", "/root/gpufree-data/refs/HIMLoco-for-Go2W-ref/upstream/rsl_rl"))
import rsl_rl.runners.him_on_policy_runner as _him_runner          # noqa: E402
from rsl_rl.runners import HIMOnPolicyRunner                       # noqa: E402
from cmdblind import CmdBlindHIMActorCritic, check_mask            # noqa: E402

_him_runner.CmdBlindHIMActorCritic = CmdBlindHIMActorCritic


class Adapter:
    def __init__(self, env):
        self.env = env
        self.num_envs = env.num_envs
        self.num_obs = C.OBS_DIM
        self.num_privileged_obs = C.PRIV_DIM
        self.num_one_step_obs = C.FRAME
        self.num_actions = C.NUM_ACTIONS
        self.max_episode_length = env.max_episode_length
        self._obs = None
        self._critic = None

    @property
    def episode_length_buf(self):
        return self.env.episode_length_buf

    @episode_length_buf.setter
    def episode_length_buf(self, value):
        self.env.episode_length_buf[:] = value

    def reset(self):
        obs, _ = self.env.reset()
        self._obs, self._critic = obs["policy"], obs["critic"]
        return self._obs, self._critic

    def get_observations(self):
        return self._obs

    def get_privileged_observations(self):
        return self._critic

    def step(self, actions):
        obs, rew, term, timeout, extras = self.env.step(actions)
        self._obs, self._critic = obs["policy"], obs["critic"]
        dones = term | timeout
        ids = dones.nonzero(as_tuple=True)[0]
        tp = self.env.terminal_critic[ids]
        infos = {"time_outs": (timeout & ~term).float()}
        if "episode" in extras:
            infos["episode"] = extras["episode"]
        return self._obs, self._critic, rew, dones, infos, ids, tp


def main():
    check_mask()
    out = Path(args.out).resolve()
    out.mkdir(parents=True, exist_ok=False)

    cfg = StrictCfg()
    cfg.scene.num_envs = args.envs
    cfg.seed = args.seed
    cfg.add_noise = not args.deterministic
    cfg.randomize = not args.no_dr
    cfg.contact_friction_range = tuple(args.contact_friction_range) if args.contact_friction_range else None
    cfg.push = cfg.randomize
    cfg.scan_every = max(1, args.scan_every)
    cfg.step_rewards = args.step_rewards
    cfg.stair_rewards = args.stair_rewards
    cfg.no_stairs = args.no_stairs
    cfg.surfaces = args.surfaces
    cfg.fixed_level = args.fixed_level
    cfg.all_terrain = args.all_terrain
    cfg.flat_multicmd_terrain = args.flat_multicmd
    cfg.merge_terrain = getattr(args, "merge_terrain", False)
    cfg.dr_restitution = args.dr_restitution or args.dr_extras_all
    cfg.dr_other_mass = args.dr_other_mass or args.dr_extras_all
    cfg.dr_joint_params = args.dr_joint_params or args.dr_extras_all
    cfg.dr_reset_joint_vel = args.dr_reset_joint_vel or args.dr_extras_all
    cfg.dr_friction_resample = args.dr_friction_resample or args.dr_extras_all
    cfg.riser_practice = args.riser_practice
    cfg.paired_riser_practice = args.paired_riser_practice
    cfg.practice_x0 = args.practice_x0
    cfg.practice_tread = args.practice_tread
    cfg.practice_height = args.practice_height
    cfg.step_tread = args.step_tread
    cfg.stair_overspeed_scale = args.stair_overspeed_scale
    cfg.stair_peak_speed_cost = args.stair_peak_speed_cost
    cfg.stair_transfer_speed_cost = args.stair_transfer_speed_cost
    cfg.stair_loaded_wheel_drive_cost = args.stair_loaded_wheel_drive_cost
    cfg.stair_overspeed_burst_cost = args.stair_overspeed_burst_cost
    cfg.stair_top_approach_speed_cost = args.stair_top_approach_speed_cost
    cfg.stair_speed_gate = args.stair_speed_gate
    cfg.stair_top_support_scale = args.stair_top_support_scale
    cfg.stair_top_hold_bonus = args.stair_top_hold_bonus
    cfg.qualify_top_hold = args.qualify_top_hold
    cfg.flight_practice = args.flight_practice
    cfg.forward_stair_commands = args.forward_stair_commands
    cfg.cmd_mix_forward = args.cmd_mix_forward
    cfg.cmd_mix_lateral = args.cmd_mix_lateral
    cfg.cmd_mix_yaw = args.cmd_mix_yaw
    cfg.qualify_flight_speed = args.qualify_flight_speed
    cfg.flight_riser_peak_cost = args.flight_riser_peak_cost
    cfg.flight_balanced_lift_scale = args.flight_balanced_lift_scale
    cfg.flight_full_height_landing = args.flight_full_height_landing
    cfg.flight_lift_landing_scale = args.flight_lift_landing_scale
    cfg.flight_check_leg_retraction = args.flight_check_leg_retraction
    cfg.flight_landing_dwell_bonus = args.flight_landing_dwell_bonus
    cfg.max_wheel_surface_speed_mps = args.max_wheel_surface_speed
    cfg.leg_action_alpha = args.leg_action_alpha
    cfg.native_wheel_servo = args.native_wheel_servo
    cfg.tile_timeout = args.tile_timeout
    cfg.stair_wheel_brake = args.stair_wheel_brake
    cfg.wheel_saturation_scale = args.wheel_saturation_scale
    cfg.reset_default_pose = args.riser_practice or args.flight_practice
    cfg.single_step = args.single_step
    cfg.single_step_height = args.single_step_height
    cfg.single_step_min = args.step_min
    cfg.single_step_max = args.single_step_height
    cfg.single_step_n = args.step_n
    cfg.deterministic = args.deterministic
    cfg.stair_progress_scale = args.progress_scale
    cfg.stair_stall_scale = args.stall_scale
    cfg.stair_process_gate = args.stair_process_gate
    cfg.stair_process_partial = args.stair_process_partial
    cfg.stair_process_bad_scale = args.stair_process_bad_scale
    cfg.stair_posture_target = args.stair_posture_target
    cfg.stair_posture_scale = args.stair_posture_scale
    cfg.stair_hip_band_scale = args.stair_hip_band_scale
    cfg.stair_hip_band_lo = args.stair_hip_band_lo
    cfg.stair_hip_band_hi = args.stair_hip_band_hi
    cfg.stair_leg_band_scale = args.stair_leg_band_scale
    cfg.stair_leg_band_hip_w = args.stair_leg_band_hip_w
    cfg.stair_deep_squat_scale = args.stair_deep_squat_scale
    cfg.stair_deep_squat_calf_floor = args.stair_deep_squat_calf_floor
    cfg.stair_deep_squat_root_floor = args.stair_deep_squat_root_floor
    cfg.stair_wheel_roll_scale = args.stair_wheel_roll_scale
    cfg.stair_step_freq_scale = args.stair_step_freq_scale
    cfg.stair_step_freq_min_s = args.stair_step_freq_min_s
    cfg.stair_mask_x_max = args.stair_mask_x_max
    cfg.lateral_clean_scale = args.lateral_clean_scale
    cfg.official_tilt_scale = args.official_tilt_scale
    cfg.official_roll_scale = args.official_roll_scale
    cfg.official_upright_scale = args.official_upright_scale
    cfg.official_posture_max_scale = args.official_posture_max_scale
    cfg.official_base_height_target = args.official_base_height_target
    cfg.official_flat_only = args.official_flat_only
    cfg.stair_pitch_band_scale = args.stair_pitch_band_scale
    cfg.stair_pitch_lo = args.stair_pitch_lo
    cfg.stair_pitch_hi = args.stair_pitch_hi
    cfg.stair_nose_up_scale = args.stair_nose_up_scale
    cfg.stair_nose_up_target = args.stair_nose_up_target
    cfg.stair_nose_up_sigma = args.stair_nose_up_sigma
    cfg.stair_ref_track_scale = args.stair_ref_track_scale
    cfg.stair_ref_path = args.stair_ref_path
    cfg.stair_ref_sigma = args.stair_ref_sigma
    cfg.stair_flat_mix = args.stair_flat_mix
    cfg.stair_cmd_min = args.stair_cmd_min
    cfg.stair_cmd_max = args.stair_cmd_max
    cfg.flat_reward_scale = args.flat_reward_scale
    cfg.lift_bonus_scale = args.lift_bonus_scale
    cfg.lift_bonus_min_s = args.lift_bonus_min_s
    cfg.lift_bonus_cap_s = args.lift_bonus_cap_s
    cfg.stair_root_floor_scale = args.stair_root_floor_scale
    cfg.stair_root_floor_h = args.stair_root_floor_h
    cfg.leg_default_scale = args.leg_default_scale
    cfg.stair_contact_scale = args.contact_scale
    cfg.body_shape_scale = args.body_shape
    if args.cmd_min is not None and args.cmd_max is not None:
        cfg.cmd_vx_range = (args.cmd_min, args.cmd_max)
    cfg.clip_min = args.clip_min
    cfg.whole_progress = args.whole_progress
    cfg.contact_exempt = args.contact_exempt
    cfg.support_rewards = args.support_rewards
    cfg.support3_scale = args.support3_scale
    cfg.airborne_scale = args.airborne_scale
    cfg.same_axle_scale = args.same_axle_scale
    cfg.diagonal_scale = args.diagonal_scale
    cfg.wheel_load_threshold = args.wheel_load_threshold
    cfg.support_gate_speed = args.support_gate_speed
    cfg.support_gate_track = args.support_gate_track
    cfg.support_gate_progress = args.support_gate_progress
    cfg.stuck_steps_limit = args.stuck_steps_limit
    cfg.support2_scale = args.support2_scale
    # StrictCfg.__post_init__ already picked a generator, so the CLI flags above
    # are only recorded afterwards -- replace the generator explicitly.
    if args.single_step:
        from isaaclab.terrains import TerrainGeneratorCfg
        from step_terrain_lib import StepCfg
        if getattr(args, "stair_flat_mix", False):
            from isaaclab.terrains import MeshPlaneTerrainCfg
            cfg.scene.terrain.terrain_generator = TerrainGeneratorCfg(
                size=(16.0, 8.0), num_rows=4, num_cols=args.envs, border_width=0.0,
                horizontal_scale=0.2, vertical_scale=0.005, seed=0, use_cache=False,
                sub_terrains={
                    "step": StepCfg(proportion=float(__import__("os").environ.get("STAIR_MIX_FRACTION", "0.7")),
                                    step_height=args.single_step_height,
                                    step_height_min=args.step_min,
                                    step_height_max=args.single_step_height,
                                    num_steps=args.step_n, step_width=cfg.step_tread),
                    "flat": MeshPlaneTerrainCfg(proportion=1.0 - float(__import__("os").environ.get("STAIR_MIX_FRACTION", "0.7"))),
                })
        else:
            cfg.scene.terrain.terrain_generator = TerrainGeneratorCfg(
                size=(16.0, 8.0), num_rows=4, num_cols=args.envs, border_width=0.0,
                horizontal_scale=0.2, vertical_scale=0.005, seed=0, use_cache=False,
                sub_terrains={"step": StepCfg(proportion=1.0,
                                              step_height=args.single_step_height,
                                              step_height_min=args.step_min,
                                              step_height_max=args.single_step_height,
                                              num_steps=args.step_n, step_width=cfg.step_tread)})
    elif getattr(args, "merge_terrain", False):
        cfg.scene.terrain.terrain_generator = MERGE_TERRAINS
    elif args.flat_multicmd:
        cfg.scene.terrain.terrain_generator = FLAT_MULTICMD_TERRAINS
    elif args.all_terrain:
        cfg.scene.terrain.terrain_generator = ALL_TERRAINS
    elif args.surfaces:
        cfg.scene.terrain.terrain_generator = SURFACE_TERRAINS
    elif args.no_stairs:
        cfg.scene.terrain.terrain_generator = NONSTAIR_TERRAINS
    else:
        cfg.scene.terrain.terrain_generator = STRICT_TERRAINS
    if args.init_level is not None:
        cfg.scene.terrain.max_init_terrain_level = args.init_level
    env = StrictEnv(cfg)
    env.seed(args.seed)
    adapter = Adapter(env)

    train_cfg = {
        "policy": {"init_noise_std": C.PPO["init_noise_std"], "activation": "elu",
                   "actor_hidden_dims": list(C.PPO["actor_hidden"]),
                   "critic_hidden_dims": list(C.PPO["critic_hidden"])},
        "algorithm": {"value_loss_coef": 1.0, "use_clipped_value_loss": True,
                      "clip_param": 0.2, "entropy_coef": C.PPO["entropy_coef"],
                      "num_learning_epochs": 5, "num_mini_batches": 4,
                      "learning_rate": args.fixed_learning_rate or C.PPO["learning_rate"],
                      "schedule": "fixed" if args.fixed_learning_rate else "adaptive",
                      "gamma": 0.99, "lam": 0.95, "desired_kl": 0.01, "max_grad_norm": 1.0},
        "runner": {"policy_class_name": "CmdBlindHIMActorCritic",
                   "algorithm_class_name": "HIMPPO",
                   "num_steps_per_env": args.steps,
                   "save_interval": args.save_interval},
    }
    import hashlib
    src_sha = {}
    for _f in ("strict_env_wheel_feedback.py", "train_strict_wheel_feedback.py", "contract.py", "step_terrain_lib.py"):
        _p = os.path.join(os.path.dirname(os.path.abspath(__file__)), _f)
        with open(_p, "rb") as _fh:
            src_sha[_f] = hashlib.sha256(_fh.read()).hexdigest()
    _gen = cfg.scene.terrain.terrain_generator
    (out / "train_config.json").write_text(json.dumps({
        "iters": args.iters, "envs": args.envs, "seed": args.seed, "dr": cfg.randomize, "dr_applied": getattr(env, "dr_applied", {}),
        "steps_per_env": args.steps, "save_interval": args.save_interval,
        "resume_from": str(args.resume) if args.resume else None,
        "start_iter": args.start_iter,
        "scan_every": args.scan_every,
        "step_rewards": args.step_rewards,
        "stair_rewards": args.stair_rewards,
        "stair_process_gate": args.stair_process_gate,
        "stair_process_partial": args.stair_process_partial,
        "stair_process_bad_scale": args.stair_process_bad_scale,
        "stair_posture_target": args.stair_posture_target,
        "stair_posture_scale": args.stair_posture_scale,
        "stair_hip_band_scale": args.stair_hip_band_scale,
        "stair_hip_band_lo": args.stair_hip_band_lo,
        "stair_hip_band_hi": args.stair_hip_band_hi,
        "stair_leg_band_scale": args.stair_leg_band_scale,
        "stair_leg_band_hip_w": args.stair_leg_band_hip_w,
        "stair_deep_squat_scale": args.stair_deep_squat_scale,
        "stair_deep_squat_calf_floor": args.stair_deep_squat_calf_floor,
        "stair_deep_squat_root_floor": args.stair_deep_squat_root_floor,
        "stair_wheel_roll_scale": args.stair_wheel_roll_scale,
        "stair_step_freq_scale": args.stair_step_freq_scale,
        "stair_step_freq_min_s": args.stair_step_freq_min_s,
        "stair_mask_x_max": args.stair_mask_x_max,
        "lateral_clean_scale": args.lateral_clean_scale,
        "official_tilt_scale": args.official_tilt_scale,
        "official_roll_scale": args.official_roll_scale,
        "official_upright_scale": args.official_upright_scale,
        "official_posture_max_scale": args.official_posture_max_scale,
        "official_base_height_target": args.official_base_height_target,
        "official_flat_only": args.official_flat_only,
        "stair_pitch_band_scale": args.stair_pitch_band_scale,
        "stair_nose_up_scale": args.stair_nose_up_scale,
        "stair_ref_track_scale": args.stair_ref_track_scale,
        "stair_ref_path": args.stair_ref_path,
        "stair_flat_mix": args.stair_flat_mix,
        "flat_reward_scale": args.flat_reward_scale,
        "lift_bonus_scale": args.lift_bonus_scale,
        "lift_bonus_min_s": args.lift_bonus_min_s,
        "lift_bonus_cap_s": args.lift_bonus_cap_s,
        "stair_root_floor_scale": args.stair_root_floor_scale,
        "stair_root_floor_h": args.stair_root_floor_h,
        "leg_default_scale": args.leg_default_scale,
        "no_stairs": args.no_stairs,
        "surfaces": args.surfaces,
        "fixed_level": args.fixed_level,
        "all_terrain": args.all_terrain,
        "flat_multicmd": args.flat_multicmd,
        "merge_terrain": getattr(args, "merge_terrain", False),
        "dr_extra": {
            "restitution": cfg.dr_restitution,
            "other_mass": cfg.dr_other_mass,
            "joint_params": cfg.dr_joint_params,
            "reset_joint_vel": cfg.dr_reset_joint_vel,
            "friction_resample": cfg.dr_friction_resample,
            "ranges": {
                "restitution": list(cfg.dr_restitution_range),
                "other_mass": list(cfg.dr_other_mass_range),
                "joint_friction": list(cfg.dr_joint_friction_range),
                "armature": list(cfg.dr_armature_range),
                "reset_joint_vel": cfg.dr_reset_joint_vel_range,
            },
        },
        "single_step": args.single_step,
        "single_step_height": args.single_step_height,
        "step_min": args.step_min,
        "step_n": args.step_n,
        "step_tread": cfg.step_tread,
        "riser_practice": cfg.riser_practice,
        "practice_x0": cfg.practice_x0,
        "practice_tread": cfg.practice_tread,
        "practice_height": cfg.practice_height,
        "flight_practice": cfg.flight_practice,
        "forward_stair_commands": cfg.forward_stair_commands,
        "cmd_mix_forward": cfg.cmd_mix_forward,
        "cmd_mix_lateral": cfg.cmd_mix_lateral,
        "cmd_mix_yaw": cfg.cmd_mix_yaw,
        "qualify_flight_speed": cfg.qualify_flight_speed,
        "flight_riser_peak_cost": cfg.flight_riser_peak_cost,
        "flight_balanced_lift_scale": cfg.flight_balanced_lift_scale,
        "flight_full_height_landing": cfg.flight_full_height_landing,
        "flight_lift_landing_scale": cfg.flight_lift_landing_scale,
        "flight_check_leg_retraction": cfg.flight_check_leg_retraction,
        "flight_landing_dwell_bonus": cfg.flight_landing_dwell_bonus,
        "max_wheel_surface_speed_mps": cfg.max_wheel_surface_speed_mps,
        "leg_action_alpha": cfg.leg_action_alpha,
        "native_wheel_servo": cfg.native_wheel_servo,
        "tile_timeout": cfg.tile_timeout,
        "stair_wheel_brake": cfg.stair_wheel_brake,
        "wheel_saturation_scale": cfg.wheel_saturation_scale,
        "paired_riser_practice": cfg.paired_riser_practice,
        "stair_overspeed_scale": cfg.stair_overspeed_scale,
        "stair_peak_speed_cost": cfg.stair_peak_speed_cost,
        "stair_transfer_speed_cost": cfg.stair_transfer_speed_cost,
        "stair_loaded_wheel_drive_cost": cfg.stair_loaded_wheel_drive_cost,
        "stair_overspeed_burst_cost": cfg.stair_overspeed_burst_cost,
        "stair_top_approach_speed_cost": cfg.stair_top_approach_speed_cost,
        "stair_speed_gate": cfg.stair_speed_gate,
        "stair_top_support_scale": cfg.stair_top_support_scale,
        "stair_top_hold_bonus": cfg.stair_top_hold_bonus,
        "qualify_top_hold": cfg.qualify_top_hold,
        "wheel_velocity_observation": "signed measured joint velocity",
        "deterministic": args.deterministic,
        "stair_progress_scale": args.progress_scale,
        "stair_stall_scale": args.stall_scale,
        "stair_contact_scale": args.contact_scale,
        "body_shape_scale": args.body_shape,
        "cmd_vx_range": cfg.cmd_vx_range,
        "clip_min": args.clip_min,
        "whole_progress": args.whole_progress,
        "contact_exempt": args.contact_exempt,
        "support_rewards": args.support_rewards,
        "support3_scale": args.support3_scale,
        "airborne_scale": args.airborne_scale,
        "same_axle_scale": args.same_axle_scale,
        "diagonal_scale": args.diagonal_scale,
        "wheel_load_threshold": args.wheel_load_threshold,
        "support_gate_speed": args.support_gate_speed,
        "support_gate_track": args.support_gate_track,
        "support_gate_progress": args.support_gate_progress,
        "stuck_steps_limit": args.stuck_steps_limit,
        "support2_scale": args.support2_scale,
        "init_level": args.init_level,
        "reward_scales": {k: round(float(v), 8) for k, v in env.reward_scales.items()},
        "terrain_types": list(_gen.sub_terrains.keys()),
        "terrain_proportions": [float(_gen.sub_terrains[n].proportion)
                                for n in _gen.sub_terrains],
        "ppo": train_cfg["algorithm"],
        "contact_friction_range": cfg.contact_friction_range,
        "resume_optimizer": bool(args.resume and (args.fixed_learning_rate is None or args.keep_resume_optimizer)),
        "resume_exploration_scale": args.resume_exploration_scale,
        "source_sha256": src_sha,
        "contract": {"obs": C.OBS_DIM, "priv": C.PRIV_DIM, "actions": C.NUM_ACTIONS,
                     "rewards": len(C.REWARD_SCALES), "dt": C.POLICY_DT},
        "deviations": C.DEVIATIONS,
    }, indent=2))

    runner = HIMOnPolicyRunner(adapter, train_cfg, str(out), device=env.device)
    if args.resume is not None:
        runner.load(str(args.resume), load_optimizer=(args.fixed_learning_rate is None or args.keep_resume_optimizer))
        if args.resume_exploration_scale != 1:
            with torch.no_grad():
                runner.alg.actor_critic.std.mul_(args.resume_exploration_scale)
        runner.current_learning_iteration = args.start_iter
        print(f"RESUME from {args.resume} at iter {args.start_iter}", flush=True)
    print(f"TRAIN_START iters={args.iters} envs={args.envs} seed={args.seed} "
          f"steps={args.steps} dt={env.step_dt} start_iter={runner.current_learning_iteration}",
          flush=True)
    t0 = time.time()
    runner.learn(num_learning_iterations=args.iters, init_at_random_ep_len=True)
    print(f"TRAIN_DONE seconds={time.time()-t0:.0f}", flush=True)
    env.close()
    app.close()


if __name__ == "__main__":
    main()



