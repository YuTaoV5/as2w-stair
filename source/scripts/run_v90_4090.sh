#!/usr/bin/env bash
# =============================================================================
# AS2-W V90 · ONE continuous 4000-iteration run (no blocks), per user
#   "v88 你继续训练，不要分块了"
# - single rsl_rl training call: 4000 iters, save every 100
# - no block loop, no per-block evaluation, no best-checkpoint rewind
# - resumes from the latest v88 checkpoint (iter 200)
# - scenario/rewards/posture identical to v87/v88:
#     70% stairs (7 cm pinned, 2 risers) + 30% flat (vx/vy/wz)
#     factory posture band 0.25, root_floor 0.36, calf < -1.90 heavy penalty
#     flat-experience rewards + stair nose-up + factory reference tracking
# =============================================================================
set -uo pipefail
W=/root/gpufree-data/as2w-v70-20261201
SHARED=/root/gpufree-data/as2w-strict-work
cd "$W" || exit 1
export HIM_RSL_PATH=$SHARED/upstream/HIMLoco-for-Go2W/rsl_rl
export MUJOCO_GL=egl
export AS2W_ASSET_URDF=$SHARED/assets/as2w_wheelcyl.urdf
export AS2W_ASSET_USD_NAME=as2w_wheelcyl.usda
export STAIR_MIX_FRACTION=${STAIR_MIX_FRACTION:-0.7}
py=/root/as2w/preflight/isaac-python

BASE=$W/runs/v87/b6/model_150.pt
ITERS=${ITERS:-4000}
START=${START:-0}

ARGS=(
  --single-step --step-n 2 --step-tread 0.30 --single-step-height 0.07 --step-min 0.07
  --stair-flat-mix --stair-cmd-min 0.40 --stair-cmd-max 0.55
  --cmd-min -0.40 --cmd-max 0.40
  --dr-friction-resample
  --native-wheel-servo --leg-action-alpha 0.60 --max-wheel-surface-speed 0.65 --clip-min -1
  --fixed-learning-rate 0.0000001
  --iters "$ITERS" --envs 512 --steps 48 --save-interval 100
  --seed 601
  --stuck-steps-limit 250
  --support-rewards --support3-scale 0.5 --airborne-scale -20.0 --same-axle-scale -1.0
  --diagonal-scale 0.1 --support2-scale -1.0
  --support-gate-speed 0.05 --support-gate-track 0.30 --support-gate-progress 0.5
  --stair-rewards --progress-scale 20.0 --stall-scale -0.5 --contact-scale -0.2
  --official-flat-only --stair-pitch-band-scale 0.5 --stair-nose-up-scale 1.0
  --stair-ref-track-scale 2.0 --stair-ref-path $W/refs/factory_stair_cycle_193050.npz --stair-ref-sigma 0.35
  --official-tilt-scale 8.0 --official-roll-scale 4.0 --official-upright-scale 0.5
  --official-posture-max-scale 1.0 --official-base-height-target 0.45
  --stair-leg-band-scale 0.25 --stair-leg-band-hip-w 3.0
  --stair-deep-squat-scale 0.5 --stair-deep-squat-calf-floor -1.90 --stair-deep-squat-root-floor 0.34
  --stair-root-floor-scale 2.0 --stair-root-floor-h 0.36
  --lift-bonus-scale 14.0 --lift-bonus-min-s 0.03 --lift-bonus-cap-s 0.15
  --flat-reward-scale 0.25
  --stair-mask-x-max 2.55
  --leg-default-scale 0
)

if [ "${SMOKE:-0}" = "1" ]; then
  "$py" train_flat_multicmd.py "${ARGS[@]}" --iters 2 --envs 8 \
    --resume "$BASE" --start-iter 0 --out runs/smoke-V90
  echo "SMOKE_EXIT=$?"
  exit $?
fi

root=runs/v90
mkdir -p "$root"
LOG=$root/launch.log
: > "$LOG"
echo "V90 start $(date -Is) single continuous run iters=$ITERS from iter $START base=$BASE" | tee -a "$LOG"
echo "BASE_SHA=$(sha256sum "$BASE" | cut -d' ' -f1)" | tee -a "$LOG"

"$py" train_flat_multicmd.py "${ARGS[@]}" \
  --resume "$BASE" --start-iter "$START" --out "$root/train" > "$root/train.log" 2>&1
rc=$?
if [ "$rc" -ne 0 ]; then echo "TRAIN_FAILED rc=$rc $(date -Is)" | tee -a "$LOG"; tail -40 "$root/train.log" >> "$LOG"; exit 1; fi
echo "TRAIN_OK $(date -Is)" | tee -a "$LOG"
grep -E "Mean episode (stair_reached_1|stair_best_min|stair_best_mean)|Mean reward:" "$root/train.log" | tail -10 >> "$LOG"
ls "$root/train"/model_*.pt | sort -V | tail -3 | tee -a "$LOG"
echo "V90_DONE $(date -Is)" | tee -a "$LOG"

