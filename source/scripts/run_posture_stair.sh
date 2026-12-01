#!/usr/bin/env bash
# =============================================================================
# merge-v56 : POSTURE-FIRST stair learning (official stance kept while climbing)
#
# Why: every deployable climber we have (v35/v52b/v53) climbs with a DEEP CROUCH
# (root 0.24-0.29 m above the loaded-wheel surface vs factory 0.39 m; calf
# -2.0..-2.3 vs factory -1.42..-1.47) and the replay leg-band occupancy is only
# 4-6/12. v55 (v10c high-posture base + real-course MERGE) keeps band 10-11/12
# but is STUCK before the first riser (0/4) -- proving "learn crouch first, fix
# posture later" and "keep posture, learn real course directly" both fail.
#
# v56 = the missing third path: start from the HIGH-POSTURE obstacle base
# (v10c, band 10-11/12) and learn the climb on a SINGLE RISER with a 5->17 cm
# height curriculum while the official-gait constraints are armed from the very
# first iteration, and with slow commands (user: stair speed requirement is low).
# Height is raised only as the policy climbs; posture is constrained the whole way.
#
#   base      = runs/merge-v10c/A200-300/model_300.pt
#   terrain   = single-step, step-min 0.05, height 0.17, tread 0.295, paired riser
#   commands  = forward-stair 0.15-0.25 m/s
#   constraints = leg_band 1.0(hip x3), deep_squat 2.0, wheel_roll 0.5, step_freq 0.5
#                 + soft process gate, stair-mask-x-max 2.55, d17q caps
#   lr 1e-6, 16 x 50 iter, seed 373
# Every block: step_diag (3/5/8.5/17 cm climbed) + real-stair fast/slow + process.
# =============================================================================
set -uo pipefail
W=/root/gpufree-data/as2w-strict-work
cd "$W" || exit 1
export HIM_RSL_PATH=/root/gpufree-data/refs/HIMLoco-for-Go2W-ref/upstream/rsl_rl
export MUJOCO_GL=egl
py=/root/as2w/preflight/isaac-python
mjpy=/root/gpufree-data/mujoco-venv/bin/python

ARGS=(
  --flat-multicmd --dr-friction-resample
  --native-wheel-servo --leg-action-alpha 0.60 --max-wheel-surface-speed 0.65 --clip-min -1
  --fixed-learning-rate 0.000001
  --iters 50 --envs 2048 --steps 48 --save-interval 50
  --cmd-min 0.15 --cmd-max 0.25 --seed 373
  --forward-stair-commands
  --single-step --step-n 1 --step-min 0.05 --single-step-height 0.17 --step-tread 0.295
  --riser-practice --paired-riser-practice
  --stuck-steps-limit 250
  --support-rewards --support3-scale 4.0 --airborne-scale -20.0 --same-axle-scale -2.0
  --diagonal-scale 0.3 --support2-scale -3.0
  --support-gate-speed 0.02 --support-gate-track 0.30 --support-gate-progress 0.5
  --stair-rewards --progress-scale 8.0 --stall-scale -0.5 --contact-scale -0.5
  --stair-process-gate --stair-process-partial 0.5 --stair-process-bad-scale -0.5
  --stair-leg-band-scale 1.0 --stair-leg-band-hip-w 3.0
  --stair-deep-squat-scale 2.0 --stair-deep-squat-calf-floor -1.90 --stair-deep-squat-root-floor 0.34
  --stair-wheel-roll-scale 0.5 --stair-step-freq-scale 0.5 --stair-step-freq-min-s 0.35
  --stair-mask-x-max 2.55
  --leg-default-scale 0
)

CKPT_BASE=runs/merge-v56p/0-50/model_50.pt

if [ "${SMOKE:-0}" = "1" ]; then
  "$py" train_flat_multicmd.py "${ARGS[@]}" --init-level 2 --iters 2 --envs 8 \
    --resume "$CKPT_BASE" --start-iter 0 --out runs/smoke-posture-stair
  echo "SMOKE_EXIT=$?"
  exit $?
fi

root=runs/posture-stair
mkdir -p "$root"
LOG=$root/launch.log
: > "$LOG"
CKPT=$CKPT_BASE
echo "POSTURE_STAIR start $(date -Is) base=$CKPT posture-first single-riser 5-17cm all4+mask slowcmd lr=1e-6 16x50 seed=373" | tee -a "$LOG"
echo "BASE_SHA=$(sha256sum "$CKPT" | cut -d' ' -f1)" | tee -a "$LOG"

LEVELS=(2 4 6 8 9 9 9 9 9 9 9 9 9 9 9 9)   # 0.077/0.103/0.130/0.157/0.170 m
start=0
for _blk in $(seq 1 16); do
  end=$((start + 50))
  run=$root/$start-$end
  echo "=== TRAIN $start-$end resume=$CKPT $(date -Is)" | tee -a "$LOG"
  "$py" train_flat_multicmd.py "${ARGS[@]}" --init-level "${LEVELS[$((_blk-1))]}" \
    --resume "$CKPT" --start-iter "$start" --out "$run" >"$run.log" 2>&1
  rc=$?
  if [ "$rc" -ne 0 ]; then echo "TRAIN_FAILED $start-$end rc=$rc" | tee -a "$LOG"; tail -30 "$run.log" >> "$LOG"; exit 1; fi
  echo "TRAIN_OK $start-$end $(date -Is)" | tee -a "$LOG"
  grep -E "Mean episode (stair_best_mean|stair_best_min|stair_reached_1|terrain_level)|Mean reward:" "$run.log" | tail -8 >> "$LOG"
  CKPT=$run/model_$end.pt
  "$py" export_onnx.py --ckpt "$CKPT" --out "$run/onnx" >"$run/export.log" 2>&1 \
    && echo "EXPORT_OK" | tee -a "$LOG" || { echo "EXPORT_FAILED" | tee -a "$LOG"; exit 1; }
  "$mjpy" mjeval/step_diag.py "$run/onnx/policy.onnx" >"$run/step_diag.json" 2>"$run/step_diag.log"
  echo "STEP_DIAG rc=$?" | tee -a "$LOG"
  grep -E '"riser_height": 0.17' "$run/step_diag.json" >> "$LOG" 2>/dev/null || true
  "$mjpy" mjeval/rc_min_accept.py --onnx "$run/onnx/policy.onnx" --out "$run/rc_min.json" >"$run/rc_min.log" 2>&1
  echo "RCMIN_FAST rc=$?" | tee -a "$LOG"
  "$mjpy" mjeval/rc_min_accept.py --onnx "$run/onnx/policy.onnx" --out "$run/rc_min_slow.json" \
    --climb-vx 0.25 --full-vx 0.25 --phase2-scale 0.6 --climb-budget 60 --full-budget 90 \
    >"$run/rc_min_slow.log" 2>&1
  echo "RCMIN_SLOW rc=$?" | tee -a "$LOG"
  "$mjpy" mjeval/climb_process_audit.py "$run/onnx/policy.onnx" >"$run/process_audit.json" 2>"$run/process_audit.err"
  echo "PROCESS_AUDIT rc=$?" | tee -a "$LOG"
  start=$end
done
echo "POSTURE_STAIR_DONE $(date -Is)" | tee -a "$LOG"

