#!/usr/bin/env bash
# =============================================================================
# merge-v52b : constraint split - CADENCE levers only (wheel rolling + step freq)
#
# v50 (all four d17n constraints at lr 2e-7) result: leg_band / deep_squat
# penalties grew 8-30x but the replayed posture did not move at all (hip 1/4,
# thigh 3/4, calf 1/4 in-band, identical to base), while step_freq DID work
# (FR 0.27->0.43 s, RR 0.23->0.40 s, RL 0.23->0.33 s) and climb_then_back was
# lost (post-platform reverse phase drives forward then tips at 70 deg).
# => split the levers (single-variable discipline). v51 keeps ONLY the two
#    cadence terms that showed a real behavioural effect:
#      --stair-wheel-roll-scale 0.5   (keep wheels rolling in sync)
#      --stair-step-freq-scale 0.5    (lift cycle >= 0.35 s = lower cadence)
#    posture band / deep squat are OFF here (they get their own arm v52).
# Base = v35_best_50-75 (climb 4/4, rc 5/8); lr 2e-7; 12 x 25 iter.
# =============================================================================
set -uo pipefail
W=/root/gpufree-data/as2w-strict-work
cd "$W" || exit 1
export HIM_RSL_PATH=/root/gpufree-data/refs/HIMLoco-for-Go2W-ref/upstream/rsl_rl
export MUJOCO_GL=egl
py=/root/as2w/preflight/isaac-python
mjpy=/root/gpufree-data/mujoco-venv/bin/python

if [ "${SMOKE:-0}" = "1" ]; then
  "$py" train_flat_multicmd.py \
    --flat-multicmd --merge-terrain --dr-friction-resample \
    --native-wheel-servo --leg-action-alpha 0.60 --max-wheel-surface-speed 0.65 --clip-min -1 \
    --fixed-learning-rate 0.0000001 \
    --iters 2 --envs 8 --steps 48 --save-interval 2 \
    --cmd-min -0.6 --cmd-max 0.6 --init-level 0 --seed 337 \
    --cmd-mix-forward 0.80 --stuck-steps-limit 250 \
    --riser-practice --practice-x0 1.0 --practice-tread 0.30 --practice-height 0.17 \
    --support-rewards --support3-scale 4.0 --airborne-scale -20.0 --same-axle-scale -2.0 \
    --diagonal-scale 0.3 --support2-scale -3.0 \
    --support-gate-speed 0.05 --support-gate-track 0.30 --support-gate-progress 0.5 \
    --stair-rewards --progress-scale 8.0 --stall-scale -2.0 --contact-scale -0.5 \
    --stair-process-gate --stair-process-partial 0.5 --stair-process-bad-scale -0.5 \
    --stair-leg-band-scale 1.0 --stair-leg-band-hip-w 3.0 \
    --stair-deep-squat-scale 2.0 --stair-deep-squat-calf-floor -1.90 --stair-deep-squat-root-floor 0.34 \
    --stair-mask-x-max 2.55 \
    --leg-default-scale 0 \
    --resume runs/merge-v52b/25-50/model_50.pt --start-iter 0 --out runs/smoke-hipcalf-anneal
  echo "SMOKE_EXIT=$?"
  exit $?
fi

root=runs/hipcalf-anneal
mkdir -p "$root"
LOG=$root/launch.log
: > "$LOG"
CKPT=runs/merge-v52b/25-50/model_50.pt
echo "HIPCALF_ANNEAL start $(date -Is) base=$CKPT climber+posture-anneal lr=1e-7 10-iter blocks x24 seed=337" | tee -a "$LOG"
echo "BASE_SHA=$(sha256sum "$CKPT" | cut -d' ' -f1)" | tee -a "$LOG"

start=0
for _blk in $(seq 1 24); do
  end=$((start + 10))
  run=$root/$start-$end
  echo "=== TRAIN $start-$end resume=$CKPT $(date -Is)" | tee -a "$LOG"
  "$py" train_flat_multicmd.py \
    --flat-multicmd --merge-terrain --dr-friction-resample \
    --native-wheel-servo --leg-action-alpha 0.60 --max-wheel-surface-speed 0.65 --clip-min -1 \
    --fixed-learning-rate 0.0000001 \
    --iters 10 --envs 2048 --steps 48 --save-interval 10 \
    --cmd-min -0.6 --cmd-max 0.6 --init-level 3 --seed 337 \
    --cmd-mix-forward 0.80 --stuck-steps-limit 250 \
    --riser-practice --practice-x0 1.0 --practice-tread 0.30 --practice-height 0.17 \
    --support-rewards --support3-scale 4.0 --airborne-scale -20.0 --same-axle-scale -2.0 \
    --diagonal-scale 0.3 --support2-scale -3.0 \
    --support-gate-speed 0.05 --support-gate-track 0.30 --support-gate-progress 0.5 \
    --stair-rewards --progress-scale 8.0 --stall-scale -2.0 --contact-scale -0.5 \
    --stair-process-gate --stair-process-partial 0.5 --stair-process-bad-scale -0.5 \
    --stair-leg-band-scale 1.0 --stair-leg-band-hip-w 3.0 \
    --stair-deep-squat-scale 2.0 --stair-deep-squat-calf-floor -1.90 --stair-deep-squat-root-floor 0.34 \
    --stair-mask-x-max 2.55 \
    --leg-default-scale 0 \
    --resume "$CKPT" --start-iter "$start" --out "$run" >"$run.log" 2>&1
  rc=$?
  if [ "$rc" -ne 0 ]; then echo "TRAIN_FAILED $start-$end rc=$rc" | tee -a "$LOG"; tail -30 "$run.log" >> "$LOG"; exit 1; fi
  echo "TRAIN_OK $start-$end $(date -Is)" | tee -a "$LOG"
  grep -E "Mean episode (stair_best_mean|stair_best_min|stair_reached_1|stair_process_good|stair_process_bad|stair_wheel_roll|stair_step_freq|terrain_level)|Mean reward:" "$run.log" | tail -14 >> "$LOG"
  CKPT=$run/model_$end.pt
  "$py" export_onnx.py --ckpt "$CKPT" --out "$run/onnx" >"$run/export.log" 2>&1 \
    && echo "EXPORT_OK" | tee -a "$LOG" || { echo "EXPORT_FAILED" | tee -a "$LOG"; exit 1; }
  "$mjpy" mjeval/rc_min_accept.py --onnx "$run/onnx/policy.onnx" --out "$run/rc_min.json" >"$run/rc_min.log" 2>&1 \
    && echo "RCMIN_OK" | tee -a "$LOG" || echo "RCMIN_FAILED" | tee -a "$LOG"
  grep -E "climb|course" "$run/rc_min.log" | head -10 >> "$LOG"
  "$mjpy" mjeval/climb_process_audit.py "$run/onnx/policy.onnx" >"$run/process_audit.json" 2>"$run/process_audit.err"
  echo "PROCESS_AUDIT rc=$?" | tee -a "$LOG"
  "$mjpy" mjeval/leg_posture_audit.py "$run/onnx/policy.onnx" >"$run/leg_posture.json" 2>"$run/leg_posture.err"
  echo "LEG_POSTURE rc=$?" | tee -a "$LOG"
  "$mjpy" climb_record_ours.py --onnx "$run/onnx/policy.onnx" --out "$run/climb_200hz.csv" --seconds 20 >"$run/climb_rec.log" 2>&1
  echo "CLIMB_REC rc=$?" | tee -a "$LOG"
  start=$end
done
echo "HIPCALF_ANNEAL_DONE $(date -Is)" | tee -a "$LOG"
