#!/usr/bin/env bash
# =============================================================================
# merge-v53 : all four official-gait constraints + stair-only mask + SLOW-FRIENDLY
#             training (user 2026-12-01: "在楼梯和斜坡上时候速度要求不高").
#
# Findings this led to:
#  - v51/v52 (few/no strong constraints) collapsed on the downhill ramp 7/8;
#    v51b with --stair-mask-x-max 2.55 recovered fwd/full_course (ramp falls
#    7/8 -> 3/8): the d17n mask must exclude the downhill ramp.
#  - v50 (all four constraints, no mask) kept ramp stability (1/8) but lost
#    climb_then_back.
#  - user: stair/slope speed requirements are low -> train with a narrow command
#    range and less speed pressure so the policy may go slow and stable.
#
# Recipe: all four d17n constraints at v50 strength + mask 2.55;
#         --cmd-min -0.35 --cmd-max 0.35 (slow command domain);
#         --support-gate-speed 0.02 (no speed gate) / --stall-scale -0.5
#         (allow slow approach to the riser); lr 2e-7; 12 x 25 iter;
#         mix fwd 0.8; base v35_best_50-75.
# Every block evaluates BOTH the fast acceptance (0.4/0.5) and the SLOW
# acceptance (climb 0.25 / full 0.25 / phase2 x0.6).
# =============================================================================
set -uo pipefail
W=/root/gpufree-data/as2w-strict-work
cd "$W" || exit 1
export HIM_RSL_PATH=/root/gpufree-data/refs/HIMLoco-for-Go2W-ref/upstream/rsl_rl
export MUJOCO_GL=egl
py=/root/as2w/preflight/isaac-python
mjpy=/root/gpufree-data/mujoco-venv/bin/python

ARGS=(
  --flat-multicmd --merge-terrain --dr-friction-resample
  --native-wheel-servo --leg-action-alpha 0.60 --max-wheel-surface-speed 0.65 --clip-min -1
  --fixed-learning-rate 0.0000002
  --iters 25 --envs 2048 --steps 48 --save-interval 25
  --cmd-min -0.35 --cmd-max 0.35 --init-level 3 --seed 347
  --cmd-mix-forward 0.80 --stuck-steps-limit 250
  --riser-practice --practice-x0 1.0 --practice-tread 0.30 --practice-height 0.17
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

if [ "${SMOKE:-0}" = "1" ]; then
  "$py" train_flat_multicmd.py "${ARGS[@]}" --iters 2 --envs 8 \
    --resume runs/CANDIDATES/v35_best_50-75/model_75.pt --start-iter 0 --out runs/smoke-v53
  echo "SMOKE_EXIT=$?"
  exit $?
fi

root=runs/merge-v53
mkdir -p "$root"
LOG=$root/launch.log
: > "$LOG"
CKPT=runs/CANDIDATES/v35_best_50-75/model_75.pt
echo "MERGE_V53 start $(date -Is) base=$CKPT all4-constraints+mask2.55 slowcmd(0.35,gate0.02,stall-0.5) lr=2e-7 12x25 seed=347" | tee -a "$LOG"
echo "BASE_SHA=$(sha256sum "$CKPT" | cut -d' ' -f1)" | tee -a "$LOG"

start=0
for _blk in $(seq 1 12); do
  end=$((start + 25))
  run=$root/$start-$end
  echo "=== TRAIN $start-$end resume=$CKPT $(date -Is)" | tee -a "$LOG"
  "$py" train_flat_multicmd.py "${ARGS[@]}" \
    --resume "$CKPT" --start-iter "$start" --out "$run" >"$run.log" 2>&1
  rc=$?
  if [ "$rc" -ne 0 ]; then echo "TRAIN_FAILED $start-$end rc=$rc" | tee -a "$LOG"; tail -30 "$run.log" >> "$LOG"; exit 1; fi
  echo "TRAIN_OK $start-$end $(date -Is)" | tee -a "$LOG"
  grep -E "Mean episode (stair_best_mean|stair_best_min|stair_reached_1|stair_process_good|stair_process_bad|stair_leg_band|stair_deep_squat|stair_wheel_roll|stair_step_freq|terrain_level)|Mean reward:" "$run.log" | tail -16 >> "$LOG"
  CKPT=$run/model_$end.pt
  "$py" export_onnx.py --ckpt "$CKPT" --out "$run/onnx" >"$run/export.log" 2>&1 \
    && echo "EXPORT_OK" | tee -a "$LOG" || { echo "EXPORT_FAILED" | tee -a "$LOG"; exit 1; }
  "$mjpy" mjeval/rc_min_accept.py --onnx "$run/onnx/policy.onnx" --out "$run/rc_min.json" >"$run/rc_min.log" 2>&1
  echo "RCMIN_FAST rc=$?" | tee -a "$LOG"
  "$mjpy" mjeval/rc_min_accept.py --onnx "$run/onnx/policy.onnx" --out "$run/rc_min_slow.json" \
    --climb-vx 0.25 --full-vx 0.25 --phase2-scale 0.6 --climb-budget 60 --full-budget 90 \
    >"$run/rc_min_slow.log" 2>&1
  echo "RCMIN_SLOW rc=$?" | tee -a "$LOG"
  "$mjpy" mjeval/climb_process_audit.py "$run/onnx/policy.onnx" >"$run/process_audit.json" 2>"$run/process_audit.err"
  echo "PROCESS_AUDIT rc=$?" | tee -a "$LOG"
  "$mjpy" mjeval/leg_posture_audit.py "$run/onnx/policy.onnx" >"$run/leg_posture.json" 2>"$run/leg_posture.err"
  echo "LEG_POSTURE rc=$?" | tee -a "$LOG"
  grep -E "climb|course" "$run/rc_min.log" | head -10 >> "$LOG"
  start=$end
done
echo "MERGE_V53_DONE $(date -Is)" | tee -a "$LOG"
