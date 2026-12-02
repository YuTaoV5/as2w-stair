#!/usr/bin/env bash
# =============================================================================
# AS2-W V77 · FINER LADDER (0.5 cm steps) — bridge the 8->9 cm cliff
#
# v72r/v73: 8 cm 0.55-0.59, 9 cm only 0.34, and every training block at 9 cm
# degrades from that base (v74 relaxed posture -> 0.10, v75 without lift/flight
# -> 0.22). The 8->9 jump looks like a 1 cm cliff, so the next step is simply a
# finer curriculum: 8.0 -> 8.5 -> 9.0 ... with 5 mm increments, keeping the
# proven 8 cm recipe (flight practice, lift 14, nose-up, ref track 2.0,
# band 0.25, root 0.36, cmd 0.40-0.55, best-checkpoint).
# =============================================================================
set -uo pipefail
W=/root/gpufree-data/as2w-v70-20261201
SHARED=/root/gpufree-data/as2w-strict-work
cd "$W" || exit 1
export HIM_RSL_PATH=$SHARED/upstream/HIMLoco-for-Go2W/rsl_rl
export MUJOCO_GL=egl
export AS2W_ASSET_URDF=$SHARED/assets/as2w_wheelcyl.urdf
export AS2W_ASSET_USD_NAME=as2w_wheelcyl.usda
py=/root/as2w/preflight/isaac-python
mjpy=/root/gpufree-data/mujoco-venv/bin/python

BASE=$W/runs/v73/b1_h8/model_50.pt
H_MM=80
ATTEMPT=0
BAD=0
BEST_SCORE=-1
BEST_CKPT=$BASE
BEST_TAG=base
MAX_BLOCKS=${MAX_BLOCKS:-40}

ARGS=(
  --single-step --step-n 2 --step-tread 0.30
  --forward-stair-commands --cmd-min 0.40 --cmd-max 0.55
  --dr-friction-resample
  --native-wheel-servo --leg-action-alpha 0.60 --max-wheel-surface-speed 0.65 --clip-min -1
  --fixed-learning-rate 0.0000001
  --iters 25 --envs 512 --steps 48 --save-interval 25
  --seed 601
  --stuck-steps-limit 250
  --support-rewards --support3-scale 0.5 --airborne-scale -20.0 --same-axle-scale -1.0
  --diagonal-scale 0.1 --support2-scale -1.0
  --support-gate-speed 0.05 --support-gate-track 0.30 --support-gate-progress 0.5
  --flight-practice --qualify-flight-speed
  --flight-riser-peak-cost 3.0 --flight-balanced-lift-scale 4.0
  --flight-full-height-landing --flight-lift-landing-scale 0.8
  --flight-check-leg-retraction --flight-landing-dwell-bonus 0.6
  --stair-rewards --progress-scale 20.0 --stall-scale -0.5 --contact-scale -0.2
  --official-flat-only --stair-pitch-band-scale 0.5 --stair-nose-up-scale 1.0
  --stair-ref-track-scale 2.0 --stair-ref-path $W/refs/factory_stair_cycle_193050.npz --stair-ref-sigma 0.35
  --official-tilt-scale 8.0 --official-roll-scale 4.0 --official-upright-scale 0.5
  --official-posture-max-scale 1.0 --official-base-height-target 0.45
  --stair-leg-band-scale 0.25 --stair-leg-band-hip-w 3.0
  --stair-deep-squat-scale 0.5 --stair-deep-squat-calf-floor -1.90 --stair-deep-squat-root-floor 0.34
  --stair-root-floor-scale 2.0 --stair-root-floor-h 0.36
  --lift-bonus-scale 14.0 --lift-bonus-min-s 0.03 --lift-bonus-cap-s 0.15
  --stair-mask-x-max 2.55
  --leg-default-scale 0
)

if [ "${SMOKE:-0}" = "1" ]; then
  "$py" train_flat_multicmd.py "${ARGS[@]}" --single-step-height 0.08 --step-min 0.08 --iters 2 --envs 8 \
    --resume "$BASE" --start-iter 0 --out runs/smoke-V77
  echo "SMOKE_EXIT=$?"
  exit $?
fi

root=runs/v77
mkdir -p "$root"
LOG=$root/launch.log
: > "$LOG"
CKPT=$BASE
echo "V77 start $(date -Is) base=$CKPT 5mm-ladder from ${H_MM}mm" | tee -a "$LOG"
echo "BASE_SHA=$(sha256sum "$CKPT" | cut -d' ' -f1)" | tee -a "$LOG"

start=0
for blk in $(seq 1 "$MAX_BLOCKS"); do
  end=$((start + 25))
  h=$(awk "BEGIN{printf \"%.3f\", ${H_MM}/1000}")
  run=$root/b${blk}_h${H_MM}
  echo "=== TRAIN blk=$blk $start-$end h=${h}m attempt=$ATTEMPT resume=$CKPT $(date -Is)" | tee -a "$LOG"
  "$py" train_flat_multicmd.py "${ARGS[@]}" --single-step-height "$h" --step-min "$h" \
    --resume "$CKPT" --start-iter "$start" --out "$run" >"$run.log" 2>&1
  rc=$?
  if [ "$rc" -ne 0 ]; then echo "TRAIN_FAILED blk=$blk rc=$rc" | tee -a "$LOG"; tail -30 "$run.log" >> "$LOG"; exit 1; fi
  echo "TRAIN_OK blk=$blk h=${h} $(date -Is)" | tee -a "$LOG"
  grep -E "Mean episode (stair_best_mean|stair_best_min|stair_reached_1)|Mean reward:" "$run.log" | tail -5 >> "$LOG"

  CKPT_BLOCK=$run/model_$end.pt
  "$py" export_onnx.py --ckpt "$CKPT_BLOCK" --out "$run/onnx" >"$run/export.log" 2>&1 \
    && echo "EXPORT_OK" | tee -a "$LOG" || { echo "EXPORT_FAILED" | tee -a "$LOG"; exit 1; }
  "$mjpy" mjeval/rc_min_accept.py --onnx "$run/onnx/policy.onnx" --out "$run/rc_min_fast.json" >"$run/rc_min_fast.log" 2>&1
  echo "RCMIN_FAST rc=$?" | tee -a "$LOG"
  "$mjpy" mjeval/rc_min_accept.py --onnx "$run/onnx/policy.onnx" --out "$run/rc_min_slow.json" \
    --climb-vx 0.25 --full-vx 0.25 --phase2-scale 0.6 --climb-budget 60 --full-budget 90 \
    >"$run/rc_min_slow.log" 2>&1
  echo "RCMIN_SLOW rc=$?" | tee -a "$LOG"
  "$mjpy" climb_record_ours.py --onnx "$run/onnx/policy.onnx" --out "$run/climb_200hz.csv" --seconds 22 >"$run/climb_record.log" 2>&1
  BOUT=$("$py" band_report.py "$run/climb_200hz.csv" 2>/dev/null)
  echo "$BOUT" | tee -a "$LOG"

  read -r SCORE ADV BAND ROOT < <(python3 - "$run.log" "$BOUT" <<'PY'
import re, sys
log = open(sys.argv[1], errors="ignore").read()
vals = [float(m) for m in re.findall(r"Mean episode stair_reached_1: ([0-9.]+)", log)]
score = max(vals[-3:]) if vals else 0.0
adv = "1" if score >= 0.5 else "0"
band, root = "0", "0"
bout = sys.argv[2]
m = re.search(r"BAND (\d+)/12", bout)
if m: band = m.group(1)
m = re.search(r"root_h ([0-9.]+)", bout)
if m: root = m.group(1)
print(f"{score:.4f}", adv, band, root)
PY
)
  echo "CHECK score=$SCORE adv=$ADV band=$BAND root=$ROOT" | tee -a "$LOG"

  if python3 -c "import sys; sys.exit(0 if float('$SCORE') > float('$BEST_SCORE') else 1)"; then
    BEST_SCORE=$SCORE; BEST_CKPT=$CKPT_BLOCK; BEST_TAG=blk$blk
    echo "BEST_UPDATE ${BEST_SCORE} (${BEST_TAG})" | tee -a "$LOG"
  fi

  if python3 -c "import sys; sys.exit(0 if (int('$BAND') < 8 or float('$ROOT') < 0.30) else 1)"; then
    BAD=$((BAD + 1)); echo "GUARD bad=$BAD (band=$BAND root=$ROOT)" | tee -a "$LOG"
    if [ "$BAD" -ge 2 ]; then echo "STOP_DEEP_SQUAT_DRIFT $(date -Is)" | tee -a "$LOG"; exit 2; fi
  else
    BAD=0
  fi

  if python3 -c "import sys; sys.exit(0 if float('$BEST_SCORE') >= 0.5 else 1)" && [ "$H_MM" -lt 170 ]; then
    H_MM=$((H_MM + 5)); ATTEMPT=0; BEST_SCORE=-1
    echo "LADDER_ADVANCE -> ${H_MM}mm $(date -Is)" | tee -a "$LOG"
  else
    ATTEMPT=$((ATTEMPT + 1))
    echo "LADDER_HOLD ${H_MM}mm attempt=$ATTEMPT best=$BEST_SCORE $(date -Is)" | tee -a "$LOG"
  fi
  CKPT=$BEST_CKPT
  start=$end
done
echo "V77_DONE $(date -Is)" | tee -a "$LOG"

