#!/usr/bin/env bash
# =============================================================================
# AS2-W v72b · JOINT posture+climb curriculum (ladder fixed, long run)
#
# v72 first blocks (5 cm stair-only, factory-stance base v10c):
#   b1: band 11/12, root 0.358
#   b2: reached_1 0.9375 (all four wheels over riser #1 in 94% envs),
#       stair_best_min 3.64 (of 4 risers), band 11/12, root 0.374
# => the first configuration that keeps the FACTORY posture band while actually
#    climbing. The ladder did not advance because the launcher used isaac-python
#    for the tiny regex parse (stdin not passed through the wrapper) -> fixed to
#    python3 here. Guard rails added: stop if band <8/12 or root <0.30 twice.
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

BASE=$W/runs/v72k/b5_h13/model_250.pt
H_CM=5
ATTEMPT=0
BAD=0
MAX_BLOCKS=${MAX_BLOCKS:-40}

ARGS=(
  --single-step --step-n 2 --step-tread 0.30
  --forward-stair-commands --cmd-min 0.20 --cmd-max 0.35
  --dr-friction-resample
  --native-wheel-servo --leg-action-alpha 0.60 --max-wheel-surface-speed 0.65 --clip-min -1
  --fixed-learning-rate 0.0000005
  --iters 50 --envs 512 --steps 48 --save-interval 50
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
  --official-flat-only --stair-pitch-band-scale 0.5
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
  "$py" train_flat_multicmd.py "${ARGS[@]}" --single-step-height 0.05 --iters 2 --envs 8 \
    --resume "$BASE" --start-iter 0 --out runs/smoke-v72m
  echo "SMOKE_EXIT=$?"
  exit $?
fi

root=runs/v72m
mkdir -p "$root"
LOG=$root/launch.log
: > "$LOG"
CKPT=$BASE
echo "V72M start $(date -Is) base=$CKPT joint curriculum ladder 11->17cm slowcmd0.2-0.35/band0.25/lift14/50iter/rootfloor0.36+pitchgate+flightpractice+2risers+pinned-height max_blocks=$MAX_BLOCKS" | tee -a "$LOG"
echo "BASE_SHA=$(sha256sum "$CKPT" | cut -d' ' -f1)" | tee -a "$LOG"

start=0
for blk in $(seq 1 "$MAX_BLOCKS"); do
  end=$((start + 50))
  h=$(awk "BEGIN{printf \"%.2f\", ${H_CM}/100}")
  run=$root/b${blk}_h${H_CM}
  echo "=== TRAIN blk=$blk $start-$end h=${h}m attempt=$ATTEMPT resume=$CKPT $(date -Is)" | tee -a "$LOG"
  "$py" train_flat_multicmd.py "${ARGS[@]}" --single-step-height "$h" --step-min "$h" \
    --resume "$CKPT" --start-iter "$start" --out "$run" >"$run.log" 2>&1
  rc=$?
  if [ "$rc" -ne 0 ]; then echo "TRAIN_FAILED blk=$blk rc=$rc" | tee -a "$LOG"; tail -30 "$run.log" >> "$LOG"; exit 1; fi
  echo "TRAIN_OK blk=$blk h=${h} $(date -Is)" | tee -a "$LOG"
  grep -E "Mean episode (stair_best_mean|stair_best_min|stair_reached_1)|Mean reward:" "$run.log" | tail -5 >> "$LOG"
  CKPT=$run/model_$end.pt
  "$py" export_onnx.py --ckpt "$CKPT" --out "$run/onnx" >"$run/export.log" 2>&1 \
    && echo "EXPORT_OK" | tee -a "$LOG" || { echo "EXPORT_FAILED" | tee -a "$LOG"; exit 1; }
  "$mjpy" mjeval/rc_min_accept.py --onnx "$run/onnx/policy.onnx" --out "$run/rc_min_fast.json" >"$run/rc_min_fast.log" 2>&1
  echo "RCMIN_FAST rc=$?" | tee -a "$LOG"
  "$mjpy" mjeval/rc_min_accept.py --onnx "$run/onnx/policy.onnx" --out "$run/rc_min_slow.json" \
    --climb-vx 0.25 --full-vx 0.25 --phase2-scale 0.6 --climb-budget 60 --full-budget 90 \
    >"$run/rc_min_slow.log" 2>&1
  echo "RCMIN_SLOW rc=$?" | tee -a "$LOG"
  "$mjpy" climb_record_ours.py --onnx "$run/onnx/policy.onnx" --out "$run/climb_200hz.csv" --seconds 22 >"$run/climb_record.log" 2>&1
  echo "CLIMB_RECORD rc=$?" | tee -a "$LOG"
  "$py" band_report.py "$run/climb_200hz.csv" 2>/dev/null | tee -a "$LOG"

  read -r ADV BAND ROOT < <(python3 - "$run.log" "$run/climb_200hz.csv" <<'PY'
import re, sys
log = open(sys.argv[1], errors="ignore").read()
vals = [float(m) for m in re.findall(r"Mean episode stair_reached_1: ([0-9.]+)", log)]
adv = "1" if vals and vals[-1] >= 0.5 else "0"
band, root = "0", "0"
try:
    csv = open(sys.argv[2], newline="", encoding="utf-8").read().strip().splitlines()
    hdr = csv[0].split(",")
    xi = hdr.index("base_x")
    rows = [r.split(",") for r in csv[1:] if r]
    win = [r for r in rows if 0.6 <= float(r[xi]) <= 3.4]
    import math
    B = {"hip": {"FL": (-0.340, -0.037), "FR": (0.008, 0.355), "RL": (-0.351, -0.106), "RR": (0.115, 0.379)},
         "thigh": {"FL": (0.271, 1.139), "FR": (0.203, 1.147), "RL": (0.442, 1.299), "RR": (0.442, 1.472)},
         "calf": {"FL": (-2.033, -1.143), "FR": (-2.080, -1.156), "RL": (-1.892, -1.149), "RR": (-1.897, -1.171)}}
    n = 0
    for leg in ("FL", "FR", "RL", "RR"):
        for part in ("hip", "thigh", "calf"):
            qi = hdr.index(f"q_{leg}_{part}")
            m = sum(float(r[qi]) for r in win) / max(1, len(win))
            lo, hi = B[part][leg]
            n += int(lo <= m <= hi)
    band = str(n)
    ti = hdr.index("q_FL_thigh"); ci = hdr.index("q_FL_calf")
    TH = 0.212
    th = sum(float(r[ti]) for r in win) / max(1, len(win))
    ca = sum(float(r[ci]) for r in win) / max(1, len(win))
    root = f"{abs(-(TH*math.cos(th)+TH*math.cos(th+ca)))+0.086:.2f}"
except Exception:
    pass
print(adv, band, root)
PY
)
  echo "CHECK adv=$ADV band=$BAND root=$ROOT" | tee -a "$LOG"

  # guard: deep-squat drift (band<8 or root<0.30) twice in a row -> stop
  if python3 -c "import sys; sys.exit(0 if (int('$BAND') < 8 or float('$ROOT') < 0.30) else 1)"; then
    BAD=$((BAD + 1))
    echo "GUARD bad=$BAD (band=$BAND root=$ROOT)" | tee -a "$LOG"
    if [ "$BAD" -ge 2 ]; then echo "STOP_DEEP_SQUAT_DRIFT $(date -Is)" | tee -a "$LOG"; exit 2; fi
  else
    BAD=0
  fi

  if [ "$ADV" = "1" ] && [ "$H_CM" -lt 17 ]; then
    H_CM=$((H_CM + 1)); ATTEMPT=0
    echo "LADDER_ADVANCE -> ${H_CM}cm $(date -Is)" | tee -a "$LOG"
  else
    ATTEMPT=$((ATTEMPT + 1))
    echo "LADDER_HOLD ${H_CM}cm attempt=$ATTEMPT $(date -Is)" | tee -a "$LOG"
  fi
  start=$end
done
echo "V72M_DONE $(date -Is)" | tee -a "$LOG"












