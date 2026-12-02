#!/usr/bin/env bash
# =============================================================================
# AS2-W v87 · 4000-iter stair+flat(30%) long run at 7 cm, best-checkpoint
#   user: 4000轮, 不按块汇报, 保存最佳权重; 70/30 楼梯+平地, vx/vy/wz;
#   factory posture, no deep squat.
# - stair tiles: pinned 7 cm (the height where 30% flat still keeps reached_1
#   ~0.5; 9 cm is too fragile for mixed training -- v81/v86 evidence)
# - 160 blocks x 25 iters = 4000 iters; checkpoint every block
# - every 10 blocks: export + real-course eval + band report (diagnostic only)
# - best weight chosen by training-side stair_reached_1 (max of last 3)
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
mjpy=/root/gpufree-data/mujoco-venv/bin/python

BASE=$W/runs/v72m/b3_h7/model_100.pt
H_MM=70
MAX_BLOCKS=${MAX_BLOCKS:-160}
BEST_SCORE=-1
BEST_CKPT=$BASE
BEST_TAG=base

ARGS=(
  --single-step --step-n 2 --step-tread 0.30 --single-step-height 0.07 --step-min 0.07
  --stair-flat-mix --stair-cmd-min 0.40 --stair-cmd-max 0.55
  --cmd-min -0.40 --cmd-max 0.40
  --dr-friction-resample
  --native-wheel-servo --leg-action-alpha 0.60 --max-wheel-surface-speed 0.65 --clip-min -1
  --fixed-learning-rate 0.0000001
  --iters 25 --envs 512 --steps 48 --save-interval 25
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
  --stair-mask-x-max 2.55
  --leg-default-scale 0
)

if [ "${SMOKE:-0}" = "1" ]; then
  "$py" train_flat_multicmd.py "${ARGS[@]}" --iters 2 --envs 8 \
    --resume "$BASE" --start-iter 0 --out runs/smoke-v87
  echo "SMOKE_EXIT=$?"
  exit $?
fi

root=runs/v87
mkdir -p "$root"
LOG=$root/launch.log
: > "$LOG"
CKPT=$BASE
echo "V87 start $(date -Is) base=$CKPT 4000 iters (${MAX_BLOCKS}x25) 7cm 70/30 mix best-by-reached_1" | tee -a "$LOG"
echo "BASE_SHA=$(sha256sum "$CKPT" | cut -d' ' -f1)" | tee -a "$LOG"

start=0
for blk in $(seq 1 "$MAX_BLOCKS"); do
  end=$((start + 25))
  run=$root/b${blk}
  "$py" train_flat_multicmd.py "${ARGS[@]}" \
    --resume "$CKPT" --start-iter "$start" --out "$run" >"$run.log" 2>&1
  rc=$?
  if [ "$rc" -ne 0 ]; then echo "TRAIN_FAILED blk=$blk rc=$rc" | tee -a "$LOG"; tail -30 "$run.log" >> "$LOG"; exit 1; fi
  CKPT=$run/model_$end.pt
  SCORE=$(python3 - "$run.log" <<'PY'
import re, sys
t = open(sys.argv[1], errors="ignore").read()
v = [float(m) for m in re.findall(r"Mean episode stair_reached_1: ([0-9.]+)", t)]
print(f"{max(v[-3:]) if v else 0.0:.4f}")
PY
)
  if python3 -c "import sys; sys.exit(0 if float('$SCORE') > float('$BEST_SCORE') else 1)"; then
    BEST_SCORE=$SCORE; BEST_CKPT=$CKPT; BEST_TAG=blk$blk
    echo "BEST_UPDATE $BEST_SCORE $BEST_TAG $(date -Is)" | tee -a "$LOG"
  fi
  if [ $((blk % 10)) -eq 0 ]; then
    d=$root/eval_b$blk; mkdir -p "$d"
    "$py" export_onnx.py --ckpt "$CKPT" --out "$d/onnx" >"$d/export.log" 2>&1
    "$mjpy" mjeval/rc_min_accept.py --onnx "$d/onnx/policy.onnx" --out "$d/rc_min_slow.json" \
      --climb-vx 0.25 --full-vx 0.25 --phase2-scale 0.6 --climb-budget 60 --full-budget 90 >"$d/rc_min_slow.log" 2>&1
    "$mjpy" flatmc_eval_mj.py --onnx "$d/onnx/policy.onnx" --out "$d/flatmc.json" >"$d/flatmc.log" 2>&1
    echo "EVAL blk=$blk reached=$SCORE core=$(grep -c '\"pass\": true' "$d/rc_min_slow.json" 2>/dev/null)" | tee -a "$LOG"
  fi
  start=$end
done

mkdir -p "$root/BEST"
cp "$BEST_CKPT" "$root/BEST/model_best.pt"
"$py" export_onnx.py --ckpt "$root/BEST/model_best.pt" --out "$root/BEST/onnx" >"$root/BEST/export.log" 2>&1
echo "BEST_CKPT=$BEST_CKPT score=$BEST_SCORE tag=$BEST_TAG" | tee -a "$LOG"
sha256sum "$root/BEST/model_best.pt" "$root/BEST/onnx/policy.onnx" | tee -a "$LOG"
echo "V87_DONE $(date -Is)" | tee -a "$LOG"
