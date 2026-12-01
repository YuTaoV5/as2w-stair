#!/usr/bin/env bash
# Verify that the vendored runtime + weight reproduces the documented slow acceptance.
# Usage: cd runtime && bash verify_slow.sh   (needs MUJOCO_GL=egl + mujoco/onnxruntime)
set -euo pipefail
cd "$(dirname "$0")/mjeval"

PY=${PY:-python}
ONNX=${ONNX:-../../assets/weights/v52b_0-25/policy.onnx}
OUT=${OUT:-/tmp/rc_min_slow_verify.json}
MIN_PASS=${MIN_PASS:-7}      # official verification (L40) expects 7; other machines may differ
export MUJOCO_GL=${MUJOCO_GL:-egl}

"$PY" rc_min_accept.py --onnx "$ONNX" --out "$OUT" \
  --climb-vx 0.25 --full-vx 0.25 --phase2-scale 0.6 --climb-budget 60 --full-budget 90

"$PY" - "$OUT" <<'PY'
import json, os, sys
d = json.load(open(sys.argv[1]))
passed = [k for k, v in d.items() if v.get("pass")]
cores = [k for k in ("climb_up", "climb_then_fwd", "climb_then_back", "full_course") if d[k].get("pass")]
print(f"slow PASS {len(passed)}/8  core {len(cores)}/4  fails={[k for k,v in d.items() if not v.get('pass')]}")
if len(passed) < int(os.environ.get('MIN_PASS', '7')) or len(cores) < 4:
    raise SystemExit("VERIFY_FAILED: expected 7/8 and core 4/4")
print("VERIFY_OK")
PY
