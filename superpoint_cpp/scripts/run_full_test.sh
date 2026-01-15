#!/usr/bin/env bash
set -euo pipefail

# End-to-end test covering all configurable parameters.
# Adjust the variables below as needed.

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
BUILD="$ROOT/build"
BIN="$BUILD/superpoint_match"
IMG1="$ROOT/../assets/image1.png"
IMG2="$ROOT/../assets/image2.png"
MODEL="$ROOT/models/superpoint_fixed480x640.onnx"

# Configurable knobs (mirror CLI defaults)
H=480
W=640
NMS_DIST=4
CONF_THRESH=0.015
NN_THRESH=0.7
MAX_KPTS=20          # 0 = unlimited; recommended 600-800
DISPLAY_SCALE=1
NO_DISPLAY=0        # default headless; set to 0 to show window

if [ ! -x "$BIN" ]; then
  echo "Building superpoint_match ..."
  cmake -S "$ROOT" -B "$BUILD"
  cmake --build "$BUILD" -j13
fi

CMD=("$BIN"
  --img1 "$IMG1"
  --img2 "$IMG2"
  --model "$MODEL"
  --H "$H"
  --W "$W"
  --nms_dist "$NMS_DIST"
  --conf_thresh "$CONF_THRESH"
  --nn_thresh "$NN_THRESH"
  --max_kpts "$MAX_KPTS"
  --display_scale "$DISPLAY_SCALE"
)

if [ "$NO_DISPLAY" -eq 1 ]; then
  CMD+=(--no_display)
fi

echo "Running: ${CMD[*]}"
"${CMD[@]}"

# RUNS=10
# LOG="/tmp/superpoint_full_test.log"
# echo "Running $RUNS iterations: ${CMD[*]}"
# echo "Logging to $LOG"
# : > "$LOG"
# for i in $(seq 1 "$RUNS"); do
#   "${CMD[@]}" >> "$LOG"
# done
# echo "Done. Sample timings (first 3):"
# grep -m3 "Timing (ms)" "$LOG" || true

# # Simple aggregate stats (mean over RUNS)
# parse_mean() {
#   local key="$1"
#   grep "Timing (ms)" "$LOG" | sed -n "s/.*${key}=\\([0-9\\.]*\\).*/\\1/p" | awk '{sum+=$1} END{if(NR>0) printf "%.3f", sum/NR; else printf "0.000"}'
# }
# mean_infer1=$(parse_mean "infer1")
# mean_infer2=$(parse_mean "infer2")
# mean_match=$(parse_mean "match")
# mean_total=$(parse_mean "total")
# echo "Mean timings over $RUNS runs (ms): infer1=$mean_infer1, infer2=$mean_infer2, match=$mean_match, total=$mean_total"
