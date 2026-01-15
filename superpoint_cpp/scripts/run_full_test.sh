#!/usr/bin/env bash
set -euo pipefail

# End-to-end test covering all configurable parameters.
# Adjust the variables below as needed.

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
BUILD="$ROOT/build"
BIN="$BUILD/superpoint_match"
IMG1="$ROOT/../assets/image1.png"
IMG2="$ROOT/../assets/image2.png"
MODEL="$ROOT/models/superpoint.onnx"

# Configurable knobs (mirror CLI defaults)
H=480
W=640
NMS_DIST=4
CONF_THRESH=0.015
NN_THRESH=0.7
MAX_KPTS=20          # 0 = unlimited
DISPLAY_SCALE=1
NO_DISPLAY=0        # set to 0 to show window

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
  --use_gpu
)

if [ "$NO_DISPLAY" -eq 1 ]; then
  CMD+=(--no_display)
fi

echo "Running: ${CMD[*]}"
"${CMD[@]}"
