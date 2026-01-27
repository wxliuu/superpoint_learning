#!/usr/bin/env bash
set -euo pipefail

ROOT="/root/dev/superpoint_learning"
ONNX="$ROOT/desc_testing/output/superpoint_desc_kp.onnx"
IMG1="$ROOT/assets/image1a.png"
IMG2="$ROOT/assets/image2a.png"
BUILD_DIR="/root/dev/superpoint_learning/desc_testing/build"
BIN="$BUILD_DIR/bin/match_point_with_descriptor_onnx"
REF_PREFIX="$ROOT/desc_testing/output/cpp_ref"
WEIGHTS="$ROOT/SuperPointPretrainedNetwork/superpoint_v1.pth"
TMP_LOCAL="$ROOT/desc_testing/tmp"
mkdir -p "$TMP_LOCAL"
export TMPDIR="$TMP_LOCAL"

echo "[1/3] Ensure ONNX exists: $ONNX"
[ -f "$ONNX" ] || { echo "ONNX missing"; exit 1; }

echo "[1b/3] Build C++ binaries"
cmake -S "$ROOT/desc_testing" -B "$BUILD_DIR" >/dev/null
cmake --build "$BUILD_DIR" -j >/dev/null

echo "[2/3] Refresh baseline via Python compare (also dumps ref bins)"
python "$ROOT/desc_testing/tests/compare_pytorch_onnx_desc.py" \
  --image "$IMG1" \
  --onnx "$ONNX" \
  --weights "$WEIGHTS" \
  --max_points 200 \
  --seed 12345 \
  --dump_prefix "$REF_PREFIX"

echo "[3/3] Run C++ match demo with baseline compare"
"$BIN" \
  --model "$ONNX" \
  --img1 "$IMG1" \
  --img2 "$IMG2" \
  --max_points 200 \
  --border_remove 4 \
  --fast_thresh 25 \
  --ref_desc "${REF_PREFIX}_desc.bin" \
  --ref_kp "${REF_PREFIX}_kp.bin" \
  # --no_display

echo "Done."
