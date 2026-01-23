#!/usr/bin/env bash
set -euo pipefail

# End-to-end FAST+LK demo run, mirroring CLI默认值，可按需修改下方参数。

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
BUILD="$ROOT/build"
BIN="$BUILD/fast_lk_demo"
IMG1="$ROOT/../assets/image1a.png"
IMG2="$ROOT/../assets/image2a.png"
OUTPUT="$ROOT/output/fast_lk_matches.png"
STATS="$ROOT/output/track_stats.txt"

# Configurable knobs (align with main.cpp defaults)
FAST_TH=25
MAX_KP=300
FAST_TYPE=9          # 5=TYPE_5_8, 7=TYPE_7_12, 9=TYPE_9_16
WIN=25
LEVELS=3
ITER=30
EPS=0.01
ERR_TH=5.0
SHOW=1               # 0=不显示窗口，1=显示

if [ ! -x "$BIN" ]; then
  echo "Building fast_lk_demo ..."
  cmake -S "$ROOT" -B "$BUILD"
  cmake --build "$BUILD" -j
fi

CMD=("$BIN"
  --img1 "$IMG1"
  --img2 "$IMG2"
  --output "$OUTPUT"
  --stats "$STATS"
  --fast-th "$FAST_TH"
  --max-kp "$MAX_KP"
  --fast-type "$FAST_TYPE"
  --win "$WIN"
  --levels "$LEVELS"
  --iter "$ITER"
  --eps "$EPS"
  --err-th "$ERR_TH"
)

if [ "$SHOW" -eq 1 ]; then
  CMD+=(--show)
fi

echo "Running: ${CMD[*]}"
"${CMD[@]}"
