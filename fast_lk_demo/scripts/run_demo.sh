#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd -- "$(dirname "$0")" && pwd)"
PROJ_DIR="$(dirname "$SCRIPT_DIR")"
BUILD_DIR="$PROJ_DIR/build"
EXECUTABLE="$BUILD_DIR/fast_lk_demo"

info() { echo "[info] $*"; }
err() { echo "[error] $*" >&2; }

if [[ ! -x "$EXECUTABLE" ]]; then
  info "configuring and building..."
  cmake -S "$PROJ_DIR" -B "$BUILD_DIR"
  cmake --build "$BUILD_DIR" -j
fi

# 运行可执行，默认使用程序内路径与参数；允许透传额外参数
output="$($EXECUTABLE "$@")"
status=$?
printf '%s
' "$output"
if [[ $status -ne 0 ]]; then
  err "executable returned $status"
  exit $status
fi

detected_kp=$(printf '%s
' "$output" | awk '/^detected_kp /{print $2}')
valid_tracks=$(printf '%s
' "$output" | awk '/^valid_tracks /{print $2}')
output_path=$(printf '%s
' "$output" | awk '/^output_path /{print $2}')

if [[ -z "$detected_kp" || -z "$valid_tracks" ]]; then
  err "failed to parse stats from output"
  exit 2
fi

required=$(awk -v d="$detected_kp" 'BEGIN{r=int(0.3*d); if(r<20) r=20; print r}')

if [[ -z "$output_path" ]]; then
  output_path="$PROJ_DIR/output/fast_lk_matches.png"
fi

if [[ ! -s "$PROJ_DIR/$output_path" && ! -s "$output_path" ]]; then
  err "output image missing: $output_path"
  exit 3
fi

info "detected_kp=${detected_kp}, valid_tracks=${valid_tracks}, required=${required}"
info "output_image=${output_path}"

if (( valid_tracks < required )); then
  err "valid_tracks below threshold"
  exit 4
fi

info "demo validation passed"
exit 0
