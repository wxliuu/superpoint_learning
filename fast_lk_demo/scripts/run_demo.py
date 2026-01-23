#!/usr/bin/env python3
import subprocess
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[2]  # .../superpoint_learning
PROJ_ROOT = Path(__file__).resolve().parents[1]  # .../fast_lk_demo
BUILD_DIR = PROJ_ROOT / "build"
EXECUTABLE = BUILD_DIR / "fast_lk_demo"


def run(cmd, cwd=None):
    res = subprocess.run(cmd, cwd=cwd, capture_output=True, text=True)
    if res.stdout:
        sys.stdout.write(res.stdout)
    if res.stderr:
        sys.stderr.write(res.stderr)
    return res.returncode, res.stdout


def ensure_built():
    BUILD_DIR.mkdir(parents=True, exist_ok=True)
    if EXECUTABLE.exists():
        return True
    print("[build] configuring and building...")
    rc, _ = run(["cmake", "-S", str(PROJ_ROOT), "-B", str(BUILD_DIR)], cwd=PROJ_ROOT)
    if rc != 0:
        return False
    rc, _ = run(["cmake", "--build", str(BUILD_DIR), "-j"], cwd=PROJ_ROOT)
    return rc == 0


def parse_stats(text: str):
    detected = None
    tracks = None
    for line in text.splitlines():
        parts = line.strip().split()
        if len(parts) != 2:
            continue
        key, val = parts
        if key == "detected_kp":
            detected = int(val)
        elif key == "valid_tracks":
            tracks = int(val)
    return detected, tracks


def main():
    if not ensure_built():
        print("[error] build failed", file=sys.stderr)
        return 1

    cmd = [str(EXECUTABLE)]  # 默认不显示窗口，使用程序内默认路径
    rc, out = run(cmd, cwd=PROJ_ROOT)
    if rc != 0:
        print(f"[error] executable returned {rc}", file=sys.stderr)
        return rc

    detected, tracks = parse_stats(out)
    if detected is None or tracks is None:
        print("[error] failed to parse stats from output", file=sys.stderr)
        return 2

    required = max(20, int(0.3 * detected))
    output_img = (PROJ_ROOT / "output" / "fast_lk_matches.png").resolve()
    if not output_img.exists() or output_img.stat().st_size == 0:
        print(f"[error] output image missing: {output_img}", file=sys.stderr)
        return 3

    print(f"[info] detected_kp={detected}, valid_tracks={tracks}, required={required}")
    print(f"[info] output_image={output_img}")

    if tracks < required:
        print("[error] valid_tracks below threshold", file=sys.stderr)
        return 4

    print("[ok] demo validation passed")
    return 0


if __name__ == "__main__":
    sys.exit(main())
