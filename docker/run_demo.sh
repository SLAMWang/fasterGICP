#!/bin/bash
# FasterGICP KITTI demo: runs the upstream gicp_kitti program on one KITTI odometry sequence twice,
#   1. FasterGICP  (use_sampling=1, use_prob_kernal=1: both acceptance-rejection filters on)
#   2. fast_gicp baseline (use_sampling=0, use_prob_kernal=0: same code with both filters off)
# and evaluates both trajectories with the KITTI odometry metric.
#
# Environment:
#   KITTI_DATA   directory with <SEQ>/velodyne/*.bin, <SEQ>/poses.txt (fetched if missing)   [/data]
#   SEQ          KITTI odometry sequence                                                     [04]
#   MAX_FRAMES   only fetch the first N scans when downloading (0 = whole sequence)           [0]
#   MATCHING     s = scan-to-scan, m = scan-to-model (upstream use_scan2model)               [s]
#   RES          voxel resolution of source and target (upstream default 0.15)               [0.15]
#   MAX_T_ERR    PASS threshold on the FasterGICP KITTI translational error (%)              [3.0]
#   OMP_NUM_THREADS  OpenMP threads of the registration                                     [3]
#   GICP_OUT     directory for trajectories/logs (default: a fresh temporary directory)
set -euo pipefail

DATA=${KITTI_DATA:-/data}
SEQ=${SEQ:-04}
MATCHING=${MATCHING:-s}
RES=${RES:-0.15}
MAX_T_ERR=${MAX_T_ERR:-3.0}
BIN=${GICP_BIN:-/opt/fastergicp/build/gicp_kitti}
export OMP_NUM_THREADS=${OMP_NUM_THREADS:-3}
HERE=$(cd "$(dirname "$0")" && pwd)

if [ ! -f "$DATA/$SEQ/poses.txt" ] || [ -z "$(ls -A "$DATA/$SEQ/velodyne" 2>/dev/null)" ]; then
    echo "[demo] fetching KITTI seq $SEQ into $DATA"
    python3 "$HERE/fetch_kitti.py" --seq "$SEQ" --out "$DATA" --max-frames "${MAX_FRAMES:-0}"
fi
NSCANS=$(find "$DATA/$SEQ/velodyne" -name '*.bin' | wc -l)

OUT=${GICP_OUT:-$(mktemp -d)}
mkdir -p "$OUT"
WORK=$(mktemp -d)
# gicp_kitti reads ../include/settings.txt relative to its working directory and expects
# <kitti_path>sequences/<seq>/velodyne
mkdir -p "$WORK/include" "$WORK/build" "$WORK/kitti/sequences"
ln -s "$(cd "$DATA/$SEQ" && pwd)" "$WORK/kitti/sequences/$SEQ"

declare -A TERR
run_cfg() {  # name sampling kernel
    local name=$1 sampling=$2 kernel=$3
    cat > "$WORK/include/settings.txt" <<EOF
%YAML:1.0
---
resolution_source: "$RES"
resolution_target: "$RES"
use_prob_kernal: "$kernel"
use_sampling: "$sampling"
use_scan2model: "$MATCHING"
kitti_path: "$WORK/kitti/"
kitti_sequence: "$SEQ"
save_path: "$OUT/${name}_"
gt_pose_path: "$WORK/kitti/sequences/$SEQ/poses.txt"
EOF
    echo "[demo] === $name: seq $SEQ, $NSCANS scans, use_sampling=$sampling use_prob_kernal=$kernel use_scan2model=$MATCHING res=$RES"
    local t0 t1
    t0=$(date +%s.%N)
    (cd "$WORK/build" && xvfb-run -a -s "-screen 0 640x480x24" "$BIN") > "$OUT/${name}.log" 2>&1 || {
        echo "[demo] $name: gicp_kitti failed"; tail -20 "$OUT/${name}.log"; return 1; }
    t1=$(date +%s.%N)
    grep -E "fps|ave filter" "$OUT/${name}.log" | sed "s/^/[gicp] /"
    local traj
    traj=$(ls "$OUT/${name}_traj${SEQ}_"*.txt)
    python3 - "$OUT" "$name" "$t0" "$t1" "$NSCANS" <<'PY'
import glob, sys
import numpy as np
out, name, t0, t1, n = sys.argv[1], sys.argv[2], float(sys.argv[3]), float(sys.argv[4]), int(sys.argv[5])
with open(glob.glob("%s/%s_pose_errors_*.txt" % (out, name))[0]) as f:
    pe = np.array([[float(v) for v in line.split()] for line in f.readlines()[:n - 1]])
with open("%s/%s.log" % (out, name)) as f:
    ms = np.array([float(line.split()[2]) for line in f if line.startswith("[align_ms]")])
print("[demo] %s: gicp.align() %.1f ms/scan mean (%.1f ms/scan for scans > 50, where the filters act); "
      "wall time %.1f s incl. I/O, voxelization and Xvfb viewer" % (name, ms.mean(), ms[50:].mean(), t1 - t0))
print("[demo] %s: per-frame relative error vs GT: mean %.3f m / %.3f deg"
      % (name, pe[:, 0].mean(), np.degrees(pe[:, 1]).mean()))
PY
    python3 "$HERE/eval_kitti.py" "$DATA/$SEQ" "$traj" | tee "$OUT/${name}_eval.txt"
    TERR[$name]=$(sed -n 's/.*translational error \([0-9.]*\) %.*/\1/p' "$OUT/${name}_eval.txt")
}

run_cfg fastergicp 1 1
run_cfg fast_gicp_baseline 0 0
rm -rf "$WORK"
echo "[demo] outputs in $OUT"

t=${TERR[fastergicp]:-}
if [ -n "$t" ] && awk -v t="$t" -v m="$MAX_T_ERR" 'BEGIN { exit !(t + 0 < m + 0) }'; then
    echo "[demo] RESULT: PASS (KITTI seq $SEQ: FasterGICP t_err $t % < $MAX_T_ERR %, baseline ${TERR[fast_gicp_baseline]:-?} %)"
else
    echo "[demo] RESULT: FAIL (KITTI seq $SEQ: FasterGICP t_err ${t:-n/a} %, threshold $MAX_T_ERR %)"
    exit 1
fi
