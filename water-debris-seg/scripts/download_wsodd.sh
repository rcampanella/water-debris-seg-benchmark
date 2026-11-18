#!/usr/bin/env bash
# WSODD — OUT OF SCOPE for benchmark v1 (2026-10-07).
set -euo pipefail
SCRATCH="${WATER_DEBRIS_SCRATCH_ROOT:-/scratch-shared/${USER}/water-debris-seg}"

cat <<EOF
WSODD is excluded from water-debris-seg benchmark v1.

Rationale: dataset is on Baidu Pan only (https://github.com/sunjiaen/WSODD#dataset_wsodd).
Ablation 06 cancelled. Use LaRS + FloW + CANSURF for the published benchmark.

If you obtain WSODD manually for a side experiment, target: ${SCRATCH}/data/wsodd/
EOF
exit 3
