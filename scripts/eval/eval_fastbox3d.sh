#!/usr/bin/env bash
# Copyright (c) 2026 HDBox3D Authors.
#
# This source code is licensed under the license found in the
# LICENSE file in the root directory of this source tree.

set -euo pipefail

: "${DATA_ROOT:?Set DATA_ROOT to the dataset directory}"
: "${CHECKPOINT:?Set CHECKPOINT to a FastBox3D checkpoint}"

DATA_MODE="${DATA_MODE:-full_scene}"
OUTPUT_DIR="${OUTPUT_DIR:-results/fastbox3d}"

python scripts/evaluate.py \
    --method fastbox3d \
    --data_mode "$DATA_MODE" \
    --data_root "$DATA_ROOT" \
    --checkpoint "$CHECKPOINT" \
    --output_dir "$OUTPUT_DIR" \
    --voxel_size 0.05 \
    --max_scene_size 40 \
    --num_clicks 10 \
    --expansion_ratio 1.7 \
    "$@"
