#!/usr/bin/env bash
# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the license found in the
# LICENSE file in the root directory of this source tree.
#
# Modified from Easy3D for HDBox3D.

set -euo pipefail

NUM_GPUS="${NUM_GPUS:-4}"
EXPERIMENT_DIR="${EXPERIMENT_DIR:-checkpoints/fastbox3d}"
TRAIN_CONFIG="${TRAIN_CONFIG:-configs/default_fastbox3d.yaml}"
export OMP_NUM_THREADS="${OMP_NUM_THREADS:-8}"

torchrun \
    --nnodes=1 \
    --nproc_per_node="$NUM_GPUS" \
    scripts/train.py \
    "$TRAIN_CONFIG" \
    --method fastbox3d \
    --exp_dir "$EXPERIMENT_DIR"
