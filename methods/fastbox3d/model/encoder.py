# Copyright (c) 2026 HDBox3D Authors.
#
# This source code is licensed under the license found in the
# LICENSE file in the root directory of this source tree.

# FastBox3D-specific configuration for the shared sparse U-Net encoder.

from methods.common.model.encoder import VoxelEncoder as CommonVoxelEncoder


class VoxelEncoder(CommonVoxelEncoder):
    def __init__(
        self,
        input_channels=6,
        output_channels=32,
        block_reps=2,
        blocks=5,
        normalize_before=True,
        return_blocks=True,
    ):
        super().__init__(
            input_channels=input_channels,
            output_channels=output_channels,
            block_reps=block_reps,
            blocks=blocks,
            normalize_before=normalize_before,
            return_blocks=return_blocks,
        )
