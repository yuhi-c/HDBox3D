# Copyright (c) 2026 HDBox3D Authors.
#
# This source code is licensed under the license found in the
# LICENSE file in the root directory of this source tree.

from dataclasses import dataclass

import torch

# A local FastBox3D region derived from the previous mask and latest click.
@dataclass(frozen=True)
class SpatialRegion:
    voxel_mask: torch.Tensor
    voxel_indices: torch.Tensor
    box_min: torch.Tensor
    box_max: torch.Tensor


# Expand a box symmetrically so that each side is scaled by `expansion_ratio`.
def expand_box(
    box_min: torch.Tensor,
    box_max: torch.Tensor,
    expansion_ratio: float,
) -> tuple[torch.Tensor, torch.Tensor]:
    side_length = box_max - box_min + 1
    extra_each_side = torch.ceil((side_length * expansion_ratio - side_length) / 2)
    expanded_min = box_min - extra_each_side
    expanded_max = box_max + extra_each_side
    return expanded_min, expanded_max


def ensure_min_extent(
    box_min: torch.Tensor,
    box_max: torch.Tensor,
    min_voxels: int,
) -> tuple[torch.Tensor, torch.Tensor]:
    # Symmetrically grow a box so every axis spans at least `min_voxels` voxels.
    side_length = box_max - box_min + 1
    deficit = (min_voxels - side_length).clamp(min=0)
    extra_each_side = torch.ceil(deficit / 2)
    return box_min - extra_each_side, box_max + extra_each_side


@torch.no_grad()
def build_spatial_region(
    voxel_coords: torch.Tensor,
    previous_mask: torch.Tensor,
    click_voxel_id: torch.Tensor,
    click_label: torch.Tensor,
    expansion_ratio: float = 1.5,
) -> SpatialRegion:
    # If there is no previous mask, select the whole scene
    if not previous_mask.any():
        voxel_mask = torch.ones_like(previous_mask)
        voxel_indices = torch.arange(voxel_coords.size(0), device=voxel_coords.device)
        box_min = voxel_coords.min(dim=0).values
        box_max = voxel_coords.max(dim=0).values
        return SpatialRegion(
            voxel_mask=voxel_mask,
            voxel_indices=voxel_indices,
            box_min=box_min,
            box_max=box_max,
        )

    # Selected mask includes previous mask and current click
    selected_mask = previous_mask.clone()
    selected_mask[click_voxel_id] = (
        selected_mask[click_voxel_id] | click_label.ne(2)
    )

    # Get the minimal box containing the previous mask and the current click
    selected_coords = voxel_coords[selected_mask]
    minimal_box_min = selected_coords.min(dim=0).values
    minimal_box_max = selected_coords.max(dim=0).values

    # Expand the box by expansion_ratio
    box_min, box_max = expand_box(minimal_box_min, minimal_box_max, expansion_ratio)

    voxel_mask = ((voxel_coords >= box_min) & (voxel_coords <= box_max)).all(dim=1)
    voxel_indices = torch.nonzero(voxel_mask, as_tuple=False).flatten()

    return SpatialRegion(
        voxel_mask=voxel_mask,
        voxel_indices=voxel_indices,
        box_min=box_min,
        box_max=box_max,
    )
