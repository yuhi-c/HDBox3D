# Copyright (c) 2026 HDBox3D Authors.
#
# This source code is licensed under the license found in the
# LICENSE file in the root directory of this source tree.

import numpy as np
from scipy.spatial import cKDTree

# Mean nearest neighbor distance of the raw ScanNet training points
SCANNET_TRAIN_POINT_SPACING_M = 0.0131

# Return the exact mean distance from each point to its nearest peer.
def mean_nearest_neighbor_distance(point_coords: np.ndarray) -> float:
    tree = cKDTree(
        point_coords,
        compact_nodes=False,
        balanced_tree=False,
    )
    # k=2 includes the query point itself and then its nearest other point.
    distances = tree.query(point_coords, k=2, workers=1)[0][:, 1]
    return float(distances.mean(dtype=np.float64))


def get_vsa_parameters(
    point_coords: np.ndarray,
    base_voxel_size: float,
) -> tuple[float, float, float]:
    # Return target spacing, VSA scale, and the aligned voxel size.
    target_spacing = mean_nearest_neighbor_distance(point_coords)
    spacing_ratio = target_spacing / SCANNET_TRAIN_POINT_SPACING_M
    voxel_scale = max(1.0, spacing_ratio)
    return target_spacing, voxel_scale, base_voxel_size * voxel_scale
