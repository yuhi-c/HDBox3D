# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the license found in the
# LICENSE file in the root directory of this source tree.
#
# Modified from Easy3D for HDBox3D.

from os.path import join

import numpy as np
import torch
from plyfile import PlyData

from methods.common.dataset.point_spacing import get_vsa_parameters


class VoxelDataset:
    def __init__(
        self,
        data_root,
        split,
        voxel_size,
        max_scene_size,
        return_point_data=False,
        vsa=False,
    ):
        self.data_root = data_root
        self.split = split
        self.voxel_size = voxel_size
        self.max_scene_size = max_scene_size
        self.return_point_data = return_point_data
        self.vsa = vsa
        self.objects = self.get_objects()

    def __len__(self):
        return len(self.objects)

    def get_objects(self):

        # Load split data
        object_ids = np.load(join(self.data_root, "single", "object_ids.npy"))
        with open(join(self.data_root, "single", "object_classes.txt")) as f:
            object_classes = [line.strip() for line in f]

        # Get objects
        objects = []
        for i, (scene_name, crop_id) in enumerate(object_ids):
            scene_name = str(scene_name)
            crop_id = int(crop_id)
            crop_path = join(
                self.data_root,
                "single",
                "crops",
                scene_name,
                f"{scene_name}_crop_{crop_id}.ply",
            )
            objects.append((scene_name, crop_id, object_classes[i], crop_path))
        return objects

    def __getitem__(self, index: int):

        # Get scene name
        scene_name, crop_id, object_class, crop_path = self.objects[index]
        target_instance_id = 1

        # Load ply file (list of 3D coordinates with color and instance label)
        ply = PlyData.read(crop_path)
        point_coords = np.vstack([ply["vertex"]["x"], ply["vertex"]["y"], ply["vertex"]["z"]]).T  # [P, 3]
        P = len(point_coords)  # number of points
        point_spacing = None
        voxel_scale = 1.0
        effective_voxel_size = self.voxel_size
        if self.vsa:
            point_spacing, voxel_scale, effective_voxel_size = get_vsa_parameters(
                point_coords,
                self.voxel_size,
            )
        point_colors = np.vstack([ply["vertex"]["R"], ply["vertex"]["G"], ply["vertex"]["B"]]).T / 255  # [P, 3]
        point_instance_id = np.array(ply["vertex"]["label"], dtype=np.int32)  # [P]
        point_coords = torch.tensor(point_coords, dtype=torch.float)
        point_colors = torch.tensor(point_colors, dtype=torch.float)
        point_instance_id = torch.tensor(point_instance_id, dtype=torch.int)
        point_valid = point_instance_id != -1


        # Voxelize
        point_positive_coords = point_coords - point_coords.min(0).values  # make coords >= 0, [P, 3]
        point_voxelized_coords = point_positive_coords / effective_voxel_size
        voxel_coords, point_voxel_id = torch.unique(point_voxelized_coords.int(), dim=0, return_inverse=True)
        V = len(voxel_coords)  # number of voxels
        voxel_coords = voxel_coords.float()  # [V, 3]
        voxel_colors = torch.zeros([V, 3], dtype=torch.float)
        voxel_instance_id = torch.full([V], fill_value=-1, dtype=torch.int)
        voxel_colors[point_voxel_id] = point_colors
        voxel_instance_id[point_voxel_id] = point_instance_id
        voxel_valid = voxel_instance_id != -1  # -1 = invalid

        # Get query positive mask
        query_gt_voxel_mask = torch.full([1, V], dtype=torch.bool, fill_value=False)
        query_gt_point_mask = torch.full([1, P], dtype=torch.bool, fill_value=False)
        query_gt_voxel_mask[0, voxel_instance_id == target_instance_id] = True
        query_gt_point_mask[0, point_instance_id == target_instance_id] = True

        # Normalize voxel coords in [0, 1]
        max_voxel_coord = self.max_scene_size / effective_voxel_size
        voxel_normalized_coords = voxel_coords / max_voxel_coord

        # Normalize voxel colors in [-1, 1]
        voxel_colors = voxel_colors * 2 - 1

        # Define voxel features = [normalized XYZ + RGB]
        voxel_features = torch.cat([voxel_normalized_coords, voxel_colors], dim=-1)  # [V, 6]

        data_dict = {
            "scene_name": scene_name,
            "crop_id": crop_id,
            "object_class": object_class,
            "target_instance_id": target_instance_id,
            "voxel_coords": voxel_coords,  # [V, 3]
            "voxel_features": voxel_features,  # [V, 6]
            "voxel_valid": voxel_valid,  # [V]
            "query_gt_voxel_mask": query_gt_voxel_mask,  # [1, V]
            "point_voxel_id": point_voxel_id,  # [P]
            "point_valid": point_valid,  # [P]
            "query_gt_point_mask": query_gt_point_mask,  # [1, P]
            "voxel_size": effective_voxel_size,
            "voxel_scale": voxel_scale,
        }

        if point_spacing is not None:
            data_dict["point_spacing"] = point_spacing

        if self.return_point_data:
            data_dict.update(
                {
                    "point_coords": point_positive_coords,
                    "point_colors": point_colors,
                }
            )

        return data_dict

    def collate_fn(self, batch):
        assert len(batch) == 1, "Batch size must be 1 (per GPU)"
        return batch[0]
