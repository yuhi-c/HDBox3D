# Copyright (c) 2026 HDBox3D Authors.
#
# This source code is licensed under the license found in the
# LICENSE file in the root directory of this source tree.

from dataclasses import dataclass

import torch

from methods.common.model.space_limitation import ensure_min_extent, expand_box

_MIN_ENCODER_BOX_VOXELS = 32
_CDIST_TARGET_BYTES = 128 * 1024**2


@dataclass
class FineFeatureCache:
    box_min: torch.Tensor
    box_max: torch.Tensor
    global_coords: torch.Tensor
    embeddings: torch.Tensor
    point_ids: torch.Tensor
    point_voxel_rows: torch.Tensor
    representative_point_ids: torch.Tensor


def _get_farthest_error_point(error_mask, point_coords):
    error_ids = torch.nonzero(error_mask, as_tuple=False).flatten()
    non_error_ids = torch.nonzero(~error_mask, as_tuple=False).flatten()
    if error_ids.numel() == 0 or non_error_ids.numel() == 0:
        return None, -float("inf")

    error_coords = point_coords[error_ids].float()
    non_error_coords = point_coords[non_error_ids].float()
    rows_per_chunk = max(
        1,
        _CDIST_TARGET_BYTES // (len(non_error_coords) * error_coords.element_size()),
    )
    best_distance = -float("inf")
    best_error_id = None
    with torch.autocast(device_type="cuda", enabled=False):
        for start in range(0, len(error_coords), rows_per_chunk):
            end = min(start + rows_per_chunk, len(error_coords))
            min_distances = torch.cdist(
                error_coords[start:end],
                non_error_coords,
            ).min(dim=1).values
            chunk_distance, chunk_id = min_distances.max(dim=0)
            if chunk_distance.item() > best_distance:
                best_distance = chunk_distance.item()
                best_error_id = error_ids[start + int(chunk_id)]
    return best_error_id, best_distance


def get_point_interaction(
    point_logits,
    gt_point_mask,
    point_valid,
    point_coords,
):
    # Apply the FastBox3D click rule directly to the original points.

    # Get TP, FP, TN and FN masks
    predicted = point_logits.sigmoid() > 0.5
    true_positive = gt_point_mask > 0
    true_negative = (~true_positive) & point_valid
    false_positive = predicted & true_negative
    false_negative = (~predicted) & true_positive

    # Select the center of the largest FP or FN error
    selected_point_id = None
    selected_label = 2
    selected_distance = -float("inf")
    for error_mask, label in ((false_positive, 0), (false_negative, 1)):
        point_id, distance = _get_farthest_error_point(
            error_mask,
            point_coords,
        )
        if point_id is not None and distance > selected_distance:
            selected_point_id = point_id
            selected_label = label
            selected_distance = distance

    # Return an invalid click when no error remains
    if selected_point_id is None:
        selected_point_id = torch.zeros(
            [], dtype=torch.long, device=point_logits.device
        )
    selected_label = torch.tensor(
        selected_label,
        dtype=torch.long,
        device=point_logits.device,
    )
    return selected_point_id, selected_label


def get_point_interactions(
    Q,
    previous_point_logits,
    query_click_coords_m,
    query_click_labels,
    gt_point_mask,
    point_valid,
    point_coords,
):
    # Simulate one click per query and append it to each query's history.
    for q_i in range(Q):
        point_id, label = get_point_interaction(
            previous_point_logits[q_i],
            gt_point_mask[q_i],
            point_valid,
            point_coords,
        )
        query_click_coords_m[q_i] = torch.cat(
            [query_click_coords_m[q_i], point_coords[point_id].view(1, 3)],
            dim=0,
        )
        query_click_labels[q_i] = torch.cat(
            [query_click_labels[q_i], label.view(1)],
            dim=0,
        )


def is_inside_box(coords, box_min, box_max):
    return ((coords >= box_min) & (coords <= box_max)).all(dim=1)


def cache_contains(cache, box_min, box_max):
    return bool(
        ((box_min >= cache.box_min) & (box_max <= cache.box_max)).all()
    )


def get_representative_point_ids(point_ids, point_voxel_rows, voxel_count):
    # Choose the last original point assigned to each voxel.

    local_point_ids = torch.arange(
        len(point_ids),
        device=point_ids.device,
        dtype=torch.long,
    )
    representative_local_ids = torch.full(
        [voxel_count],
        fill_value=-1,
        device=point_ids.device,
        dtype=torch.long,
    )
    representative_local_ids.scatter_reduce_(
        0,
        point_voxel_rows,
        local_point_ids,
        reduce="amax",
        include_self=True,
    )
    return point_ids[representative_local_ids]


def build_fine_boxes(
    point_fine_coords,
    previous_point_logits,
    point_valid,
    latest_click_coord_m,
    latest_click_label,
    fine_voxel_size,
    transformer_expansion,
    encoder_expansion,
):
    with torch.no_grad():
        # Get the minimum box containing the previous mask and latest click
        selected_point_mask = (
            (previous_point_logits.sigmoid() >= 0.5) & point_valid
        )
        selected_coords = point_fine_coords[selected_point_mask]
        latest_click_fine = torch.floor(
            latest_click_coord_m / fine_voxel_size
        )
        if int(latest_click_label) != 2:
            selected_coords = torch.cat(
                [selected_coords, latest_click_fine.view(1, 3)],
                dim=0,
            )
        if selected_coords.numel() == 0:
            selected_coords = latest_click_fine.view(1, 3)

        minimal_min = selected_coords.min(dim=0).values
        minimal_max = selected_coords.max(dim=0).values

        # Expand the Transformer and encoder boxes independently
        transformer_min, transformer_max = expand_box(
            minimal_min,
            minimal_max,
            transformer_expansion,
        )
        encoder_min, encoder_max = expand_box(
            minimal_min,
            minimal_max,
            encoder_expansion,
        )
        encoder_min, encoder_max = ensure_min_extent(
            encoder_min, encoder_max, _MIN_ENCODER_BOX_VOXELS
        )

        # Clip both boxes to the scene bounds
        scene_min = point_fine_coords.min(dim=0).values
        scene_max = point_fine_coords.max(dim=0).values
        transformer_min = torch.maximum(transformer_min, scene_min)
        transformer_max = torch.minimum(transformer_max, scene_max)
        encoder_min = torch.maximum(encoder_min, scene_min)
        encoder_max = torch.minimum(encoder_max, scene_max)

    return (transformer_min, transformer_max), (encoder_min, encoder_max)


def encode_fine_cache(
    fine_model,
    batch,
    point_fine_coords,
    box_min,
    box_max,
    fine_voxel_size,
    max_scene_size,
):
    # Voxelize only the points inside the encoder box
    point_mask = is_inside_box(point_fine_coords, box_min, box_max)
    point_ids = torch.nonzero(point_mask, as_tuple=False).flatten()

    global_coords, point_voxel_rows = torch.unique(
        point_fine_coords[point_ids].to(torch.int32),
        dim=0,
        return_inverse=True,
    )
    global_coords = global_coords.float()
    representative_point_ids = get_representative_point_ids(
        point_ids,
        point_voxel_rows,
        len(global_coords),
    )

    # Build the fine U-Net input features
    voxel_features = torch.cat(
        [
            global_coords / (max_scene_size / fine_voxel_size),
            batch["point_colors"][representative_point_ids] * 2 - 1,
        ],
        dim=-1,
    )
    embeddings = fine_model.encode(
        global_coords - box_min,
        voxel_features,
    )
    return FineFeatureCache(
        box_min=box_min,
        box_max=box_max,
        global_coords=global_coords,
        embeddings=embeddings,
        point_ids=point_ids,
        point_voxel_rows=point_voxel_rows,
        representative_point_ids=representative_point_ids,
    )


def decode_fine_voxels(
    fine_model,
    batch,
    cache,
    transformer_box,
    click_coords_m,
    click_labels,
    fine_voxel_size,
):
    # Select the cached voxels inside the Transformer box
    cache_rows = torch.nonzero(
        is_inside_box(
            cache.global_coords,
            transformer_box[0],
            transformer_box[1],
        ),
        as_tuple=False,
    ).flatten()

    # Decode the local fine mask
    local_logits = fine_model.decode_metric(
        cache.embeddings[cache_rows].unsqueeze(0),
        (cache.global_coords[cache_rows] * fine_voxel_size).unsqueeze(0),
        click_coords_m.unsqueeze(0),
        click_labels.unsqueeze(0),
    )[0]

    # Map fine voxel logits back to the original points
    cache_to_local = torch.full(
        [len(cache.global_coords)],
        fill_value=-1,
        device=local_logits.device,
        dtype=torch.long,
    )
    cache_to_local[cache_rows] = torch.arange(
        len(cache_rows),
        device=local_logits.device,
    )
    point_local_rows = cache_to_local[cache.point_voxel_rows]
    selected_cache_points = point_local_rows >= 0
    point_logits = local_logits.new_full(
        [len(batch["point_coords"])],
        fill_value=-100.0,
    )
    point_logits[cache.point_ids[selected_cache_points]] = local_logits[
        point_local_rows[selected_cache_points]
    ]
    representative_point_ids = cache.representative_point_ids[cache_rows]
    return point_logits, local_logits, representative_point_ids
