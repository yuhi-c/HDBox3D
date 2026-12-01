# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the license found in the
# LICENSE file in the root directory of this source tree.
#
# Modified from Easy3D for HDBox3D.

import torch
import torch.nn as nn
from methods.common.model.decoder import TwoWayTransformer
from methods.common.model.space_limitation import build_spatial_region
from methods.fastbox3d.model.encoder import VoxelEncoder
from methods.fastbox3d.utils import HarmonicEncoding, dice_loss, get_interaction_clicks, get_iou
from torch.nn.functional import binary_cross_entropy_with_logits as bce_loss


class FastBox3DModel(nn.Module):
    def __init__(
        self,
        embedding_dim,
        mlp_dim,
        voxel_size,
        max_scene_size,
        num_clicks,
        expansion_ratio=1.7,
    ):
        super().__init__()
        self.encoder = VoxelEncoder()
        self.F = embedding_dim  # number of decoder features
        self.C = num_clicks
        self.encoder_projection = nn.Linear(self.encoder.output_channels, self.F)  # F_enc -> F_dec
        self.decoder = TwoWayTransformer(embedding_dim=self.F, mlp_dim=mlp_dim)
        self.voxel_size = voxel_size
        self.max_scene_size = max_scene_size
        self.pe = HarmonicEncoding(0, 12)  # 12 * XYZ * sin/cos = 12 * 3 * 2 = 72
        self.position_proj = nn.Linear(72, self.F)  # 72 -> F
        self.output_mask_tokens = nn.Embedding(num_embeddings=2, embedding_dim=self.F)  # +/-
        self.interaction_embeddings = nn.Embedding(num_embeddings=3, embedding_dim=self.F)  # +/-/invalid
        self.expansion_ratio = expansion_ratio

    def forward(
        self,
        batch,
        compute_loss=True,
    ):

        self.Q, self.V = batch["query_gt_voxel_mask"].shape
        self.P = batch["query_gt_point_mask"].size(1)
        self.device = batch["query_gt_voxel_mask"].device

        # Encode scene
        voxel_feats = self.encoder(batch["voxel_coords"], batch["voxel_features"])  # [V, F_enc]
        voxel_embedding = self.encoder_projection(voxel_feats)  # [V, F]

        # Init query voxel embedding = copy of scene voxel embedding (as done in SAM)
        query_voxel_embedding = voxel_embedding.view(1, self.V, self.F).repeat(self.Q, 1, 1)  # [Q, V, F]

        # Define an all-negative initial prediction to get first click at object center
        query_pred_voxel_mask = voxel_feats.new_full([self.Q, self.V], fill_value=-1)

        log_dict = {"num_queries": self.Q}
        total_loss = 0 if compute_loss else None
        accumulated_click_embedding = None
        output_mask_tokens = self.output_mask_tokens.weight.view(
            1, 2, self.F
        ).repeat(self.Q, 1, 1)

        for c in range(1, self.C + 1):  # c = click id

            # Interaction (also at first click)
            with torch.no_grad():
                interaction_query_voxel_ids, interaction_query_labels = get_interaction_clicks(
                    self.Q,
                    self.V,
                    query_pred_voxel_mask,
                    batch["query_gt_voxel_mask"],
                    batch["voxel_valid"],
                    batch["voxel_coords"],
                    self.device,
                )

            # Init or update queries
            if c == 1:
                # First click: init queries with first interaction
                with torch.no_grad():
                    # Init query voxel coords = scene voxel coords
                    query_voxel_coords = batch["voxel_coords"].view(1, self.V, 3).repeat(self.Q, 1, 1)  # [Q, V, 3]

                    # Get click coords
                    query_click_coords = batch["voxel_coords"][interaction_query_voxel_ids.view(self.Q)]  # [Q, 3]

                    # Center query coords at first click
                    query_voxel_coords = query_voxel_coords - query_click_coords.unsqueeze(1)  # [Q, V, 3]

                    # Normalize query voxel coords in [-1, 1]
                    voxel_size = batch.get("voxel_size", self.voxel_size)
                    max_voxel_coord = self.max_scene_size / voxel_size
                    query_normalized_voxel_coords = query_voxel_coords / max_voxel_coord

                    # Harmonic encoding
                    query_voxel_pe = self.pe(query_normalized_voxel_coords)  # [Q, V, 72]

                # Positional encoding projection
                query_voxel_pe = self.position_proj(query_voxel_pe)  # [Q, V, F]

            # Build only the new click embedding.
            new_click_ids = interaction_query_voxel_ids.long()
            new_click_labels = interaction_query_labels.long()
            gather_ids = new_click_ids.unsqueeze(-1).expand(-1, -1, self.F)
            new_click_pe = torch.gather(query_voxel_pe, dim=1, index=gather_ids)
            new_click_pe = new_click_pe.masked_fill(
                new_click_labels.eq(2).unsqueeze(-1), 0
            )

            new_click_embedding = query_voxel_pe.new_zeros(
                [self.Q, 1, self.F]
            )
            new_click_embedding += new_click_pe
            new_click_embedding += self.interaction_embeddings.weight[
                new_click_labels
            ]
            if accumulated_click_embedding is None:
                accumulated_click_embedding = new_click_embedding
            else:
                accumulated_click_embedding = torch.cat(
                    [accumulated_click_embedding, new_click_embedding], dim=1
                )

            # Add output tokens to each query.
            query_click_embedding = torch.cat(
                [output_mask_tokens, accumulated_click_embedding], dim=1
            )  # [Q, c+2, F]

            # Decode
            # For the first click
            if c == 1:
                updated_query_voxel_embedding, updated_query_click_embedding = self.decoder(
                    query_voxel_embedding, query_voxel_pe, query_click_embedding
                )

                # Predict output masks (dot product)
                query_pred_voxel_mask = torch.einsum(
                    "qcf,qvf->qcv", updated_query_click_embedding[:, :2], updated_query_voxel_embedding
                )  # [Q, 2, V]

                # Get final output mask (positive - negative)
                query_pred_voxel_mask = query_pred_voxel_mask[:, 0] - query_pred_voxel_mask[:, 1]  # [Q, V]

                # Skip loss computation during test-time inference.
                if compute_loss:
                    query_gt_voxel_mask_float = batch["query_gt_voxel_mask"].float()
                    mask_bce_loss_c = bce_loss(query_pred_voxel_mask, query_gt_voxel_mask_float)
                    mask_dice_loss_c = dice_loss(query_pred_voxel_mask, query_gt_voxel_mask_float)

            # For the second or more clicks
            else:
                next_query_pred_voxel_mask = query_pred_voxel_mask.new_full(
                    [self.Q, self.V],
                    fill_value=-100.0,
                )

                if compute_loss:
                    mask_bce_loss_c = query_pred_voxel_mask.new_tensor(0.0)
                    mask_dice_loss_c = query_pred_voxel_mask.new_tensor(0.0)

                for q_i in range(self.Q):
                    previous_mask = query_pred_voxel_mask[q_i].sigmoid() > 0.5

                    region = build_spatial_region(
                        batch["voxel_coords"],
                        previous_mask,
                        interaction_query_voxel_ids[q_i, 0].long(),
                        interaction_query_labels[q_i, 0].long(),
                        self.expansion_ratio,
                    )

                    voxel_indices = region.voxel_indices

                    local_voxel_embedding = query_voxel_embedding[q_i : q_i + 1, voxel_indices]
                    local_voxel_pe = query_voxel_pe[q_i : q_i + 1, voxel_indices]
                    local_click_embedding = query_click_embedding[q_i : q_i + 1]

                    updated_local_voxel_embedding, updated_local_click_embedding = self.decoder(
                        local_voxel_embedding, local_voxel_pe, local_click_embedding,
                    )

                    # Predict output masks (dot product)
                    local_pred = torch.einsum(
                        "qcf,qvf->qcv", updated_local_click_embedding[:, :2], updated_local_voxel_embedding,
                    )

                    # Get final output mask in the local region (positive - negative)
                    local_pred = local_pred[:, 0] - local_pred[:, 1]

                    next_query_pred_voxel_mask[q_i, voxel_indices] = local_pred[0]

                    if compute_loss:
                        local_gt = batch["query_gt_voxel_mask"][q_i : q_i + 1, voxel_indices].float()
                        mask_bce_loss_c += bce_loss(local_pred, local_gt)
                        mask_dice_loss_c += dice_loss(local_pred, local_gt)

                if compute_loss:
                    mask_bce_loss_c = mask_bce_loss_c / self.Q
                    mask_dice_loss_c = mask_dice_loss_c / self.Q
                query_pred_voxel_mask = next_query_pred_voxel_mask


            if compute_loss:
                total_loss_c = mask_bce_loss_c + mask_dice_loss_c
                total_loss += total_loss_c / self.C  # average wrt clicks

            # Compute iou for stats
            with torch.no_grad():

                # Compute voxel iou
                ious_voxel_c = get_iou(query_pred_voxel_mask, batch["query_gt_voxel_mask"])

                # Map voxel mask to points
                query_pred_point_mask = query_pred_voxel_mask.new_zeros([self.Q, self.P])
                for q_i in range(self.Q):
                    query_pred_point_mask[q_i] = query_pred_voxel_mask[q_i][batch["point_voxel_id"]]

                # Compute point iou
                ious_point_c = get_iou(query_pred_point_mask, batch["query_gt_point_mask"])

            log_dict.update(
                {
                    f"avg_voxel_iou_{c}": ious_voxel_c.mean().item(),
                    f"avg_point_iou_{c}": ious_point_c.mean().item(),
                }
            )
            if compute_loss:
                log_dict.update(
                    {
                        f"mask_bce_{c}": mask_bce_loss_c.item(),
                        f"mask_dice_{c}": mask_dice_loss_c.item(),
                    }
                )

        return total_loss, log_dict
