# Copyright (c) 2026 HDBox3D Authors.
#
# This source code is licensed under the license found in the
# LICENSE file in the root directory of this source tree.

import torch
import torch.nn as nn
from methods.common.model.decoder import TwoWayTransformer
from methods.hdbox3d.model.encoder import VoxelEncoder
from methods.fastbox3d.utils import HarmonicEncoding, dice_loss, get_interaction_clicks, get_iou
from methods.hdbox3d.utils import (
    build_fine_boxes,
    cache_contains,
    decode_fine_voxels,
    encode_fine_cache,
    get_point_interactions,
)
from torch.nn.functional import binary_cross_entropy_with_logits as bce_loss


# One HDBox3D branch, instantiated for both the coarse and fine stages
class HDBox3DBranch(nn.Module):
    def __init__(
        self,
        embedding_dim,
        mlp_dim,
        voxel_size,
        max_scene_size,
        encoder=None,
    ):
        super().__init__()
        self.encoder = VoxelEncoder() if encoder is None else encoder
        self.F = embedding_dim  # number of decoder features
        self.encoder_projection = nn.Linear(self.encoder.output_channels, self.F)  # F_enc -> F_dec
        self.decoder = TwoWayTransformer(embedding_dim=self.F, mlp_dim=mlp_dim)
        self.voxel_size = voxel_size
        self.max_scene_size = max_scene_size
        self.pe = HarmonicEncoding(0, 12)  # 12 * XYZ * sin/cos = 12 * 3 * 2 = 72
        self.position_proj = nn.Linear(72, self.F)  # 72 -> F
        self.output_mask_tokens = nn.Embedding(num_embeddings=2, embedding_dim=self.F)  # +/-
        self.interaction_embeddings = nn.Embedding(num_embeddings=3, embedding_dim=self.F)  # +/-/invalid

    def encode(self, voxel_coords, voxel_features):
        # Encode scene
        voxel_feats = self.encoder(voxel_coords, voxel_features)  # [V, F_enc]
        voxel_embedding = self.encoder_projection(voxel_feats)  # [V, F]
        return voxel_embedding

    def predict_mask(self, query_voxel_embedding, query_voxel_pe, query_click_embedding):
        # Decode
        updated_query_voxel_embedding, updated_query_click_embedding = self.decoder(
            query_voxel_embedding, query_voxel_pe, query_click_embedding
        )

        # Predict output masks (dot product)
        query_pred_voxel_mask = torch.einsum(
            "qcf,qvf->qcv", updated_query_click_embedding[:, :2], updated_query_voxel_embedding
        )  # [Q, 2, V]

        # Get final output mask (positive - negative)
        query_pred_voxel_mask = query_pred_voxel_mask[:, 0] - query_pred_voxel_mask[:, 1]  # [Q, V]
        return query_pred_voxel_mask

    def build_click_embeddings(self, query_click_pe, query_labels):
        # Create all click embeddings on the GPU without Python conditionals on CUDA scalar labels.
        Q = query_labels.size(0)
        query_labels = query_labels.long()
        valid_click_pe = query_click_pe.masked_fill(
            query_labels.eq(2).unsqueeze(-1), 0
        )
        query_click_embedding = query_click_pe.new_zeros(
            [Q, query_labels.size(1), self.F]
        )
        query_click_embedding += valid_click_pe
        query_click_embedding += self.interaction_embeddings.weight[query_labels]

        # Add output tokens to each query
        output_mask_tokens = self.output_mask_tokens.weight.view(1, 2, self.F).repeat(Q, 1, 1)  # [Q, 2, F]
        query_click_embedding = torch.cat([output_mask_tokens, query_click_embedding], dim=1)  # [Q, c+2, F]
        return query_click_embedding

    def decode_metric(
        self,
        query_voxel_embedding,
        query_voxel_coords_m,
        query_click_coords_m,
        query_labels,
    ):

        # Get first click coords
        query_first_click_coords_m = query_click_coords_m[:, 0]

        # Center query coords at first click
        query_voxel_coords_m = query_voxel_coords_m - query_first_click_coords_m.unsqueeze(1)

        # Normalize query voxel coords in [-1, 1]
        query_normalized_voxel_coords = query_voxel_coords_m / self.max_scene_size

        # Harmonic encoding and positional encoding projection
        query_voxel_pe = self.position_proj(self.pe(query_normalized_voxel_coords))  # [Q, V, F]

        # Center and normalize click coords at first click
        query_click_coords_m = query_click_coords_m - query_first_click_coords_m.unsqueeze(1)
        query_normalized_click_coords = query_click_coords_m / self.max_scene_size
        query_click_pe = self.position_proj(self.pe(query_normalized_click_coords))  # [Q, c, F]

        query_click_embedding = self.build_click_embeddings(query_click_pe, query_labels)
        query_pred_voxel_mask = self.predict_mask(
            query_voxel_embedding, query_voxel_pe, query_click_embedding
        )
        return query_pred_voxel_mask


class HDBox3DModel(nn.Module):
    def __init__(
        self,
        embedding_dim,
        mlp_dim,
        coarse_voxel_size,
        fine_voxel_size,
        max_scene_size,
        num_clicks,
        transformer_expansion=1.7,
        encoder_expansion=2.9,
    ):
        super().__init__()
        shared_encoder = VoxelEncoder()
        self.coarse_model = HDBox3DBranch(
            embedding_dim,
            mlp_dim,
            coarse_voxel_size,
            max_scene_size,
            encoder=shared_encoder,
        )
        self.fine_model = HDBox3DBranch(
            embedding_dim,
            mlp_dim,
            fine_voxel_size,
            max_scene_size,
            encoder=shared_encoder,
        )
        self.coarse_voxel_size = coarse_voxel_size
        self.fine_voxel_size = fine_voxel_size
        self.max_scene_size = max_scene_size
        self.C = num_clicks
        self.transformer_expansion = transformer_expansion
        self.encoder_expansion = encoder_expansion

    # Strictly initialize both decoder branches and their shared U-Net from one FastBox3D model.
    def load_fastbox3d_checkpoint(self, state_dict):
        self.coarse_model.load_state_dict(state_dict, strict=True)
        self.fine_model.load_state_dict(state_dict, strict=True)

    def _coarse_first_click(self, batch, coarse_voxel_size):
        Q, V = batch["query_gt_voxel_mask"].shape
        device = batch["voxel_coords"].device

        # Define an all-negative initial prediction to get first click at object center
        query_pred_voxel_mask = batch["voxel_features"].new_full([Q, V], fill_value=-1)

        # Interaction at first click
        interaction_query_voxel_ids, interaction_query_labels = get_interaction_clicks(
            Q,
            V,
            query_pred_voxel_mask,
            batch["query_gt_voxel_mask"],
            batch["voxel_valid"],
            batch["voxel_coords"],
            device,
        )

        # Get click coords in meters
        query_click_coords_m = (
            batch["voxel_coords"][interaction_query_voxel_ids[:, 0]] * coarse_voxel_size
        ).unsqueeze(1)
        return query_click_coords_m, interaction_query_labels.long()

    def forward(
        self,
        batch,
        compute_loss=True,
    ):
        Q, V = batch["query_gt_voxel_mask"].shape
        voxel_scale = batch.get("voxel_scale", 1.0)
        coarse_voxel_size = self.coarse_voxel_size * voxel_scale
        fine_voxel_size = self.fine_voxel_size * voxel_scale

        # === Coarse stage ===
        # Get the first interaction from the coarse voxels
        query_click_coords_m, query_labels = self._coarse_first_click(
            batch,
            coarse_voxel_size,
        )

        # Encode scene
        voxel_embedding = self.coarse_model.encode(batch["voxel_coords"], batch["voxel_features"])
        query_voxel_embedding = voxel_embedding.view(1, V, self.coarse_model.F).repeat(Q, 1, 1)  # [Q, V, F]

        # Init query voxel coords in meters
        query_voxel_coords_m = (batch["voxel_coords"] * coarse_voxel_size).view(1, V, 3).repeat(Q, 1, 1)

        # Decode the coarse mask
        query_pred_voxel_mask = self.coarse_model.decode_metric(
            query_voxel_embedding,
            query_voxel_coords_m,
            query_click_coords_m,
            query_labels,
        )

        # Map voxel mask to points
        query_pred_point_mask = query_pred_voxel_mask[:, batch["point_voxel_id"]]

        # Compute the coarse loss and statistics
        loss_terms = []
        log_dict = {"num_queries": Q}
        if compute_loss:
            query_gt_voxel_mask_float = batch["query_gt_voxel_mask"].float()
            mask_bce_loss_c = bce_loss(query_pred_voxel_mask, query_gt_voxel_mask_float)
            mask_dice_loss_c = dice_loss(query_pred_voxel_mask, query_gt_voxel_mask_float)
            loss_terms.append(mask_bce_loss_c + mask_dice_loss_c)

            log_dict.update(
                {
                    "coarse_mask_bce_1": mask_bce_loss_c.item(),
                    "coarse_mask_dice_1": mask_dice_loss_c.item(),
                }
            )

        with torch.no_grad():
            log_dict["coarse_point_iou_1"] = get_iou(
                query_pred_point_mask,
                batch["query_gt_point_mask"],
            ).mean().item()
            point_fine_coords = torch.floor(
                batch["point_coords"] / fine_voxel_size
            )

        # === Fine stage ===
        # Init fine mask, interaction and feature cache data
        previous_point_logits = [query_pred_point_mask[q_i] for q_i in range(Q)]
        query_click_coords_m = [query_click_coords_m[q_i].clone() for q_i in range(Q)]
        query_click_labels = [query_labels[q_i].clone() for q_i in range(Q)]
        caches = [None] * Q

        for c in range(1, self.C + 1):

            # Get the next interaction from the original points
            if c > 1:
                with torch.no_grad():
                    get_point_interactions(
                        Q,
                        previous_point_logits,
                        query_click_coords_m,
                        query_click_labels,
                        batch["query_gt_point_mask"],
                        batch["point_valid"],
                        batch["point_coords"],
                    )

            # Init losses for this click
            click_bce = query_pred_voxel_mask.new_zeros([]) if compute_loss else None
            click_dice = query_pred_voxel_mask.new_zeros([]) if compute_loss else None
            fine_point_logits = []

            for q_i in range(Q):

                # Build the local Transformer and U-Net boxes
                transformer_box, encoder_box = build_fine_boxes(
                    point_fine_coords,
                    previous_point_logits[q_i],
                    batch["point_valid"],
                    query_click_coords_m[q_i][-1],
                    query_click_labels[q_i][-1],
                    fine_voxel_size,
                    self.transformer_expansion,
                    self.encoder_expansion,
                )

                # Encode or reuse the fine U-Net feature cache
                cache = caches[q_i]
                if cache is None or not cache_contains(
                    cache,
                    transformer_box[0],
                    transformer_box[1],
                ):
                    cache = encode_fine_cache(
                        self.fine_model,
                        batch,
                        point_fine_coords,
                        encoder_box[0],
                        encoder_box[1],
                        fine_voxel_size,
                        self.max_scene_size,
                    )
                    caches[q_i] = cache

                # Decode the fine mask inside the Transformer box
                (
                    point_logits,
                    local_logits,
                    representative_point_ids,
                ) = decode_fine_voxels(
                    self.fine_model,
                    batch,
                    cache,
                    transformer_box,
                    query_click_coords_m[q_i],
                    query_click_labels[q_i],
                    fine_voxel_size,
                )

                # Compute the local fine loss
                if compute_loss:
                    local_gt = batch["query_gt_point_mask"][
                        q_i, representative_point_ids
                    ].float()
                    click_bce = click_bce + bce_loss(local_logits, local_gt)
                    click_dice = click_dice + dice_loss(
                        local_logits.view(1, -1),
                        local_gt.view(1, -1),
                    )
                # Store point predictions for the next click
                fine_point_logits.append(point_logits)

            stacked_point_logits = torch.stack(fine_point_logits)
            previous_point_logits = fine_point_logits

            # Average the fine loss over queries
            if compute_loss:
                click_bce = click_bce / Q
                click_dice = click_dice / Q
                loss_terms.append(click_bce + click_dice)
                log_dict.update(
                    {
                        f"mask_bce_{c}": click_bce.item(),
                        f"mask_dice_{c}": click_dice.item(),
                    }
                )

            # Compute point IoU for statistics
            with torch.no_grad():
                point_iou = get_iou(
                    stacked_point_logits,
                    batch["query_gt_point_mask"],
                ).mean()
            log_dict.update(
                {
                    f"avg_point_iou_{c}": point_iou.item(),
                }
            )

        total_loss = torch.stack(loss_terms).mean() if compute_loss else None
        return total_loss, log_dict
