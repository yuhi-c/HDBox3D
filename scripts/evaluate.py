# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the license found in the
# LICENSE file in the root directory of this source tree.
#
# Modified from Easy3D for HDBox3D.

"""Evaluate FastBox3D or HDBox3D accuracy."""

import argparse
import os
import random
import sys
import time

# Prefer the current checkout over an older installed package.
REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if REPO_ROOT not in sys.path:
    sys.path.insert(0, REPO_ROOT)

import torch
from methods.fastbox3d.model.model import FastBox3DModel
from methods.fastbox3d.utils import AverageMeter, get_root_logger, set_deterministic, to_gpu
from methods.common.dataset.voxel_dataset_evaluator import (
    VoxelDataset as FullSceneVoxelDataset,
)
from methods.common.dataset.voxel_dataset_evaluator_crop import (
    VoxelDataset as CropVoxelDataset,
)

EVAL_SPLIT = "val"
EMBEDDING_DIM = 256
MLP_DIM = 1024
LOG_INTERVAL = 10
CUDA_DEVICE = 0


def get_args():
    parser = argparse.ArgumentParser()
    parser.add_argument("--method", choices=("fastbox3d", "hdbox3d"), required=True)
    parser.add_argument("--data_root", type=str, required=True)
    parser.add_argument("--data_mode", choices=("full_scene", "crop"), required=True)
    parser.add_argument("--checkpoint", type=str, required=True)
    parser.add_argument("--output_dir", type=str, required=True)

    parser.add_argument("--voxel_size", type=float, default=0.05)
    parser.add_argument("--max_scene_size", type=float, default=40)

    parser.add_argument("--num_clicks", type=int, default=10)
    parser.add_argument("--expansion_ratio", type=float, required=True)
    parser.add_argument("--fine_voxel_size", type=float, default=0.025)
    parser.add_argument("--encoder_expansion", type=float, default=2.9)

    parser.add_argument("--fp16", action="store_true")
    parser.add_argument("--num_workers", type=int, default=4)
    parser.add_argument("--max_samples", type=int)
    parser.add_argument("--sample_seed", type=int, default=42)
    parser.add_argument("--initialize_from_fastbox3d", action="store_true")
    parser.add_argument("--vsa", action="store_true")
    args = parser.parse_args()
    if args.initialize_from_fastbox3d and args.method != "hdbox3d":
        parser.error("--initialize_from_fastbox3d requires --method hdbox3d")
    return args


@torch.no_grad()
def evaluate(
    args,
    model,
    dataloader,
    logger,
):
    # Model to eval mode
    model.eval()

    logger.info("Evaluating")

    meter_dict = {}

    for i, batch in enumerate(dataloader):
        # Move data to GPU
        batch = to_gpu(batch, CUDA_DEVICE)

        # Predict
        with torch.autocast(
            device_type="cuda", dtype=torch.bfloat16, enabled=args.fp16
        ):
            # Evaluation only needs predictions and metrics, not training losses.
            _, loss_dict = model(batch, compute_loss=False)

        if args.vsa:
            loss_dict["vsa_point_spacing_m"] = batch["point_spacing"]
            loss_dict["vsa_voxel_scale"] = batch["voxel_scale"]
            loss_dict["vsa_coarse_voxel_size_m"] = batch["voxel_size"]
            if args.method == "hdbox3d":
                loss_dict["vsa_fine_voxel_size_m"] = (
                    args.fine_voxel_size * batch["voxel_scale"]
                )
        # Update metrics
        for k, v in loss_dict.items():
            if k not in meter_dict.keys():
                meter_dict[k] = AverageMeter()
            meter_dict[k].update(v, n=1)

        # Log
        if i % LOG_INTERVAL == 0:
            log_str = (
                f"[{i}/{len(dataloader)}] "
            )
            for k, v in meter_dict.items():
                log_str += f", {k}: {v.val:.4f}"
            logger.info(log_str)

    # This final log line is the canonical evaluation result.
    log_str = f"Averaged metrics, num_samples: {len(dataloader)}"
    for key, meter in meter_dict.items():
        log_str += f", {key}: {meter.avg:.3f}"
    logger.info(log_str)


def main(args):
    set_deterministic(args.sample_seed)
    torch.cuda.set_device(CUDA_DEVICE)
    torch.cuda.empty_cache()

    os.makedirs(os.path.abspath(args.output_dir), exist_ok=True)
    timestamp = time.strftime("%Y%m%d_%H%M%S", time.localtime())
    log_file = os.path.join(args.output_dir, f"{timestamp}.log")
    logger = get_root_logger(log_file=log_file)
    logger.info("Loading evaluator arguments")
    logger.info(f"method: {args.method}")
    logger.info(f"data_root: {args.data_root}")
    logger.info(f"data_mode: {args.data_mode}")
    logger.info(f"split: {EVAL_SPLIT}")
    logger.info(f"checkpoint: {args.checkpoint}")
    logger.info(
        f"initialize_from_fastbox3d: {args.initialize_from_fastbox3d}"
    )
    logger.info(f"output_dir: {args.output_dir}")
    logger.info(f"voxel_size: {args.voxel_size}")
    logger.info(f"max_scene_size: {args.max_scene_size}")
    logger.info(f"num_clicks: {args.num_clicks}")
    logger.info(f"expansion_ratio: {args.expansion_ratio}")
    if args.method == "hdbox3d":
        logger.info(f"fine_voxel_size: {args.fine_voxel_size}")
        logger.info(f"encoder_expansion: {args.encoder_expansion}")
    logger.info(f"vsa: {args.vsa}")
    logger.info(f"bf16 (--fp16): {args.fp16}")
    logger.info(f"num_workers: {args.num_workers}")
    logger.info(f"max_samples: {args.max_samples}")
    logger.info(f"sample_seed: {args.sample_seed}")
    logger.info(f"torch: {torch.__version__}")
    logger.info(f"CUDA runtime: {torch.version.cuda}")
    logger.info(f"CUDA device: {torch.cuda.get_device_name(CUDA_DEVICE)}")
    # Create model
    if args.method == "fastbox3d":
        model = FastBox3DModel(
            embedding_dim=EMBEDDING_DIM,
            mlp_dim=MLP_DIM,
            num_clicks=args.num_clicks,
            expansion_ratio=args.expansion_ratio,
            voxel_size=args.voxel_size,
            max_scene_size=args.max_scene_size,
        )
    else:
        from methods.hdbox3d.model.model import HDBox3DModel

        model = HDBox3DModel(
            embedding_dim=EMBEDDING_DIM,
            mlp_dim=MLP_DIM,
            coarse_voxel_size=args.voxel_size,
            fine_voxel_size=args.fine_voxel_size,
            max_scene_size=args.max_scene_size,
            num_clicks=args.num_clicks,
            transformer_expansion=args.expansion_ratio,
            encoder_expansion=args.encoder_expansion,
        )

    # Load checkpoint
    logger.info(f"Loading pretrained model from {args.checkpoint}")
    checkpoint = torch.load(args.checkpoint, map_location="cpu", weights_only=True)
    if args.initialize_from_fastbox3d:
        model.load_fastbox3d_checkpoint(checkpoint)
    else:
        model.load_state_dict(checkpoint, strict=True)

    # Move model to GPU
    model.cuda(CUDA_DEVICE)

    # Create validation dataset and dataloader
    dataset_class = (
        FullSceneVoxelDataset
        if args.data_mode == "full_scene"
        else CropVoxelDataset
    )
    val_dataset = dataset_class(
        data_root=args.data_root,
        split=EVAL_SPLIT,
        voxel_size=args.voxel_size,
        max_scene_size=args.max_scene_size,
        return_point_data=args.method == "hdbox3d",
        vsa=args.vsa,
    )

    logger.info(
        f"Loaded voxel dataset from {val_dataset.data_root} on split {val_dataset.split} with {len(val_dataset.objects)} objects"
    )
    collate_fn = val_dataset.collate_fn
    if args.max_samples is not None:
        source_size = len(val_dataset)
        sample_indices = random.Random(args.sample_seed).sample(
            range(source_size), min(args.max_samples, source_size)
        )
        logger.info(
            "Selected %d/%d samples with seed %d: %s",
            len(sample_indices),
            source_size,
            args.sample_seed,
            sample_indices,
        )
        val_dataset = torch.utils.data.Subset(val_dataset, sample_indices)

    val_loader = torch.utils.data.DataLoader(
        val_dataset,
        batch_size=1,
        num_workers=args.num_workers,
        collate_fn=collate_fn,
        shuffle=False,
        drop_last=False,
        pin_memory=True,
    )

    evaluate(
        args,
        model,
        val_loader,
        logger,
    )


if __name__ == "__main__":
    main(get_args())
