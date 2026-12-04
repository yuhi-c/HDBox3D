<h1 align="center">HDBox3D: Box-Guided High-Resolution Processing for Efficient Interactive 3D Segmentation</h1>

<h3 align="center">
  <a href="https://yuhichiba.vercel.app/">Yuhi Chiba</a>,
  <a href="https://hfs.w.waseda.jp/indexE.html">Hiroshi Ishikawa</a>
</h3>

<p align="center">
  <a href="https://arxiv.org/abs/2611.35925"><img src="https://img.shields.io/badge/arXiv-2026-b31b1b.svg" alt="arXiv"></a>
  <a href="https://yuhi-c.github.io/HDBox3D"><img src="https://img.shields.io/badge/Project-Page-007ec6.svg" alt="Project Page"></a>
  <a href="https://huggingface.co/yuhi-c/HDBox3D"><img src="https://img.shields.io/badge/Hugging%20Face-Model-ffd21e.svg" alt="Hugging Face"></a>
</p>

## Overview

<p align="center">
  <img src="assets/hdbox3d.png" alt="HDBox3D architecture" width="100%">
</p>

- **FastBox3D** reduces computational cost by restricting decoding to a dynamically constructed local region based on the previous mask and the latest click.
- **HDBox3D** reinvests the computational savings into high-resolution feature extraction within the localized region and caches these features for subsequent interactions, improving segmentation accuracy while maintaining computational efficiency.
- **Voxel Size Alignment (VSA)** adapts the voxel size at inference time according to the relative point spacing between the training and target data to improve cross-domain robustness.

## Installation

### Prerequisites

- Linux
- NVIDIA GPU supporting CUDA 12.4
- Conda

### Setup

```bash
# Clone the repository
git clone https://github.com/yuhi-c/HDBox3D
cd HDBox3D

# Run the installation script
./install.sh

# Activate the conda environment
conda activate hdbox3d
```

**Note:** If you encounter errors during installation, modify [`install.sh`](install.sh) accordingly.

## Data

### Dataset

Download the preprocessed ScanNet, S3DIS, and KITTI-360 data from the
[AGILE3D release](https://drive.google.com/file/d/1cqWgVlwYHRPeWJB-YJdz-mS5njbH4SnG/view),
or prepare the data using the original AGILE3D pipeline. Set `data_root` in the
[FastBox3D](configs/default_fastbox3d.yaml) or [HDBox3D](configs/default_hdbox3d.yaml)
configuration, or pass `DATA_ROOT` to an [evaluation script](scripts/eval).

### Pretrained Weights

Download command:

```bash
mkdir -p checkpoints

# FastBox3D
wget -P checkpoints https://huggingface.co/yuhi-c/HDBox3D/resolve/main/fastbox3d_pretrained.pth

# HDBox3D
wget -P checkpoints https://huggingface.co/yuhi-c/HDBox3D/resolve/main/hdbox3d_pretrained.pth
```

## Training and Evaluation

All models were trained on four NVIDIA A100 GPUs.

### FastBox3D

Training script:

```bash
NUM_GPUS=4 \
EXPERIMENT_DIR=checkpoints/fastbox3d \
bash scripts/train/train_fastbox3d.sh
```

Evaluation script:

```bash
DATA_ROOT=/path/to/ScanNet \
CHECKPOINT=checkpoints/fastbox3d_pretrained.pth \
bash scripts/eval/eval_fastbox3d.sh
```

**Note:** To evaluate on S3DIS or KITTI-360,
set `DATA_MODE=crop` and change `DATA_ROOT`.

### HDBox3D

HDBox3D is initialized from a trained FastBox3D checkpoint, so train FastBox3D first
or use the [pretrained weights](#pretrained-weights)
(set `pretrained_model: checkpoints/fastbox3d_pretrained.pth` in [`configs/default_hdbox3d.yaml`](configs/default_hdbox3d.yaml)).

Training script:

```bash
NUM_GPUS=4 \
EXPERIMENT_DIR=checkpoints/hdbox3d \
bash scripts/train/train_hdbox3d.sh
```

Evaluation script:

```bash
DATA_ROOT=/path/to/ScanNet \
CHECKPOINT=checkpoints/hdbox3d_pretrained.pth \
bash scripts/eval/eval_hdbox3d.sh
```

**Note:** To evaluate on S3DIS or KITTI-360,
set `DATA_MODE=crop` and change `DATA_ROOT`.

### Voxel Size Alignment (VSA)

Voxel Size Alignment (VSA) is enabled by appending `--vsa` to an
evaluation script:

```bash
DATA_ROOT=/path/to/KITTI-360 \
DATA_MODE=crop \
CHECKPOINT=checkpoints/hdbox3d_pretrained.pth \
bash scripts/eval/eval_hdbox3d.sh --vsa
```

## Acknowledgments

This repository is built upon [Easy3D](https://github.com/facebookresearch/easy3d) (ICCV 2025).
We greatly appreciate the authors' excellent contributions and their efforts in making their code publicly available.
If you use this repository, please also cite:

```bibtex
@article{simonelli2025easy3d,
  author  = {Simonelli, Andrea and M{\"u}ller, Norman and Kontschieder, Peter},
  title   = {Easy3D: A Simple Yet Effective Method for 3D Interactive Segmentation},
  journal = {ICCV},
  year    = {2025},
}
```

## Citation

If you find this work useful, please cite:

```bibtex
@inproceedings{chiba2027hdbox3d,
  author    = {Chiba, Yuhi and Ishikawa, Hiroshi},
  title     = {HDBox3D: Box-Guided High-Resolution Processing for Efficient Interactive 3D Segmentation},
  booktitle = {International Conference on 3D Vision},
  year      = {2027},
}
```
