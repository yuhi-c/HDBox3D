#!/usr/bin/env bash
# Copyright (c) 2026 HDBox3D Authors.
#
# This source code is licensed under the license found in the
# LICENSE file in the root directory of this source tree.
#
# Create the conda environment and install HDBox3D with its dependencies.

set -eo pipefail

ENV_NAME="${ENV_NAME:-hdbox3d}"
REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"

if ! command -v conda >/dev/null 2>&1; then
    echo "Error: conda was not found. Install Miniconda or Anaconda first." >&2
    exit 1
fi
eval "$(conda shell.bash hook)"

# Create the environment (reuse it if it already exists)
if conda env list | awk '{print $1}' | grep -qx "${ENV_NAME}"; then
    echo "Using the existing conda environment: ${ENV_NAME}"
else
    conda create --yes --name "${ENV_NAME}" python=3.11
fi
conda activate "${ENV_NAME}"

# PyTorch (CUDA 12.4 build)
pip install torch==2.5.1 torchvision==0.20.1 --index-url https://download.pytorch.org/whl/cu124

# Other dependencies
pip install spconv-cu121 pyyaml tensorboard plyfile scipy

# HDBox3D
pip install -e "${REPO_ROOT}"

# Check the installation
python -c "import torch, spconv.pytorch, methods; print(f'torch {torch.__version__}, CUDA available: {torch.cuda.is_available()}')"

echo
echo "Installation finished. Activate the environment with:"
echo "    conda activate ${ENV_NAME}"
