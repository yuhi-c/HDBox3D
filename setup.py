# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the license found in the
# LICENSE file in the root directory of this source tree.
#
# Modified from Easy3D for HDBox3D.

from setuptools import setup, find_packages

if __name__ == "__main__":
    setup(
        name="HDBox3D",
        version="0.1.0",
        description="HDBox3D: Box-Guided High-Resolution Processing for Efficient Interactive 3D Segmentation",
        packages=find_packages(),
    )
