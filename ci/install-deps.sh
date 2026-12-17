#!/bin/sh
# Installs the build and test dependencies and clang-format for the format check on Ubuntu 26.04.
# Used by the GitHub Actions workflow and by ci/Dockerfile, so CI and local
# container runs use the same package set.
#
# OpenCL is provided by PoCL, a CPU implementation, so the kernels can be
# built and tested on machines without a GPU.
set -eu

SUDO=""
if [ "$(id -u)" -ne 0 ]; then
    SUDO="sudo"
fi

export DEBIAN_FRONTEND=noninteractive
$SUDO apt-get update
$SUDO apt-get install -y --no-install-recommends \
    build-essential \
    clang \
    clang-format \
    cmake \
    ninja-build \
    pkg-config \
    python3 \
    libboost-program-options-dev \
    libeigen3-dev \
    libopencv-dev \
    libgtest-dev \
    ocl-icd-opencl-dev \
    opencl-headers \
    opencl-clhpp-headers \
    pocl-opencl-icd \
    clinfo
