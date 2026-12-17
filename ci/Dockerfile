# Reproduces the CI environment locally (Ubuntu 26.04 + PoCL CPU OpenCL).
#
#   docker build -t kinfu-ci:26.04 --target base -f ci/Dockerfile ci
#   docker run --rm --cpus=2 -v "$PWD":/src -w /src kinfu-ci:26.04 ci/build-and-test.sh release
#
# The gpu target adds the Mesa OpenCL driver (rusticl) for runs on a local GPU. rusticl only
# exposes the drivers listed in RUSTICL_ENABLE, e.g. radeonsi for AMD GPUs:
#
#   docker build -t kinfu-ci:26.04-gpu --target gpu -f ci/Dockerfile ci
#   docker run --rm --cpus=2 --device /dev/dri/renderD128 -e RUSTICL_ENABLE=radeonsi \
#       -v "$PWD":/src -w /src kinfu-ci:26.04-gpu clinfo -l
FROM ubuntu:26.04 AS base

COPY install-deps.sh /tmp/install-deps.sh
RUN sh /tmp/install-deps.sh && rm -rf /var/lib/apt/lists/* /tmp/install-deps.sh

FROM base AS gpu

RUN apt-get update \
    && DEBIAN_FRONTEND=noninteractive apt-get install -y --no-install-recommends mesa-opencl-icd \
    && rm -rf /var/lib/apt/lists/*
