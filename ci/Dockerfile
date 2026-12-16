# Reproduces the CI environment locally (Ubuntu 24.04 + PoCL CPU OpenCL).
#
#   docker build -t kinfu-ci -f ci/Dockerfile ci
#   docker run --rm --cpus=2 -v "$PWD":/src -w /src kinfu-ci ci/build-and-test.sh
FROM ubuntu:24.04

COPY install-deps.sh /tmp/install-deps.sh
RUN sh /tmp/install-deps.sh && rm -rf /var/lib/apt/lists/* /tmp/install-deps.sh
