#!/bin/sh
# Configures, builds and runs the test suite. Used by CI and for local container runs.
#   BUILD_DIR  build directory (default: build)
#   JOBS       parallel build jobs (default: 2)
set -eu

BUILD_DIR="${BUILD_DIR:-build}"
JOBS="${JOBS:-2}"

cmake -S . -B "$BUILD_DIR" -G Ninja -DCMAKE_BUILD_TYPE=Release -DKINFU_BUILD_TESTS=ON
cmake --build "$BUILD_DIR" --parallel "$JOBS"
ctest --test-dir "$BUILD_DIR" --output-on-failure --parallel 1
