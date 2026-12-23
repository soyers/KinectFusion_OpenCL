#!/bin/sh
# Configures, builds and runs the test suite with a preset from CMakePresets.json.
# Used by CI and for local container runs.
#   ci/build-and-test.sh [PRESET]   preset name (default: release)
#   JOBS                            parallel build jobs (default: 2)
#   TEST_JOBS                       tests that run at the same time (default: 1, because the OpenCL
#                                   tests use every CPU that PoCL finds)
set -eu

PRESET="${1:-release}"
JOBS="${JOBS:-2}"
TEST_JOBS="${TEST_JOBS:-1}"

cmake --preset "$PRESET"
cmake --build --preset "$PRESET" --parallel "$JOBS"
ctest --preset "$PRESET" --parallel "$TEST_JOBS"
