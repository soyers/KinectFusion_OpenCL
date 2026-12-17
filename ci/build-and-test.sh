#!/bin/sh
# Configures, builds and runs the test suite with a preset from CMakePresets.json.
# Used by CI and for local container runs.
#   ci/build-and-test.sh [PRESET]   preset name (default: release)
#   JOBS                            parallel build jobs (default: 2)
set -eu

PRESET="${1:-release}"
JOBS="${JOBS:-2}"

cmake --preset "$PRESET"
cmake --build --preset "$PRESET" --parallel "$JOBS"
ctest --preset "$PRESET" --parallel 1
