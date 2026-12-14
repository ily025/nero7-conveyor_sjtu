#!/usr/bin/env bash
# Tests that use neither an installed ROS workspace nor the recognition bundle.
set -euo pipefail
cd "$(dirname -- "${BASH_SOURCE[0]}")/.."
export PYTHONPATH="$PWD/src/yidong_grasping${PYTHONPATH:+:$PYTHONPATH}"
export OPENBLAS_NUM_THREADS=1
exec "${PYTHON:-python3}" -m pytest -q \
    tests/test_obb_grasp_center.py \
    tests/test_wrist_data.py \
    tests/test_intercept.py \
    tests/test_continuous.py \
    tests/test_recognition_route.py \
    tests/test_sim_evaluation.py "$@"
