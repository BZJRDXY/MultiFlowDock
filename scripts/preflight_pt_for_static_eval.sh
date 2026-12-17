#!/usr/bin/env bash
set -euo pipefail
BASE=${BASE:-/home/dataset-local/data_local/wuzheyu}
cd "$BASE/projects/MultiFlowDock"
export PYTHONPATH="$PWD${PYTHONPATH:+:$PYTHONPATH}"
export LD_LIBRARY_PATH="$BASE/envs/docking/lib${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
exec "$BASE/envs/docking/bin/python" tools/publish_successful_pt_subset.py --base "$BASE" \
  --output-root "${SUBSET_ROOT:-$BASE/datasets/cache/static_trunk_eval427_successful_v1}"
