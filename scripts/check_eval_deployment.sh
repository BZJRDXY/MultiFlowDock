#!/usr/bin/env bash
set -euo pipefail
BASE=${BASE:-/home/dataset-local/data_local/wuzheyu}
cd "$BASE/projects/MultiFlowDock"
export PYTHONPATH="$PWD${PYTHONPATH:+:$PYTHONPATH}"
export LD_LIBRARY_PATH="$BASE/envs/docking/lib${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
"$BASE/envs/docking/bin/python" -c 'import torch; import scripts.evaluate_static_trunk_dynamic_init; assert torch.cuda.device_count() >= 4; print("[IMPORT_AND_GPU_PASS]", torch.cuda.device_count())'
