#!/usr/bin/env bash
set -euo pipefail

# Read-only server admission gate for the V6B-E17 -> V6C Workspace8 migration.
# It does not start training and does not modify the source checkpoint/run.

PROJECT=${PROJECT:-/home/dataset-local/data_local/wuzheyu/projects/MultiFlowDock}
PYTHON=${PYTHON:-/home/dataset-local/data_local/wuzheyu/envs/docking/bin/python}
SOURCE_CHECKPOINT=${SOURCE_CHECKPOINT:-/home/dataset-local/data_local/wuzheyu/outputs/static_trunk_v6b_pfselector_v1_ptv1_E13toE20_2gpu23_accum2_from_interruptS145237_run1/ckpt_interrupt_E17_S192441.pt}
CUDA_VISIBLE_DEVICES=${CUDA_VISIBLE_DEVICES:-0}
STAMP=${STAMP:-$(date +%Y%m%d_%H%M%S)}
RUN_DIR=${RUN_DIR:-/home/dataset-local/data_local/wuzheyu/outputs/static_trunk_v6c_workspace8_server_gate_${STAMP}}

mkdir -p "$RUN_DIR"
exec > >(tee "$RUN_DIR/run.log") 2>&1

export PROJECT PYTHON SOURCE_CHECKPOINT CUDA_VISIBLE_DEVICES RUN_DIR
export PYTHONPATH="$PROJECT:${PYTHONPATH:-}"
export PYTHONUNBUFFERED=1

cd "$PROJECT"

test -x "$PYTHON"
test -f "$SOURCE_CHECKPOINT"
test -f configs/train_coflowdock_static_trunk_v6c_workspace8.yaml
test -f scripts/check_static_v6c_workspace8_contract.py
test -f scripts/check_static_v6c_real_e17_migration.py

echo "========== BASIC =========="
date -Is
echo "[PROJECT] $PROJECT"
echo "[PYTHON] $PYTHON"
echo "[SOURCE_CHECKPOINT] $SOURCE_CHECKPOINT"
echo "[CUDA_VISIBLE_DEVICES] $CUDA_VISIBLE_DEVICES"
echo "[RUN_DIR] $RUN_DIR"

echo "========== SOURCE CHECKPOINT =========="
"$PYTHON" - <<'PY'
import hashlib
import json
import os
from pathlib import Path

import torch

path = Path(os.environ["SOURCE_CHECKPOINT"]).resolve()
ckpt = torch.load(path, map_location="cpu", weights_only=False)
cfg = ckpt.get("cfg") if isinstance(ckpt.get("cfg"), dict) else {}
architecture = str(
    ckpt.get("static_architecture_id", cfg.get("static_architecture_id", ""))
)
expected = (
    "global_distogram_v6_anchorfree_residue_recovery_"
    "pairformer6_endpoint_contract_v6"
)
if architecture != expected:
    raise RuntimeError(
        f"SOURCE_ARCHITECTURE_MISMATCH:expected={expected}:actual={architecture}"
    )
model = ckpt.get("model")
if not isinstance(model, dict):
    raise RuntimeError("SOURCE_CHECKPOINT_HAS_NO_MODEL")
normalized = {
    str(key).removeprefix("module."): value for key, value in model.items()
}
static_keys = [key for key in normalized if key.startswith("static_trunk.")]
workspace_keys = [
    key for key in normalized
    if key.startswith("static_trunk.workspace8_pair_head.")
]
if not static_keys:
    raise RuntimeError("SOURCE_CHECKPOINT_HAS_NO_STATIC_TRUNK")
if workspace_keys:
    raise RuntimeError("SOURCE_ALREADY_CONTAINS_WORKSPACE8_HEAD")
if not isinstance(ckpt.get("opt"), dict):
    raise RuntimeError("SOURCE_CHECKPOINT_HAS_NO_OPTIMIZER_AUDIT_PAYLOAD")

args_path = path.parent / "args.json"
if not args_path.is_file():
    raise RuntimeError(f"SOURCE_ARGS_MISSING:{args_path}")
args = json.loads(args_path.read_text(encoding="utf-8"))
if str(args.get("static_ligand_seed_source", "")) != "rdkit_min_energy_sidecar":
    raise RuntimeError("SOURCE_SEED_CONTRACT_MISMATCH")
if str(args.get("static_ligand_seed_sidecar_name", "")) != "ligand_rdkit_min_energy_sidecar.pt":
    raise RuntimeError("SOURCE_SEED_SIDECAR_MISMATCH")

digest = hashlib.sha256()
with path.open("rb") as handle:
    for block in iter(lambda: handle.read(8 * 1024 * 1024), b""):
        digest.update(block)
report = {
    "status": "SOURCE_CHECKPOINT_PASS",
    "sha256": digest.hexdigest(),
    "architecture": architecture,
    "epoch": ckpt.get("epoch"),
    "global_step": ckpt.get("global_step"),
    "optimizer_step": ckpt.get("optimizer_step"),
    "static_tensor_n": len(static_keys),
    "workspace8_tensor_n": len(workspace_keys),
    "optimizer_present": True,
    "seed_source": args.get("static_ligand_seed_source"),
    "cache_roots": args.get("cache_roots"),
}
print(json.dumps(report, indent=2, ensure_ascii=False))
(Path(os.environ["RUN_DIR"]) / "source_checkpoint_contract.json").write_text(
    json.dumps(report, indent=2, ensure_ascii=False) + "\n",
    encoding="utf-8",
)
PY

echo "========== COMPILE =========="
"$PYTHON" -m compileall -q multiflowdock scripts tools
echo "[COMPILE_PASS]"

echo "========== EXECUTABLE CONTRACTS =========="
"$PYTHON" scripts/check_static_anchorfree_training_contract.py
"$PYTHON" scripts/check_static_pocket_recovery_diagnostics_contract.py
"$PYTHON" scripts/check_static_ddp_contract.py
"$PYTHON" scripts/check_static_only_logging_contract.py
"$PYTHON" scripts/check_static_v6c_workspace8_contract.py

echo "========== CUDA LEGACY STATIC INVARIANTS =========="
"$PYTHON" tools/check_static_trunk_contract.py \
    --device cuda \
    --tolerance 5e-5 \
    --min-params-m 50 \
    --max-params-m 54

echo "========== CUDA V6C A1/A2/PROBATION/B CONTRACT =========="
"$PYTHON" scripts/check_static_v6c_workspace8_contract.py --device cuda

echo "========== REAL E17 TO V6C MIGRATION + CUDA FORWARD =========="
"$PYTHON" scripts/check_static_v6c_real_e17_migration.py \
    --checkpoint "$SOURCE_CHECKPOINT" \
    --device cuda \
    --output "$RUN_DIR/real_e17_to_v6c_migration.json"

echo "========== RESULT =========="
echo "[STATIC_V6C_WORKSPACE8_SERVER_GATE_PASS]"
sha256sum \
    "$RUN_DIR/run.log" \
    "$RUN_DIR/source_checkpoint_contract.json" \
    "$RUN_DIR/real_e17_to_v6c_migration.json" \
    > "$RUN_DIR/evidence.sha256"
echo "[LOG] $RUN_DIR/run.log"
echo "[EVIDENCE] $RUN_DIR/evidence.sha256"
