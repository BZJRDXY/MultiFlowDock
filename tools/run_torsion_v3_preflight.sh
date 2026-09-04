#!/usr/bin/env bash
set -euo pipefail

PROJECT="${PROJECT:-$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)}"
PYTHON="${PYTHON:-python}"
cd "$PROJECT"

echo "[TORSION_V3_PREFLIGHT] project=$PROJECT"
echo "[TORSION_V3_PREFLIGHT] python=$PYTHON"

"$PYTHON" -m compileall -q multiflowdock scripts tools
"$PYTHON" -u tools/check_torsion_stateflow_v3_contract.py
"$PYTHON" -u tools/check_torsion_v3_optimizer_contract.py
"$PYTHON" -u tools/check_torsion_v3_loss_contract.py
"$PYTHON" -u tools/check_auto_resume_optimizer_contract.py
"$PYTHON" - <<'PY'
from pathlib import Path
import yaml
p = Path("configs/train_coflowdock_torsion_stateflow_v3.yaml")
cfg = yaml.safe_load(p.read_text(encoding="utf-8"))
required = {
    "enable_torsion_stateflow_v3": 1,
    "torsion_v3_strict_inputs": 1,
    "torsion_v3_old_prior_mix": 0.0,
    "torsion_target_guard": "strict",
    "rdkit_torsion_allow_synthetic_fallback": 0,
    "resume_load_optimizer": 0,
    "save_optimizer_in_step_ckpt": 1,
}
for key, expected in required.items():
    actual = cfg.get(key)
    if actual != expected:
        raise AssertionError(f"{key}: expected={expected!r} got={actual!r}")
print("[TORSION_V3_CONFIG_CONTRACT_OK]", " ".join(f"{k}={v}" for k, v in required.items()))
PY
"$PYTHON" scripts/train_se3torsion_fm.py --help >/dev/null

echo "[TORSION_V3_PREFLIGHT_OK]"

