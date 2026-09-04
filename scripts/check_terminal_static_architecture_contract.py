#!/usr/bin/env python3
from __future__ import annotations

from pathlib import Path
import sys
import tempfile

import torch

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from scripts.train_terminal_affinity_scorer import (
    STATIC_V4_ARCHITECTURE_ID,
    STATIC_V5_ARCHITECTURE_ID,
    _static_checkpoint_global_recycle_steps,
    load_static_weights,
)


class _DummyStatic:
    def __init__(self, global_recycle_steps: int):
        self.global_recycle_steps = int(global_recycle_steps)


def main() -> None:
    with tempfile.TemporaryDirectory() as directory:
        root = Path(directory)
        v4 = root / "v4.pt"
        v5_missing = root / "v5_missing.pt"
        unknown = root / "unknown.pt"
        minimal_model = {
            "static_trunk.global_lig_bin_proj.weight": torch.zeros((1, 1)),
            "static_trunk.global_res_bin_proj.weight": torch.zeros((1, 1)),
            "static_trunk.global_distogram_to_pair.1.weight": torch.zeros((1, 1)),
        }
        torch.save({"static_architecture_id": STATIC_V4_ARCHITECTURE_ID, "model": minimal_model}, v4)
        torch.save({"static_architecture_id": STATIC_V5_ARCHITECTURE_ID, "model": minimal_model}, v5_missing)
        torch.save({"static_architecture_id": "", "model": minimal_model}, unknown)

        assert _static_checkpoint_global_recycle_steps(str(v4)) == (STATIC_V4_ARCHITECTURE_ID, 1)
        assert _static_checkpoint_global_recycle_steps(str(v5_missing)) == (STATIC_V5_ARCHITECTURE_ID, 3)

        failed = False
        try:
            _static_checkpoint_global_recycle_steps(str(unknown))
        except RuntimeError:
            failed = True
        assert failed, "unversioned terminal Static checkpoint must fail"

        failed = False
        try:
            load_static_weights(_DummyStatic(3), str(v4))  # type: ignore[arg-type]
        except RuntimeError as exc:
            failed = "architecture mismatch" in str(exc)
        assert failed, "V4 checkpoint must not run through a three-pass V5 Static model"

        failed = False
        try:
            load_static_weights(_DummyStatic(3), str(v5_missing))  # type: ignore[arg-type]
        except RuntimeError as exc:
            failed = "missing required Global Belief Recycle tensors" in str(exc)
        assert failed, "V5 checkpoint with missing feedback tensors must fail"

    print("[PASS] terminal Static V4/V5 architecture selection and missing-V5 fail-fast contract")


if __name__ == "__main__":
    main()
