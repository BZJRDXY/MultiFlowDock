#!/usr/bin/env python3
from __future__ import annotations

import argparse
import json
from pathlib import Path

from multiflowdock.data_v2_candidate.mini_build import (
    build_fixture_sample,
    verify_input_only_after_target_deletion,
)


def main() -> int:
    p = argparse.ArgumentParser(description="Deterministic Data V2 candidate mini-build")
    p.add_argument("--ligand-sdf", required=True)
    p.add_argument("--output-root", required=True)
    p.add_argument("--delete-target-and-reload", action="store_true")
    args = p.parse_args()
    result = build_fixture_sample(
        raw_ligand_sdf=args.ligand_sdf,
        output_root=args.output_root,
    )
    if args.delete_target_and_reload:
        result["input_only_after_target_delete"] = verify_input_only_after_target_deletion(
            args.output_root
        )
    print(json.dumps(result, indent=2, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

