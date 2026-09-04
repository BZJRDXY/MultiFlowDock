#!/usr/bin/env python3
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from multiflowdock.data_v2.pt_v1_inventory import (  # noqa: E402
    audit_pt_v1_to_v2_field_inventory,
)


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description=(
            "Read-only PT V1 field inventory, Frozen Static Trunk input-contract "
            "extraction, and AIDocking atom-mapping comparison. No PT is built or repaired."
        )
    )
    parser.add_argument("--cache-root", action="append", required=True)
    parser.add_argument("--aidocking-root", action="append", required=True)
    parser.add_argument("--checkpoint", required=True)
    parser.add_argument(
        "--run-args",
        default=None,
        help="Optional authoritative args.json when component checkpoint cfg omits seed provenance.",
    )
    parser.add_argument("--sample-manifest", default=None)
    parser.add_argument(
        "--aidocking-verification-evidence",
        default=None,
        help=(
            "Frozen V7 root_verification.json. When supplied, current root hashes, "
            "root_build_uid and sample-manifest hashes must match it, avoiding a "
            "redundant complete 35k root re-verification."
        ),
    )
    parser.add_argument(
        "--sample-limit",
        type=int,
        default=64,
        help=(
            "When --sample-manifest is omitted, deterministically select this many "
            "samples from each PT-V1-cache/AIDocking-root intersection, balanced "
            "across datasets and spread over graph.pt byte cost."
        ),
    )
    parser.add_argument(
        "--output-dir",
        required=True,
        help="Fresh strict child of /home/dataset-local/data_local/wuzheyu/outputs/.",
    )
    parser.add_argument(
        "--skip-aidocking-root-verification",
        action="store_true",
        help="Diagnostic only. Formal evidence must not use this option.",
    )
    return parser


def main() -> int:
    args = _parser().parse_args()
    result = audit_pt_v1_to_v2_field_inventory(
        cache_roots=args.cache_root,
        aidocking_roots=args.aidocking_root,
        checkpoint=args.checkpoint,
        run_args_path=args.run_args,
        sample_manifest=args.sample_manifest,
        sample_limit=args.sample_limit,
        output_dir=args.output_dir,
        verify_aidocking_roots=not args.skip_aidocking_root_verification,
        aidocking_verification_evidence=args.aidocking_verification_evidence,
    )
    print(json.dumps(result, ensure_ascii=False, indent=2, sort_keys=True))
    return 0 if result.get("status") == "PASS" else 2


if __name__ == "__main__":
    raise SystemExit(main())
