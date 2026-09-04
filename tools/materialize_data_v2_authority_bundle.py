#!/usr/bin/env python3
"""Relocate and atomically publish a self-contained Data V2 authority bundle."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

_REPO = Path(__file__).resolve().parents[1]
if str(_REPO) not in sys.path:
    sys.path.insert(0, str(_REPO))

from multiflowdock.data_v2.authority_bundle import materialize_authority_bundle


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Materialize a stale-path authority manifest using only exact path "
            "suffixes below explicitly supplied relocation roots. Content-hash "
            "ambiguity and evidence-UID mismatch fail closed."
        )
    )
    parser.add_argument("--authority-manifest", required=True)
    parser.add_argument("--expected-authority-sha256", required=True)
    parser.add_argument("--output-root", required=True)
    parser.add_argument(
        "--relocation-root",
        action="append",
        default=[],
        required=True,
        help="Repeatable preserved evidence root used for exact suffix relocation.",
    )
    parser.add_argument("--summary", default="")
    parser.add_argument("--evidence-hashes", default="")
    parser.add_argument("--raw-root", default="")
    parser.add_argument("--progress-every", type=int, default=100)
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    result = materialize_authority_bundle(
        authority_manifest=args.authority_manifest,
        expected_authority_sha256=args.expected_authority_sha256,
        output_root=args.output_root,
        relocation_roots=args.relocation_root,
        summary_path=args.summary or None,
        evidence_hashes_path=args.evidence_hashes or None,
        raw_root=args.raw_root or None,
        progress_every=args.progress_every,
    )
    print(json.dumps(result, indent=2, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
