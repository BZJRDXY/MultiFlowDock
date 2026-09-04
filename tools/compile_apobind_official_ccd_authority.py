from __future__ import annotations

import argparse
import json

from multiflowdock.data_v2.apobind_authority import (
    compile_apobind_authority_manifest,
)


def main() -> int:
    parser = argparse.ArgumentParser(
        description=(
            "Revalidate fixed APObind historical recovery rows against the "
            "official entry mmCIF and a frozen official CCD snapshot, then "
            "publish a strict AIDocking authority manifest."
        )
    )
    parser.add_argument("--fixed-sample-manifest", required=True)
    parser.add_argument("--historical-closure-tsv", required=True)
    parser.add_argument("--raw-root", required=True)
    parser.add_argument("--authority-source-root", required=True)
    parser.add_argument("--output-root", required=True)
    parser.add_argument("--release", required=True)
    parser.add_argument("--workers", type=int, default=24)
    parser.add_argument("--coordinate-tolerance-angstrom", type=float, default=0.05)
    parser.add_argument(
        "--allow-partial",
        action="store_true",
        help="Publish PASS rows even when another fixed sample fails. Off by default.",
    )
    args = parser.parse_args()
    summary = compile_apobind_authority_manifest(
        fixed_sample_manifest=args.fixed_sample_manifest,
        historical_closure_tsv=args.historical_closure_tsv,
        raw_root=args.raw_root,
        authority_source_root=args.authority_source_root,
        output_root=args.output_root,
        release=args.release,
        workers=args.workers,
        coordinate_tolerance_angstrom=args.coordinate_tolerance_angstrom,
        require_all_pass=not args.allow_partial,
    )
    print(json.dumps(summary, ensure_ascii=False, indent=2, sort_keys=True))
    return 0 if summary["status"] in {"PASS", "PASS_WITH_EXCLUSIONS"} else 3


if __name__ == "__main__":
    raise SystemExit(main())
