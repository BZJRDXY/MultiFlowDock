#!/usr/bin/env python3
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from multiflowdock.data_v2.aidocking_pt_preflight import (  # noqa: E402
    audit_aidocking_v2_pt_preflight,
)


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description=(
            "Read-only AIDocking V2 inventory for PT V2 mixed-smoke "
            "preparation. This tool does not build PT or modify AIDocking."
        )
    )
    parser.add_argument(
        "--aidocking-root",
        action="append",
        required=True,
        help=(
            "Published aidocking_v2 root. Repeat for Apo2Mol/APObind. "
            "Traversal follows each verified root_manifest sample order."
        ),
    )
    parser.add_argument(
        "--output-dir",
        required=True,
        help=(
            "Fresh strict child of "
            "/home/dataset-local/data_local/wuzheyu/outputs/."
        ),
    )
    parser.add_argument("--workers", type=int, default=24)
    parser.add_argument("--sample-timeout-sec", type=float, default=300.0)
    parser.add_argument("--supervisor-poll-sec", type=float, default=1.0)
    parser.add_argument("--terminate-grace-sec", type=float, default=5.0)
    parser.add_argument("--max-tasks-per-worker", type=int, default=250)
    parser.add_argument("--progress-every", type=int, default=100)
    parser.add_argument("--smoke-size", type=int, default=64)
    parser.add_argument(
        "--sample-limit-per-root",
        type=int,
        default=0,
        help=(
            "Deterministic root-manifest prefix audited per root. "
            "0 means the complete inventory; a positive value is execution-smoke "
            "scope only and cannot open the full-PT gate."
        ),
    )
    parser.add_argument(
        "--legacy-blacklist-file",
        action="append",
        default=[],
        help="Optional historical complex-ID blacklist; repeatable.",
    )
    return parser


def main() -> int:
    args = _parser().parse_args()
    result = audit_aidocking_v2_pt_preflight(
        aidocking_roots=args.aidocking_root,
        output_dir=args.output_dir,
        workers=args.workers,
        sample_timeout_sec=args.sample_timeout_sec,
        supervisor_poll_sec=args.supervisor_poll_sec,
        terminate_grace_sec=args.terminate_grace_sec,
        max_tasks_per_worker=args.max_tasks_per_worker,
        progress_every=args.progress_every,
        smoke_size=args.smoke_size,
        sample_limit_per_root=args.sample_limit_per_root,
        legacy_blacklist_files=args.legacy_blacklist_file,
    )
    print(json.dumps(result, ensure_ascii=False, indent=2, sort_keys=True))
    return 0 if str(result.get("status", "")).startswith("PASS") else 2


if __name__ == "__main__":
    raise SystemExit(main())
