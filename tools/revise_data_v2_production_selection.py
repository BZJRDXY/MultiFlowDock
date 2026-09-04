#!/usr/bin/env python3
"""Append a stricter selection revision to an unpublished Data V2 workspace."""

from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path

_REPO = Path(__file__).resolve().parents[1]
if str(_REPO) not in sys.path:
    sys.path.insert(0, str(_REPO))

from multiflowdock.data_v2.production_workspace import (
    SERVER_DATASET_PARENT,
    revise_production_workspace_selection,
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Re-run the current production admission gate against a frozen but "
            "unpublished workspace, preserve the parent manifests, and freeze a "
            "strict-subset selection revision."
        )
    )
    parser.add_argument("--dataset-root", required=True)
    parser.add_argument("--reason", required=True)
    parser.add_argument(
        "--workers",
        type=int,
        default=int(os.environ.get("MFD_CPU_WORKERS", "24")),
    )
    parser.add_argument("--progress-every", type=int, default=500)
    parser.add_argument("--dataset-adapter-module", action="append", default=[])
    parser.add_argument("--expected-selected", type=int, default=None)
    parser.add_argument("--expected-excluded", type=int, default=None)
    parser.add_argument(
        "--expected-removed-id",
        action="append",
        default=[],
    )
    parser.add_argument(
        "--expected-removed-ids-from-build-report",
        default="",
        help=(
            "Optional failed AIDocking build_report.json. Every failure row must "
            "have a unique raw_sample_id, and the revised selection must remove "
            "exactly that set."
        ),
    )
    parser.add_argument(
        "--allow-nonserver-dataset-root",
        action="store_true",
        help="Test-only escape hatch; forbidden in formal server commands.",
    )
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    root = Path(args.dataset_root).expanduser().resolve()
    if os.name != "nt" and not args.allow_nonserver_dataset_root:
        try:
            relative = root.relative_to(SERVER_DATASET_PARENT.resolve())
        except ValueError as exc:
            raise ValueError(
                f"production dataset root must be under {SERVER_DATASET_PARENT}"
            ) from exc
        if len(relative.parts) != 1:
            raise ValueError(
                "production dataset root must be one direct child of "
                f"{SERVER_DATASET_PARENT}; actual={root}"
            )
    for name in (
        "OMP_NUM_THREADS",
        "OMP_THREAD_LIMIT",
        "MKL_NUM_THREADS",
        "OPENBLAS_NUM_THREADS",
        "NUMEXPR_NUM_THREADS",
    ):
        os.environ[name] = "1"
    expected_removed_ids = list(args.expected_removed_id)
    if args.expected_removed_ids_from_build_report:
        report_path = Path(
            args.expected_removed_ids_from_build_report
        ).expanduser().resolve()
        report = json.loads(report_path.read_text(encoding="utf-8"))
        failures = report.get("failures")
        if not isinstance(failures, list) or not failures:
            raise ValueError("FAILED_BUILD_REPORT_FAILURES_REQUIRED")
        report_ids = [str(row.get("raw_sample_id", "")).strip() for row in failures]
        if any(not value for value in report_ids):
            raise ValueError("FAILED_BUILD_REPORT_RAW_SAMPLE_ID_MISSING")
        if len(set(report_ids)) != len(report_ids):
            raise ValueError("FAILED_BUILD_REPORT_DUPLICATE_RAW_SAMPLE_ID")
        expected_removed_ids.extend(report_ids)
    if len(set(expected_removed_ids)) != len(expected_removed_ids):
        raise ValueError("EXPECTED_REMOVED_SAMPLE_ID_DUPLICATE")

    result = revise_production_workspace_selection(
        root,
        reason=args.reason,
        workers=args.workers,
        progress_every=args.progress_every,
        dataset_adapter_modules=tuple(args.dataset_adapter_module),
        expected_selected=args.expected_selected,
        expected_excluded=args.expected_excluded,
        expected_removed_ids=tuple(expected_removed_ids),
    )
    print(json.dumps(result, ensure_ascii=False, indent=2, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
