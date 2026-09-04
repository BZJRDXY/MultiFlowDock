#!/usr/bin/env python3
"""Freeze one self-contained Data V2 production workspace.

This is long-lived project tooling.  Dataset-specific paths and historical
evidence selections belong in the one-time server command, not in this file.
"""

from __future__ import annotations

import argparse
import copy
import json
import os
import sys
from pathlib import Path

_REPO = Path(__file__).resolve().parents[1]
if str(_REPO) not in sys.path:
    sys.path.insert(0, str(_REPO))

from multiflowdock.data_v2.production_workspace import (
    SERVER_DATASET_PARENT,
    load_production_workspace_manifest,
    plan_production_workspace,
    prepare_production_workspace,
)


def _optional_nonnegative(value: str) -> int | None:
    parsed = int(value)
    return None if parsed < 0 else parsed


def _evidence_source(value: str) -> tuple[str, str]:
    label, separator, path = value.partition("=")
    if not separator or not label.strip() or not path.strip():
        raise argparse.ArgumentTypeError("expected LABEL=/absolute/path")
    return label.strip(), path.strip()


def _terminal_summary(result: dict[str, object]) -> dict[str, object]:
    """Keep complete inventories on disk without flooding the terminal."""

    summary = copy.deepcopy(result)
    moved = summary.get("moved_legacy_evidence")
    if isinstance(moved, list):
        for item in moved:
            if isinstance(item, dict) and "files" in item:
                item["files_manifest"] = "stored_in_workspace_manifest"
                del item["files"]
    return summary


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Compile the complete production selection manifest, freeze all "
            "recovered-ligand authority dependencies inside the dataset root, "
            "and transactionally move explicitly named legacy evidence from "
            "outputs/tmp into that root."
        )
    )
    parser.add_argument("--dataset", required=True)
    parser.add_argument("--release", required=True)
    parser.add_argument("--raw-root", required=True)
    parser.add_argument("--dataset-root", required=True)
    parser.add_argument("--authority-manifest", default="")
    parser.add_argument(
        "--authority-trust-manifest",
        default="",
        help=(
            "APObind merge trust manifest. Required when authority rows are "
            "selected; it binds the final authority JSONL to summary, evidence "
            "hashes, and complete pass/fail coverage."
        ),
    )
    parser.add_argument(
        "--dataset-adapter-module",
        action="append",
        default=[],
    )
    parser.add_argument(
        "--workers",
        type=int,
        default=int(os.environ.get("MFD_CPU_WORKERS", "24")),
    )
    parser.add_argument("--progress-every", type=int, default=500)
    parser.add_argument(
        "--move-evidence-source",
        action="append",
        type=_evidence_source,
        default=[],
        metavar="LABEL=/absolute/path",
        help=(
            "Repeatable. The exact file/directory must be below the server "
            "outputs or tmp root. It is hash-inventoried, atomically moved into "
            "provenance/legacy_sources, rehashed, and rolled back on failure."
        ),
    )
    for name in (
        "discovered",
        "selected",
        "excluded",
        "raw-strict-valid",
        "authority-selected",
    ):
        parser.add_argument(
            f"--expected-{name}",
            type=_optional_nonnegative,
            default=None,
            metavar="N",
        )
    parser.add_argument(
        "--allow-nonserver-dataset-root",
        action="store_true",
        help="Test-only escape hatch; forbidden in formal server commands.",
    )
    parser.add_argument(
        "--plan-only",
        action="store_true",
        help=(
            "Read-only full selection/authority/evidence-path preflight. "
            "It creates no workspace and moves no files."
        ),
    )
    parser.add_argument(
        "--verify-only",
        action="store_true",
    )
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    for name in (
        "OMP_NUM_THREADS",
        "OMP_THREAD_LIMIT",
        "MKL_NUM_THREADS",
        "OPENBLAS_NUM_THREADS",
        "NUMEXPR_NUM_THREADS",
    ):
        os.environ[name] = "1"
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
    if args.plan_only and args.verify_only:
        raise ValueError("--plan-only and --verify-only are mutually exclusive")
    if args.verify_only:
        result = load_production_workspace_manifest(root)
    elif args.plan_only:
        result = plan_production_workspace(
            raw_root=args.raw_root,
            dataset_root=root,
            dataset=args.dataset,
            release=args.release,
            authority_manifest=args.authority_manifest or None,
            authority_trust_manifest=args.authority_trust_manifest or None,
            dataset_adapter_modules=args.dataset_adapter_module,
            workers=args.workers,
            progress_every=args.progress_every,
            move_evidence_sources=args.move_evidence_source,
            expected_discovered=args.expected_discovered,
            expected_selected=args.expected_selected,
            expected_excluded=args.expected_excluded,
            expected_raw_strict_valid=args.expected_raw_strict_valid,
            expected_authority_selected=args.expected_authority_selected,
        )
    else:
        result = prepare_production_workspace(
            raw_root=args.raw_root,
            dataset_root=root,
            dataset=args.dataset,
            release=args.release,
            authority_manifest=args.authority_manifest or None,
            authority_trust_manifest=args.authority_trust_manifest or None,
            dataset_adapter_modules=args.dataset_adapter_module,
            workers=args.workers,
            progress_every=args.progress_every,
            move_evidence_sources=args.move_evidence_source,
            expected_discovered=args.expected_discovered,
            expected_selected=args.expected_selected,
            expected_excluded=args.expected_excluded,
            expected_raw_strict_valid=args.expected_raw_strict_valid,
            expected_authority_selected=args.expected_authority_selected,
        )
    print(json.dumps(_terminal_summary(result), indent=2, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
