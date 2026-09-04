#!/usr/bin/env python3
from __future__ import annotations

import argparse
import json
from pathlib import Path

from multiflowdock.data_v2_candidate.baseline_reproduction import write_report


def main() -> int:
    p = argparse.ArgumentParser()
    p.add_argument("--repo-root", default=str(Path(__file__).resolve().parents[1]))
    p.add_argument("--output-json", required=True)
    args = p.parse_args()
    rows = write_report(args.repo_root, args.output_json)
    print(json.dumps({"checks": rows}, indent=2, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

