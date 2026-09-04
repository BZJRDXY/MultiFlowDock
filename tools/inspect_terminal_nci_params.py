#!/usr/bin/env python3
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from multiflowdock.models.terminal_nci_interaction_scorer import TerminalEquivariantNCIConfig, TerminalEquivariantNCIInteractionScorer


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--device", default="cpu")
    args = ap.parse_args()
    device = torch.device(args.device if torch.cuda.is_available() and str(args.device).startswith("cuda") else "cpu")
    model = TerminalEquivariantNCIInteractionScorer(TerminalEquivariantNCIConfig()).to(device)
    groups: dict[str, int] = {}
    for name, p in model.named_parameters():
        key = name.split(".", 1)[0]
        groups[key] = groups.get(key, 0) + int(p.numel())
    total = sum(groups.values())
    print("[TERMINAL_NCI_PARAMS]")
    for k, v in sorted(groups.items(), key=lambda kv: kv[0]):
        print(f"{k:32s} {v:10d} {v/1e6:8.3f}M")
    print(f"{'terminal_nci_total':32s} {total:10d} {total/1e6:8.3f}M")


if __name__ == "__main__":
    main()

