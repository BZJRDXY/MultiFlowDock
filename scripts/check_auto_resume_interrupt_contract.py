#!/usr/bin/env python3
"""Contract checks for auto-resume checkpoint selection and graceful Ctrl+C."""

from __future__ import annotations

import importlib.util
import os
import signal
import subprocess
import sys
import tempfile
import time
from pathlib import Path
from types import SimpleNamespace


PROJECT = Path(__file__).resolve().parents[1]
WRAPPER_PATH = PROJECT / "scripts" / "train_auto_oom_resume.py"
TRAINER_PATH = PROJECT / "multiflowdock" / "train" / "trainer_se3torsion_fm.py"


def _load_wrapper():
    spec = importlib.util.spec_from_file_location("mfd_auto_resume_contract", WRAPPER_PATH)
    if spec is None or spec.loader is None:
        raise RuntimeError(f"cannot load {WRAPPER_PATH}")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def _check_checkpoint_selection(module) -> None:
    with tempfile.TemporaryDirectory(prefix="mfd_ckpt_policy_") as tmp:
        root = Path(tmp)
        latest = root / "ckpt_latest.pt"
        step = root / "ckpt_step2000.pt"
        interrupt = root / "ckpt_interrupt_E1_S2100.pt"
        oom = root / "ckpt_emergency_oom_E1_S2500.pt"
        now = time.time()
        for path, age in ((latest, 40), (step, 30), (interrupt, 20), (oom, 10)):
            path.write_bytes(b"checkpoint-contract")
            os.utime(path, (now - age, now - age))
        selected = module.latest_checkpoint(root, min_size_mb=0)
        assert selected == interrupt, (selected, interrupt)
        assert not module.is_model_only_emergency_checkpoint(interrupt)
        assert module.is_model_only_emergency_checkpoint(oom)
        latest.unlink()
        step.unlink()
        interrupt.unlink()
        assert module.latest_checkpoint(root, min_size_mb=0) == oom
        scoped = root / "trunk__trunk-only__ckpt_interrupt_E2_S3000.pt"
        scoped.write_bytes(b"checkpoint-contract")
        os.utime(scoped, (now, now))
        assert module.latest_checkpoint(root, min_size_mb=0) == scoped


def _check_command_wiring(module) -> None:
    args = SimpleNamespace(
        fixed_end_epoch=9,
        resume_exact=1,
        resume_optimizer_on_restart=1,
        resume_scaler_on_restart=1,
        auto_oom_blacklist=1,
        sample_refresh_on_resume=1,
        graceful_stop_on_signal=1,
        graceful_stop_file_resolved=Path("/tmp/mfd-graceful-stop"),
    )
    cmd = module.build_attempt_cmd(
        [
            sys.executable,
            "train.py",
            "--outdir",
            "/tmp/run",
            "--resume_static_trunk_component",
            "/tmp/source-trunk.pt",
            "--resume_static_trunk_component_sha256=abc",
        ],
        ckpt=Path("/tmp/trunk__trunk-only__ckpt_step2000.pt"),
        blacklist_file=Path("/tmp/blacklist.txt"),
        args=args,
    )
    assert "--resume_load_optimizer" in cmd
    assert cmd[cmd.index("--resume_load_optimizer") + 1] == "1"
    assert cmd[cmd.index("--resume_epoch_override") + 1] == "-1"
    assert cmd[cmd.index("--resume_completed_steps_in_epoch_override") + 1] == "-1"
    assert "--sample_exclude_ids_file" in cmd
    assert "--graceful_stop_file" in cmd
    assert "--graceful_stop_check_every_optimizer_steps" in cmd
    assert "--resume_static_trunk_component" not in cmd
    assert not any(token.startswith("--resume_static_trunk_component_sha256") for token in cmd)


def _check_trainer_source() -> None:
    source = TRAINER_PATH.read_text(encoding="utf-8")
    required = (
        "ckpt_interrupt_E",
        'tag="graceful_interrupt"',
        "include_optimizer=True",
        "include_scaler=True",
        "resume_completed_steps_in_epoch_exact",
        "_graceful_stop_requested",
        "def _normalize_resume_override",
        "return -1 if value is None else int(value)",
    )
    missing = [token for token in required if token not in source]
    assert not missing, f"trainer graceful-stop wiring missing: {missing}"
    forbidden = (
        'int(getattr(cfg, "resume_epoch_override", -1) or -1)',
        'int(getattr(cfg, "resume_completed_steps_in_epoch_override", -1) or -1)',
    )
    present = [token for token in forbidden if token in source]
    assert not present, f"zero-valued resume overrides are still collapsed: {present}"


def _check_posix_signal_flow() -> None:
    if os.name != "posix":
        print("[SKIP] POSIX Ctrl+C integration (non-POSIX host)")
        return
    child_code = (
        "import pathlib,sys,time;"
        "p=pathlib.Path(sys.argv[sys.argv.index('--graceful_stop_file')+1]);"
        "deadline=time.time()+20;"
        "\nwhile time.time()<deadline and not p.exists(): time.sleep(0.05);"
        "\nassert p.exists(), 'stop request missing';"
        "\np.unlink();print('[DUMMY] graceful request consumed',flush=True)"
    )
    with tempfile.TemporaryDirectory(prefix="mfd_ctrlc_contract_") as tmp:
        outdir = Path(tmp) / "run"
        cmd = [
            sys.executable,
            str(WRAPPER_PATH),
            "--outdir",
            str(outdir),
            "--auto-oom-blacklist",
            "0",
            "--graceful-stop-on-signal",
            "1",
            "--",
            sys.executable,
            "-c",
            child_code,
        ]
        proc = subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)
        time.sleep(0.5)
        proc.send_signal(signal.SIGINT)
        output, _ = proc.communicate(timeout=30)
        assert proc.returncode == 130, (proc.returncode, output)
        assert "graceful checkpoint requested" in output
        assert "[DUMMY] graceful request consumed" in output


def main() -> None:
    module = _load_wrapper()
    _check_checkpoint_selection(module)
    _check_command_wiring(module)
    _check_trainer_source()
    _check_posix_signal_flow()
    print("[PASS] auto-resume regular-checkpoint and graceful Ctrl+C contracts")


if __name__ == "__main__":
    main()
