"""One-shot, opt-in graceful stop at an empty Atlas wave near its original budget.

This is not a monitor or controller. Default mode only inspects. It never
restarts, dispatches, retries, or signals a worker. The existing owner may call
--drain-if-due once within the original phase's early closeout reserve. This
call may wait at most45 seconds for a fresh empty-wave receipt and an empty
real process tree before SIGINT is sent to the existing controller.
"""
import argparse
import datetime
import json
from pathlib import Path
import signal
import time


CPU_BUDGET = 115200
NEXT_WAVE_AND_CLOSEOUT = 6000
MAX_EMPTY_WAVE_WAIT = 45


def decision(progress, children, receipt_age):
    if progress["cpu_budget_seconds"] != CPU_BUDGET:
        raise ValueError("Original 32CPUh budget identity changed")
    remaining = CPU_BUDGET - progress["cpu_seconds_with_reserve"]
    if remaining > NEXT_WAVE_AND_CLOSEOUT:
        return "NOT_DUE"
    if children or progress["running_jobs"]:
        return "WAIT_HEALTHY_WORKERS"
    if progress["state"] != "WAVE_COMPLETE" or not 0 <= receipt_age <= 5:
        return "WAIT_FRESH_EMPTY_WAVE"
    return "DRAIN_READY"


def wait_for_empty_wave(inspect, wait_seconds, *, clock=time.monotonic, pause=time.sleep):
    """Bound one existing caller's check; never signal, dispatch or start a job."""
    if not 0 <= wait_seconds <= MAX_EMPTY_WAVE_WAIT:
        raise ValueError("Empty-wave waiting must remain within0..45 seconds")
    started = clock()
    deadline = started + wait_seconds
    result = inspect()
    while result["decision"].startswith("WAIT_"):
        remaining = deadline - clock()
        if remaining <= 0:
            result = dict(result, last_decision=result["decision"], decision="WAIT_TIMEOUT")
            break
        pause(min(.2, remaining))
        result = inspect()
    return dict(result, empty_wave_wait_seconds=clock()-started)


def main():
    import psutil

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--work", required=True, type=Path)
    parser.add_argument("--expected-pid", required=True, type=int)
    parser.add_argument("--drain-if-due", action="store_true")
    parser.add_argument("--wait-seconds", type=float, default=MAX_EMPTY_WAVE_WAIT,
                        help="Opt-in drain only: bounded empty-wave wait,0..45 seconds")
    args = parser.parse_args()
    if not 0 <= args.wait_seconds <= MAX_EMPTY_WAVE_WAIT:
        parser.error("--wait-seconds must remain within0..45")
    work = args.work.resolve()
    expected = Path("/data/exp/users/wuzheyu/datasets/raw/Experimental_ApoHolo_Atlas/work/atlas_new_processing_20261024_135235")
    if work != expected:
        raise ValueError("This closeout applies only to the existing Atlas phase")
    controller = psutil.Process(args.expected_pid)
    identity = controller.create_time()
    command = controller.cmdline()
    if not any(str(work / "recipe_memory8_v2/run_new_atlas_processing_pipeline.py") == x for x in command):
        raise ValueError("Current PID is not the expected live Atlas controller")
    def inspect():
        if not controller.is_running() or psutil.Process(args.expected_pid).create_time() != identity:
            raise RuntimeError("Controller birth identity changed; no signal sent")
        if controller.cmdline() != command:
            raise RuntimeError("Controller command changed; no signal sent")
        progress = json.loads((work / "processing_progress.json").read_text())
        if progress["pid"] != args.expected_pid:
            raise ValueError("Progress belongs to a different controller")
        now = datetime.datetime.now(datetime.timezone.utc)
        age = (now - datetime.datetime.fromisoformat(progress["updated_at"])).total_seconds()
        children = controller.children(recursive=True)
        return dict(checked_at=now.isoformat(), decision=decision(progress, children, age),
                    pid=args.expected_pid, process_start_time=identity,
                    remaining_charged_cpu_seconds=CPU_BUDGET-progress["cpu_seconds_with_reserve"],
                    next_wave_and_closeout_cpu_seconds=NEXT_WAVE_AND_CLOSEOUT,
                    early_closeout_reserve_cpu_seconds=NEXT_WAVE_AND_CLOSEOUT,
                    live_child_pids=[x.pid for x in children], progress=progress,
                    signal_sent=False, mode="OPT_IN_DRAIN" if args.drain_if_due else "READ_ONLY")

    result = inspect()
    if args.drain_if_due and result["decision"].startswith("WAIT_"):
        result = wait_for_empty_wave(inspect, args.wait_seconds)
    if not args.drain_if_due or result["decision"] != "DRAIN_READY":
        print(json.dumps(result, ensure_ascii=False))
        return
    # Fresh independent check immediately before recording and sending SIGINT.
    latest = inspect()
    if latest["decision"] != "DRAIN_READY":
        print(json.dumps(dict(latest, decision="WAIT_PRECONDITION_CHANGED"), ensure_ascii=False))
        return
    result = dict(latest, empty_wave_wait_seconds=result.get("empty_wave_wait_seconds",0))
    receipt = work / ("budget_boundary_drain_signal_" + str(args.expected_pid) + ".json")
    with receipt.open("x", encoding="utf-8") as output:
        json.dump(dict(result, signal="SIGINT", intent="Graceful empty-wave budget closeout; no restart or worker signal"), output, ensure_ascii=False, indent=2)
    controller.send_signal(signal.SIGINT)
    result["signal_sent"] = True
    # One bounded verification; failure to exit never authorizes escalation.
    deadline = time.monotonic() + 10
    while time.monotonic() < deadline:
        try:
            exited = not controller.is_running() or controller.status() == psutil.STATUS_ZOMBIE
        except psutil.NoSuchProcess:
            exited = True
        if exited:
            result["controller_exited"] = True
            break
        time.sleep(.2)
    else:
        result["controller_exited"] = False
    result["next_action"] = "Verify release/IDs, original cumulative costs and lock release; do not restart. SIGINT evidence is coordinated closeout, not native scientific failure."
    with receipt.with_name(receipt.stem + "_result.json").open("x", encoding="utf-8") as output:
        json.dump(result, output, ensure_ascii=False, indent=2)
    print(json.dumps(result, ensure_ascii=False))


if __name__ == "__main__":
    main()
