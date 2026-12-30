"""Run one live session with a progress watchdog and a durable JSON result."""

from __future__ import annotations

import argparse
import json
import math
import os
from pathlib import Path
import signal
import subprocess
import sys
from tempfile import NamedTemporaryFile
import threading
from time import monotonic


class _Termination(KeyboardInterrupt):
    pass


def _interrupted(signum, _frame):
    raise _Termination(signum)


def _read_report(path):
    try:
        value = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return None
    return value if isinstance(value, dict) else None


def _write_report(path, report):
    with NamedTemporaryFile(mode="w", encoding="utf-8", dir=path.parent, delete=False) as out:
        try:
            json.dump(report, out, ensure_ascii=False, indent=2, allow_nan=False)
            out.write("\n")
            out.close()
            os.replace(out.name, path)
        finally:
            Path(out.name).unlink(missing_ok=True)


def _progress_phase(line):
    try:
        event = json.loads(line).get("event")
    except (ValueError, AttributeError):
        return None
    if isinstance(event, dict) and event.get("stage") == "progress":
        phase = event.get("phase")
        if isinstance(phase, str) and phase:
            return phase
    return None


def _signal_group(process, signum):
    try:
        os.killpg(process.pid, signum)
    except ProcessLookupError:
        pass


def _stop(process, grace_s):
    _signal_group(process, signal.SIGTERM)
    try:
        process.wait(timeout=grace_s)
    except subprocess.TimeoutExpired:
        pass
    # Chromium or another child can outlive a worker that handled SIGTERM.
    _signal_group(process, signal.SIGKILL)
    return process.wait()


def supervise(command, out, *, startup_timeout=360.0, stall_timeout=45.0, grace_s=10.0):
    """Run a worker with a startup allowance and a separate active progress limit."""
    out = Path(out)
    partial = out.with_name(out.name + ".partial")
    if partial.exists():
        raise FileExistsError(f"Choose a new report path: {out}")
    out.parent.mkdir(parents=True, exist_ok=True)
    starting = {"supervisor": {"status": "starting"}}
    with out.open("x", encoding="utf-8") as reserved:
        json.dump(starting, reserved)
        reserved.write("\n")
    started = monotonic()
    progress = (None, started)
    lock = threading.Lock()
    returncode = None
    failure = None
    failure_message = None
    timeout_phase = None
    interrupt_signal = None

    def relay():
        nonlocal progress
        for line in process.stderr:
            phase = _progress_phase(line)
            if phase is not None:
                with lock:
                    progress = (phase, monotonic())
            try:
                print(line, end="", file=sys.stderr, flush=True)
            except OSError:
                pass

    try:
        process = subprocess.Popen(command, stderr=subprocess.PIPE, text=True,
                                   errors="replace", start_new_session=True)
    except OSError as exc:
        failure = "launch_failed"
        failure_message = f"{type(exc).__name__}: {exc}"
    else:
        reader = threading.Thread(target=relay, name="run-progress", daemon=True)
        reader.start()
        observing = False
        try:
            while process.poll() is None:
                with lock:
                    phase, last_progress = progress
                now = monotonic()
                if phase in ("observe", "finalize", "browser_cleanup", "cleanup",
                             "completed", "failed", "interrupted"):
                    observing = True
                if not observing and now - started > startup_timeout:
                    failure = "startup_timeout"
                    timeout_phase = phase
                    break
                if observing and now - last_progress > stall_timeout:
                    failure = "progress_timeout"
                    timeout_phase = phase
                    break
                try:
                    process.wait(timeout=min(0.25, startup_timeout, stall_timeout))
                except subprocess.TimeoutExpired:
                    pass
        except KeyboardInterrupt as exc:
            failure = "interrupted"
            interrupt_signal = exc.args[0] if isinstance(exc, _Termination) else signal.SIGINT
        finally:
            if failure or process.poll() is None:
                returncode = _stop(process, grace_s)
            else:
                returncode = process.returncode
            reader.join(timeout=1.0)
            if not reader.is_alive():
                process.stderr.close()

    report = _read_report(out)
    if report is None or report == starting:
        report = _read_report(partial) or {}
        failure = failure or "missing_report"
    if (returncode or report.get("error")) and failure is None:
        failure = "worker_failed"
    phase, _ = progress
    report["supervisor"] = {
        "status": failure or "completed", "last_phase": phase,
        "wall_s": round(monotonic() - started, 3), "returncode": returncode,
    }
    if failure in ("startup_timeout", "progress_timeout"):
        report["supervisor"]["timeout_phase"] = timeout_phase
    if failure:
        report["status"] = "interrupted" if failure == "interrupted" else "failed"
        report["error"] = report.get("error") or failure_message or failure
    _write_report(out, report)
    partial.unlink(missing_ok=True)
    if failure in ("startup_timeout", "progress_timeout"):
        return 124
    if failure == "interrupted":
        return 128 + interrupt_signal
    if returncode and returncode < 0:
        return 128 - returncode
    return returncode or int(failure is not None)


def _positive_seconds(value):
    seconds = float(value)
    if not math.isfinite(seconds) or seconds <= 0:
        raise argparse.ArgumentTypeError("Expected a positive number of seconds")
    return seconds


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True, help="New JSON report path")
    parser.add_argument("--startup-timeout", type=_positive_seconds, default=360.0)
    parser.add_argument("--stall-timeout", type=_positive_seconds, default=45.0)
    parser.add_argument("--grace", type=_positive_seconds, default=10.0)
    parser.add_argument("runner_args", nargs=argparse.REMAINDER)
    args = parser.parse_args(argv)
    flags = args.runner_args[1:] if args.runner_args[:1] == ["--"] else args.runner_args
    if any(flag == "--out" or flag.startswith("--out=") for flag in flags):
        parser.error("Set --out before the separator")
    command = [sys.executable, "-B", "-m", "world3d.live_runner", *flags, "--out", str(args.out)]
    previous = signal.signal(signal.SIGTERM, _interrupted)
    try:
        return supervise(command, args.out, startup_timeout=args.startup_timeout,
                         stall_timeout=args.stall_timeout, grace_s=args.grace)
    except OSError as exc:
        parser.error(str(exc))
    finally:
        signal.signal(signal.SIGTERM, previous)


if __name__ == "__main__":
    sys.exit(main())
