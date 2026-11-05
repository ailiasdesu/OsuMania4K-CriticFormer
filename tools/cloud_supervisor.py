#!/usr/bin/env python3
"""Cloud-side watchdog for long training runs.

Detects process death, stale progress, and recent tracebacks.  It writes an
ALERT.json plus supervisor_status.json so the local watchdog can wake the
operator immediately without polling the whole training log.
"""
from __future__ import annotations

import json
import os
import subprocess
import time
from datetime import datetime, timezone
from pathlib import Path

PROJECT = Path(__file__).resolve().parents[1]
RUN = PROJECT / "runs" / "full_training"
LOG = RUN / "cloud_train.log"
PROGRESS = RUN / "progress.json"
ALERT = RUN / "ALERT.json"
STATUS = RUN / "supervisor_status.json"
INTERVAL = 30
STALE_SECONDS = 900


def now() -> str:
    return datetime.now(timezone.utc).isoformat()


def atomic_write(path: Path, payload: dict) -> None:
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
    tmp.replace(path)


def process_running() -> bool:
    try:
        result = subprocess.run(
            ["pgrep", "-af", "train.py --stage"],
            capture_output=True, text=True, timeout=5,
        )
        lines = [line for line in result.stdout.splitlines() if "cloud_supervisor" not in line]
        return bool(lines)
    except Exception:
        return False


def log_tail(lines: int = 80) -> str:
    try:
        with LOG.open("r", encoding="utf-8", errors="replace") as handle:
            return "".join(handle.readlines()[-lines:])
    except OSError:
        return ""


def check() -> dict:
    process = process_running()
    progress_age = None
    if PROGRESS.exists():
        progress_age = max(0.0, time.time() - PROGRESS.stat().st_mtime)
    final_exists = any((RUN / f"stage{i}_final.pt").exists() for i in (1, 2, 3))
    tail = log_tail()
    alert = None
    if process and progress_age is not None and progress_age > STALE_SECONDS:
        alert = {
            "kind": "progress_stale",
            "message": f"training process alive but progress.json is {progress_age:.0f}s old",
        }
    if not process and not final_exists:
        alert = {"kind": "process_missing", "message": "no train.py --stage process and no final checkpoint"}
    if not process and final_exists:
        alert = {"kind": "completed_or_stopped", "message": "no active train process; a final checkpoint exists"}
    for needle in ("CUDA out of memory", "Traceback (most recent call last)"):
        if needle in tail:
            alert = {"kind": "traceback_or_oom", "message": f"log contains {needle}"}
            break
    if not process and not final_exists and "Killed" in tail:
        alert = {"kind": "killed", "message": "training process missing and log mentions Killed"}
    status = {
        "time": now(),
        "process_running": process,
        "progress_age_sec": None if progress_age is None else round(progress_age, 1),
        "final_checkpoint": final_exists,
        "alert": alert,
        "log_tail": tail[-2000:],
    }
    atomic_write(STATUS, status)
    if alert:
        alert_payload = {"time": now(), **alert, "status": status}
        atomic_write(ALERT, alert_payload)
        print("ALERT", json.dumps(alert_payload, ensure_ascii=False), flush=True)
    else:
        if ALERT.exists():
            try:
                ALERT.unlink()
            except OSError:
                pass
        print(json.dumps({k: status[k] for k in ("time", "process_running", "progress_age_sec", "final_checkpoint")}), flush=True)
    return status


def main() -> int:
    RUN.mkdir(parents=True, exist_ok=True)
    while True:
        try:
            check()
        except Exception as exc:
            print(f"supervisor error: {exc}", flush=True)
        time.sleep(INTERVAL)


if __name__ == "__main__":
    raise SystemExit(main())
