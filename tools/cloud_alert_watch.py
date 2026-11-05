#!/usr/bin/env python3
"""Local watchdog: exits as soon as cloud training raises an alert.

The DSH background-job completion notification is the operator wake-up signal.
"""
from __future__ import annotations

import json
import sys
import time
from pathlib import Path

import paramiko

HOST = "connect.westd.seetacloud.com"
PORT = 32781
USER = "root"
KEY = str(Path(r"C:\Users\34021") / ".ssh" / "id_ed25519")
REMOTE = Path("/root/autodl-tmp/osu_mania_4k_critic/runs/full_training")
LOCAL = Path(__file__).resolve().parents[1] / "runs" / "full_training" / "CLOUD_ALERT.json"
CHECK_SECONDS = 30
SUPERVISOR_STALE_SECONDS = 180


def connect():
    client = paramiko.SSHClient()
    client.set_missing_host_key_policy(paramiko.AutoAddPolicy())
    client.connect(HOST, port=PORT, username=USER, key_filename=KEY,
                   timeout=20, banner_timeout=20, auth_timeout=20)
    return client


def read_json(sftp, name: str, client) -> dict | None:
    path = REMOTE / name
    try:
        return json.loads(sftp.file(str(path)).read().decode("utf-8", "replace"))
    except Exception:
        return None


def main() -> int:
    client = None
    sftp = None
    last_supervisor = None
    failures = 0
    while True:
        try:
            if client is None:
                client = connect()
                sftp = client.open_sftp()
            alert = read_json(sftp, "ALERT.json", client)
            status = read_json(sftp, "supervisor_status.json", client)
            if alert:
                LOCAL.parent.mkdir(parents=True, exist_ok=True)
                LOCAL.write_text(json.dumps(alert, ensure_ascii=False, indent=2), encoding="utf-8")
                print(json.dumps({"event": "ALERT", "alert": alert}, ensure_ascii=False, indent=2), flush=True)
                return 2
            now = time.time()
            if status:
                last_supervisor = now
                if not status.get("process_running") and status.get("final_checkpoint"):
                    print(json.dumps({"event": "completed_or_stopped", "status": status}, ensure_ascii=False, indent=2), flush=True)
                    return 0
            elif last_supervisor is not None and now - last_supervisor > SUPERVISOR_STALE_SECONDS:
                print("cloud supervisor status is stale", flush=True)
                return 3
            failures = 0
        except Exception as exc:
            failures += 1
            try:
                if client is not None:
                    client.close()
            except Exception:
                pass
            client = None
            sftp = None
            print(f"local watchdog reconnect ({failures}): {exc}", flush=True)
            if failures >= 10:
                return 4
        time.sleep(CHECK_SECONDS)


if __name__ == "__main__":
    raise SystemExit(main())
