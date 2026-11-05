"""Continuously fetch cloud training status over one persistent SSH connection."""
from __future__ import annotations
import os
import time
from pathlib import Path
import paramiko

HOST = "connect.westd.seetacloud.com"
PORT = 32781
USER = "root"
KEY = str(Path(os.environ.get("USERPROFILE", r"C:\Users\34021")) / ".ssh" / "id_ed25519")
STATUS = Path(__file__).resolve().parents[1] / "runs" / "full_training" / "cloud_status.txt"
REMOTE = "bash /root/autodl-tmp/status.sh"

client = None

def connect():
    global client
    c = paramiko.SSHClient()
    c.set_missing_host_key_policy(paramiko.AutoAddPolicy())
    c.connect(HOST, port=PORT, username=USER, key_filename=KEY,
              timeout=20, banner_timeout=20, auth_timeout=20)
    client = c

def write_status(text: str) -> None:
    tmp = STATUS.with_suffix(".tmp")
    tmp.write_text(text, encoding="utf-8")
    tmp.replace(STATUS)

while True:
    try:
        if client is None:
            connect()
        _, stdout, stderr = client.exec_command(REMOTE, timeout=15)
        data = stdout.read().decode("utf-8", "replace")
        if data.strip():
            write_status(data)
    except Exception:
        try:
            if client is not None:
                client.close()
        except Exception:
            pass
        client = None
    time.sleep(0.2)
