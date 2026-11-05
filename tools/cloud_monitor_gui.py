#!/usr/bin/env python3
"""Tkinter live monitor for cloud training status (no console QuickEdit)."""
from __future__ import annotations

import json
import time
import tkinter as tk
from pathlib import Path
from tkinter import ttk

ROOT = Path(__file__).resolve().parents[1]
STATUS = ROOT / "runs" / "full_training" / "cloud_status.txt"


def split_sections(text: str) -> dict[str, str]:
    parts = text.split("---")
    keys = ["progress", "gpu", "sys", "ckpt", "cache", "log"]
    result = {key: "" for key in keys}
    for index, key in enumerate(keys):
        if index < len(parts):
            result[key] = parts[index].strip()
    return result


def format_progress(raw: str) -> list[str]:
    if not raw or not raw.lstrip().startswith("{"):
        return ["Training not started / no progress yet"]
    try:
        payload = json.loads(raw)
    except json.JSONDecodeError:
        return ["progress.json is being written..."]
    lines = [
        f"stage      : {payload.get('stage', '-')}    epoch: {payload.get('epoch', '-')}",
        f"optim step : {payload.get('step', '-')} / {payload.get('total_step_target', '-')}",
        f"progress   : {float(payload.get('progress', 0.0)) * 100:.2f}%",
        f"loss       : {payload.get('loss', '-')}",
        f"learning   : {payload.get('lr', '-')}",
    ]
    speed = payload.get("steps_per_second")
    if speed:
        lines.append(f"speed      : {1.0 / float(speed) / 60.0:.2f} min/step")
    elapsed = payload.get("elapsed_seconds")
    if elapsed is not None:
        lines.append(f"elapsed    : {float(elapsed) / 3600.0:.1f} h")
    eta = payload.get("eta_seconds")
    if eta is not None:
        lines.append(f"ETA        : {float(eta) / 3600.0:.1f} h")
    lines.append(f"updated    : {payload.get('updated_at', '-')}")
    return lines


def format_gpu(raw: str) -> list[str]:
    if not raw:
        return ["GPU        : -"]
    cols = [item.strip() for item in raw.split(",")]
    if len(cols) < 11:
        return [f"GPU        : {raw}"]
    fan = "host-controlled" if cols[7] == "[N/A]" else cols[7]
    return [
        f"GPU        : {cols[0]}",
        f"GPU state  : util {cols[1]}  power {cols[2]}  SM {cols[4]}  mem {cols[5]}  temp {cols[6]}  fan {fan}",
        f"GPU memory : used {cols[8]}  free {cols[9]}  total {cols[10]}",
    ]


class Monitor:
    def __init__(self, root: tk.Tk) -> None:
        self.root = root
        self.root.title("CriticFormer Cloud Monitor")
        self.root.geometry("1050x760")
        self.root.configure(bg="#0b1020")
        style = ttk.Style()
        style.theme_use("clam")
        self.frame = tk.Frame(root, bg="#0b1020")
        self.frame.pack(fill=tk.BOTH, expand=True, padx=8, pady=8)
        self.text = tk.Text(
            self.frame,
            bg="#0b1020",
            fg="#dce6ff",
            insertbackground="#dce6ff",
            font=("Consolas", 10),
            wrap="word",
            relief=tk.FLAT,
            padx=8,
            pady=8,
            state=tk.DISABLED,
        )
        self.scroll = tk.Scrollbar(self.frame, command=self.text.yview)
        self.text.configure(yscrollcommand=self.scroll.set)
        self.scroll.pack(side=tk.RIGHT, fill=tk.Y)
        self.text.pack(side=tk.LEFT, fill=tk.BOTH, expand=True)
        self.text.tag_config("header", foreground="#69d2ff")
        self.text.tag_config("ok", foreground="#7cf0a4")
        self.text.tag_config("warn", foreground="#ffd166")
        self.text.tag_config("dim", foreground="#8fa0c0")
        self.root.after(100, self.refresh)

    def refresh(self) -> None:
        now = time.strftime("%Y-%m-%d %H:%M:%S")
        try:
            text = STATUS.read_text(encoding="utf-8")
            mtime = STATUS.stat().st_mtime
            age = max(0.0, time.time() - mtime)
        except OSError:
            text = ""
            age = -1.0
        sections = split_sections(text)
        lines: list[str] = []
        lines.append("=" * 78)
        lines.append(" OsuMania4K-CriticFormer  |  RTX PRO 6000 96GB  |  CLOUD LIVE TRAINING")
        lines.append("=" * 78)
        lines.append(f"local      : {now}")
        lines.append(f"data age   : {age:.1f} s" if age >= 0 else "data age   : waiting")
        lines.append("")
        progress_lines = format_progress(sections["progress"])
        if sections["progress"].lstrip().startswith("{"):
            lines.append("TRAINING")
            lines.extend(progress_lines)
        else:
            lines.append("STATUS")
            lines.extend(progress_lines)
        lines.append("")
        lines.append("GPU")
        lines.extend(format_gpu(sections["gpu"]))
        lines.append("")
        lines.append("CACHE")
        lines.append(sections["cache"].replace("\n", "  ") or "-")
        lines.append("")
        lines.append("SYSTEM")
        lines.extend([line for line in sections["sys"].splitlines() if line.strip()] or ["-"])
        lines.append("")
        lines.append("CHECKPOINTS")
        lines.extend(sections["ckpt"].splitlines() or ["-"])
        lines.append("")
        lines.append("LAST LOG")
        lines.extend(sections["log"].splitlines() or ["-"])
        self.text.configure(state=tk.NORMAL)
        self.text.delete("1.0", tk.END)
        for line in lines:
            tag = None
            if line.startswith("=") or line in ("TRAINING", "STATUS", "GPU", "CACHE", "SYSTEM", "CHECKPOINTS", "LAST LOG"):
                tag = "header"
            elif line.startswith("stage") or line.startswith("optim step") or line.startswith("loss"):
                tag = "ok"
            elif line.startswith("ETA") or line.startswith("updated"):
                tag = "warn"
            elif line.startswith("data age"):
                tag = "dim"
            self.text.insert(tk.END, line + "\n", tag)
        self.text.configure(state=tk.DISABLED)
        self.text.see(tk.END)
        self.root.after(1000, self.refresh)


def main() -> None:
    root = tk.Tk()
    Monitor(root)
    root.mainloop()


if __name__ == "__main__":
    main()
