"""Sequential full training driver for the local Ranked/Loved corpus.

Runs:
  1. Stage 1 (self-supervised) on local_4k_ranked_loved_core.jsonl
  2. Stage 2 (accent + SimPO) resuming stage1_final.pt
  3. Stage 3 (weak-label warm-start) resuming stage2_final.pt with the weak
     manifest and the local critique tokenizer.

Audio features are cached on demand on the first epoch.  This script is meant to
be launched as a long-running background job; all output is mirrored to
runs/full_training/pipeline.log.

Usage:
    python tools/run_full_training.py
"""
from __future__ import annotations

import json
import os
import subprocess
import sys
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Optional

PROJECT_ROOT = Path(__file__).resolve().parents[1]
RUN_DIR = PROJECT_ROOT / "runs" / "full_training"
LOG_PATH = RUN_DIR / "pipeline.log"
STATUS_PATH = RUN_DIR / "pipeline_status.json"
CORE_MANIFEST = PROJECT_ROOT / "data" / "manifests" / "local_4k_ranked_loved_all_unique.jsonl"
WEAK_MANIFEST = PROJECT_ROOT / "data" / "manifests" / "local_4k_ranked_loved_all_unique_weak_labels.jsonl"
CACHE_DIR = Path(r"E:\osu_critic_cache_all")
TOKENIZER_DIR = PROJECT_ROOT / "data" / "tokenizer_critic_weak"


def _now() -> str:
    return datetime.now(timezone.utc).isoformat()


def _write_status(payload: dict[str, Any]) -> None:
    RUN_DIR.mkdir(parents=True, exist_ok=True)
    STATUS_PATH.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")


def _console_write(text: str, end: str = "") -> None:
    """Write to the Windows console without crashing on replacement chars."""
    try:
        print(text, end=end, flush=True)
    except UnicodeEncodeError:
        encoding = getattr(sys.stdout, "encoding", None) or "utf-8"
        safe = text.encode(encoding, errors="replace").decode(encoding, errors="replace")
        print(safe, end=end, flush=True)


def _log(message: str) -> None:
    RUN_DIR.mkdir(parents=True, exist_ok=True)
    line = f"[{_now()}] {message}"
    _console_write(line + "\n")
    with LOG_PATH.open("a", encoding="utf-8") as handle:
        handle.write(line + "\n")


PAUSE_EXIT_CODE = 42


def _run_stage(command: list[str], stage_name: str, status: dict[str, Any]) -> bool:
    cmd = [sys.executable, "train.py", *command]
    _log(f"START {stage_name}: {' '.join(cmd)}")
    status["current_stage"] = stage_name
    status["stages"].setdefault(stage_name, {})["started_at"] = _now()
    _write_status(status)
    env = dict(os.environ)
    env["PYTHONUNBUFFERED"] = "1"
    env["OMP_NUM_THREADS"] = "1"
    env["MKL_NUM_THREADS"] = "1"
    env["OPENBLAS_NUM_THREADS"] = "1"
    env["TOKENIZERS_PARALLELISM"] = "false"
    with LOG_PATH.open("a", encoding="utf-8") as log_handle:
        log_handle.write("\n" + "=" * 100 + "\n")
        log_handle.write(f"START {stage_name}\n")
        log_handle.write("=" * 100 + "\n")
        log_handle.flush()
        process = subprocess.Popen(
            cmd,
            cwd=str(PROJECT_ROOT),
            env=env,
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            text=True,
            encoding="utf-8",
            errors="replace",
            bufsize=1,
        )
        assert process.stdout is not None
        for line in process.stdout:
            _console_write(line)
            log_handle.write(line)
            log_handle.flush()
        returncode = process.wait()
    entry = status["stages"][stage_name]
    entry["finished_at"] = _now()
    entry["returncode"] = int(returncode)
    if returncode == PAUSE_EXIT_CODE:
        status["state"] = "paused"
        status["paused_stage"] = stage_name
        status["paused_at"] = _now()
        entry["paused"] = True
        _write_status(status)
        _log(f"PAUSE {stage_name} checkpoint ready")
        return True
    if returncode != 0:
        status["state"] = "failed"
        status["error"] = f"{stage_name} exited with {returncode}"
        _write_status(status)
        _log(f"FAIL {stage_name} returncode={returncode}")
        raise RuntimeError(f"{stage_name} failed with returncode {returncode}")
    status["state"] = "running"
    _write_status(status)
    _log(f"FINISH {stage_name}")
    return False


def main() -> int:
    for path in (CORE_MANIFEST, WEAK_MANIFEST, TOKENIZER_DIR):
        if not path.exists():
            raise FileNotFoundError(f"required training input missing: {path}")
    RUN_DIR.mkdir(parents=True, exist_ok=True)
    status: dict[str, Any] = {
        "started_at": _now(),
        "state": "running",
        "current_stage": None,
        "project_root": str(PROJECT_ROOT),
        "manifests": {"stage1_2": str(CORE_MANIFEST), "stage3": str(WEAK_MANIFEST)},
        "stages": {},
        "label_warning": "Stage 3 uses weak_heuristic_v1 labels, not human ground truth.",
    }
    status["stages"]["stage1"] = {}
    status["stages"]["stage2"] = {}
    status["stages"]["stage3"] = {}
    _write_status(status)

    finals = {
        1: RUN_DIR / "stage1_final.pt",
        2: RUN_DIR / "stage2_final.pt",
        3: RUN_DIR / "stage3_final.pt",
    }
    paused = {stage: RUN_DIR / f"stage{stage}_paused.pt" for stage in (1, 2, 3)}
    base_args = [
        "--cache-dir", str(CACHE_DIR),
        "--output-dir", str(RUN_DIR),
        "--num-workers", "12",
        "--max-seq-len", "3584",
        "--log-every", "1",
    ]
    for stage in (1, 2, 3):
        if finals[stage].exists():
            _log(f"SKIP stage {stage}: final checkpoint already exists")
            continue
        resume_path: Optional[Path] = None
        if paused[stage].exists():
            resume_path = paused[stage]
            _log(f"AUTO-RESUME stage {stage} from {resume_path.name}")
        elif stage > 1:
            previous_final = finals[stage - 1]
            if not previous_final.exists():
                raise FileNotFoundError(
                    f"cannot start stage {stage}: {previous_final.name} is missing"
                )
            resume_path = previous_final
            _log(f"START stage {stage} from {resume_path.name}")
        if stage == 3:
            command = [
                "--stage", "3",
                "--manifest", str(WEAK_MANIFEST),
                "--tokenizer", str(TOKENIZER_DIR),
                *base_args,
            ]
        else:
            command = ["--stage", str(stage), "--manifest", str(CORE_MANIFEST), *base_args]
        if resume_path is not None:
            command += ["--resume", str(resume_path)]
        if _run_stage(command, f"stage{stage}", status):
            return PAUSE_EXIT_CODE
        if not finals[stage].exists():
            raise RuntimeError(
                f"stage {stage} finished without writing {finals[stage].name}"
            )
    status["state"] = "completed"
    status["finished_at"] = _now()
    _write_status(status)
    _log("ALL STAGES COMPLETED")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
