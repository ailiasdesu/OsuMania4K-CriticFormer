#!/usr/bin/env python
"""Large-scale three-stage training launcher for OsuMania4K-CriticFormer.

RTX 30-series profiles are selected automatically from the detected VRAM:
  rtx3060_6gb  -> batch 1, grad_accum 16, T=3584, bf16, 12 workers, TDS
  rtx3060_8gb  -> batch 1, grad_accum 16, T=3072, bf16, 3 workers
  rtx3060_12gb -> batch 2, grad_accum 8,  T=4096, bf16, 4 workers
Use --profile rtx3060_6gb (or 8gb / 12gb) to force one, or --profile custom.

Examples
--------
Stage-by-stage on one GPU (recommended for a real corpus):

    python train.py --stage 1
    python train.py --stage 2 --resume runs/stage1_final.pt
    python train.py --stage 3 --resume runs/stage2_final.pt

Warm the audio/feature cache before starting (important for a large corpus):

    python train.py --precache-only --num-workers 2

Continue an interrupted stage (trainer restores model/optimizer/scheduler/scaler):

    python train.py --stage 2 --resume runs/stage2_step500.pt --start-epoch 3 --start-step 500

The script is single-process / single-GPU primary; memory is controlled by
batch size, grad accumulation, max sequence length and gradient checkpointing.
"""
from __future__ import annotations

import argparse
import json
import random
import sys
import warnings
from pathlib import Path
from typing import Any, Mapping, Optional

import numpy as np
import torch

PROJECT_ROOT = Path(__file__).resolve().parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from configs import load_config
from data.dataset import build_dataloader
from models.critic_former import build_model
from training.trainer import PAUSE_EXIT_CODE, CriticFormerTrainer, TrainingPaused


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Train OsuMania4K-CriticFormer in three stages.",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    parser.add_argument("--config", default=str(PROJECT_ROOT / "configs" / "default_config.yaml"),
                        help="YAML config file")
    parser.add_argument(
        "--profile",
        choices=("auto", "custom", "rtx3060_6gb", "rtx3060_8gb", "rtx3060_12gb"),
        default="auto",
        help="VRAM-aware defaults; auto detects an RTX 3060 variant",
    )
    parser.add_argument("--stage", choices=("1", "2", "3", "all"), default="all",
                        help="Training stage (all runs 1 -> 2 -> 3 sequentially)")
    parser.add_argument("--epochs", type=int, default=None,
                        help="Override epochs for this run / every stage")
    parser.add_argument("--batch-size", type=int, default=None)
    parser.add_argument("--grad-accum-steps", type=int, default=None)
    parser.add_argument("--num-workers", type=int, default=None)
    parser.add_argument("--max-seq-len", type=int, default=None)
    parser.add_argument("--amp", choices=("bf16", "fp16", "off"), default=None)
    parser.add_argument("--device", choices=("auto", "cuda", "cpu"), default=None)
    parser.add_argument("--gradient-checkpointing", action=argparse.BooleanOptionalAction,
                        default=None)
    parser.add_argument("--seed", type=int, default=None)
    parser.add_argument("--resume", default=None, help="checkpoint to restore before training")
    parser.add_argument("--start-epoch", type=int, default=None,
                        help="first epoch when resuming; defaults to checkpoint epoch")
    parser.add_argument("--start-step", type=int, default=None,
                        help="optimizer step when resuming; defaults to checkpoint step")
    parser.add_argument("--osu-dir", default=None)
    parser.add_argument("--audio-dir", default=None)
    parser.add_argument("--metadata-dir", default=None)
    parser.add_argument("--cache-dir", default=None)
    parser.add_argument("--manifest", default=None)
    parser.add_argument("--tokenizer", default=None,
                        help="optional HuggingFace tokenizer path for Stage-3 critique LM")
    parser.add_argument("--output-dir", default=None)
    parser.add_argument("--log-every", type=int, default=None)
    parser.add_argument("--precache-only", action="store_true",
                        help="only extract and cache audio/chart features for all splits")
    return parser


def _resolve_cli_path(value: Optional[str]) -> Optional[str]:
    if value is None:
        return None
    path = Path(value).expanduser()
    if not path.is_absolute():
        path = Path.cwd() / path
    return str(path.resolve())


_PROFILES: dict[str, dict[str, Any]] = {
    "rtx3060_6gb": {
        "training": {
            "batch_size": 1,
            "eval_batch_size": 1,
            "grad_accum_steps": 16,
            "num_workers": 12,
            "prefetch_factor": 3,
            "persistent_workers": True,
            "amp": "bf16",
            "gradient_checkpointing": True,
            "fused_optimizer": True,
            "save_every_steps": 25,
            "log_every": 10,
        },
        "data": {
            "max_seq_len": 3584,
            "cache_audio": True,
            "audio_workers": 12,
            "audio_device": "cpu",
            "dataset": {"use_cache": True, "memory_cache_size": 2},
        },
        "model": {
            "gradient_checkpointing": True,
            "audio_encoder": {"grad_checkpointing": True, "max_full_attention": 256},
            "chart_encoder": {"grad_checkpointing": True},
        },
    },
    "rtx3060_8gb": {
        "training": {
            "batch_size": 1,
            "eval_batch_size": 1,
            "grad_accum_steps": 16,
            "num_workers": 3,
            "prefetch_factor": 2,
            "persistent_workers": True,
            "amp": "bf16",
            "gradient_checkpointing": True,
            "fused_optimizer": True,
            "save_every_steps": 250,
            "log_every": 10,
        },
        "data": {
            "max_seq_len": 3072,
            "cache_audio": True,
            "audio_workers": 3,
            "audio_device": "cpu",
            "dataset": {"use_cache": True, "memory_cache_size": 2},
        },
        "model": {
            "gradient_checkpointing": True,
            "audio_encoder": {"grad_checkpointing": True, "max_full_attention": 512},
            "chart_encoder": {"grad_checkpointing": True},
        },
    },
    "rtx3060_12gb": {
        "training": {
            "batch_size": 2,
            "eval_batch_size": 1,
            "grad_accum_steps": 8,
            "num_workers": 4,
            "prefetch_factor": 2,
            "persistent_workers": True,
            "amp": "bf16",
            "gradient_checkpointing": True,
            "fused_optimizer": True,
            "save_every_steps": 500,
            "log_every": 10,
        },
        "data": {
            "max_seq_len": 4096,
            "cache_audio": True,
            "audio_workers": 4,
            "audio_device": "cpu",
            "dataset": {"use_cache": True, "memory_cache_size": 2},
        },
        "model": {
            "gradient_checkpointing": True,
            "audio_encoder": {"grad_checkpointing": True, "max_full_attention": 512},
            "chart_encoder": {"grad_checkpointing": True},
        },
    },
}


def _deep_merge(base: Mapping[str, Any], override: Mapping[str, Any]) -> dict:
    merged: dict[str, Any] = dict(base)
    for key, value in override.items():
        if isinstance(value, Mapping) and isinstance(merged.get(key), Mapping):
            merged[key] = _deep_merge(merged[key], value)
        else:
            merged[key] = value
    return merged


def _detect_rtx_profile() -> tuple[str, str]:
    if not torch.cuda.is_available():
        return "custom", "CUDA unavailable; using the YAML config as-is"
    try:
        name = torch.cuda.get_device_name(0)
        vram_gb = torch.cuda.get_device_properties(0).total_memory / (1024 ** 3)
    except Exception as exc:
        return "custom", f"CUDA device query failed ({exc!r})"
    if vram_gb <= 6.5:
        profile = "rtx3060_6gb"
    elif vram_gb <= 8.5:
        profile = "rtx3060_8gb"
    elif vram_gb <= 12.5:
        profile = "rtx3060_12gb"
    else:
        profile = "rtx3060_12gb"
    return profile, f"{name}, {vram_gb:.1f} GB VRAM"


def _resolve_profile(requested: str) -> tuple[str, str]:
    if requested == "auto":
        return _detect_rtx_profile()
    if requested == "custom":
        return "custom", "explicitly disabled"
    return requested, "explicitly selected"


def _apply_overrides(args: argparse.Namespace) -> dict:
    overrides: dict[str, Any] = {"training": {}, "data": {}, "project": {}}
    if args.batch_size is not None:
        overrides["training"]["batch_size"] = int(args.batch_size)
    if args.grad_accum_steps is not None:
        overrides["training"]["grad_accum_steps"] = int(args.grad_accum_steps)
    if args.num_workers is not None:
        overrides["training"]["num_workers"] = int(args.num_workers)
        overrides["data"]["audio_workers"] = int(args.num_workers)
    if args.amp is not None:
        overrides["training"]["amp"] = str(args.amp)
    if args.device is not None:
        overrides["project"]["device"] = str(args.device)
    if args.gradient_checkpointing is not None:
        overrides["training"]["gradient_checkpointing"] = bool(args.gradient_checkpointing)
    if args.seed is not None:
        overrides["project"]["seed"] = int(args.seed)
        overrides["training"]["seed"] = int(args.seed)
    if args.max_seq_len is not None:
        overrides["data"]["max_seq_len"] = int(args.max_seq_len)
    if args.log_every is not None:
        overrides["training"]["log_every"] = int(args.log_every)
    for key, value in (
        ("osu_dir", args.osu_dir),
        ("audio_dir", args.audio_dir),
        ("metadata_dir", args.metadata_dir),
        ("cache_dir", args.cache_dir),
        ("manifest", args.manifest),
    ):
        resolved = _resolve_cli_path(value)
        if resolved is not None:
            overrides["data"][key] = resolved
    if args.tokenizer:
        overrides["data"]["dataset"] = {
            **(overrides["data"].get("dataset") or {}),
            "tokenizer_path": _resolve_cli_path(args.tokenizer),
        }
    if args.output_dir:
        overrides["project"]["output_dir"] = _resolve_cli_path(args.output_dir)
    return overrides


def _load_config(args: argparse.Namespace) -> dict:
    config_path = Path(args.config).expanduser()
    if not config_path.is_absolute():
        config_path = Path.cwd() / config_path
    config_path = config_path.resolve()
    if not config_path.is_file():
        raise FileNotFoundError(f"config file not found: {config_path}")
    profile_name, profile_reason = _resolve_profile(str(getattr(args, "profile", "auto")))
    profile_overrides = _PROFILES.get(profile_name, {})
    cli_overrides = _apply_overrides(args)
    config = load_config(config_path, overrides=_deep_merge(profile_overrides, cli_overrides))
    config["_profile_name"] = profile_name
    config["_profile_reason"] = profile_reason
    if profile_name in _PROFILES:
        training = config.get("training", {}) or {}
        data = config.get("data", {}) or {}
        print(
            f"[profile] {profile_name} ({profile_reason}): "
            f"batch={training.get('batch_size')} "
            f"accum={training.get('grad_accum_steps')} "
            f"T={data.get('max_seq_len')} "
            f"workers={training.get('num_workers')} "
            f"amp={training.get('amp')}"
        )
    else:
        print(f"[profile] custom ({profile_reason}): using config values")
    project_root = Path(config.get("_project_root", PROJECT_ROOT))
    output_dir = Path(str(config["project"].get("output_dir", "runs")))
    if not output_dir.is_absolute():
        output_dir = project_root / output_dir
    config["project"]["output_dir"] = str(output_dir.resolve())
    return config


def _build_tokenizer(config: Mapping[str, Any], explicit_path: Optional[str]):
    data_cfg = config.get("data", {}) or {}
    dataset_cfg = data_cfg.get("dataset", {}) or {}
    critique_cfg = ((config.get("model", {}) or {}).get("heads", {}) or {}).get("critique", {}) or {}
    path = explicit_path or dataset_cfg.get("tokenizer_path")
    mode = str(critique_cfg.get("mode", "local")).lower()
    if path is None and mode.startswith("qwen"):
        path = critique_cfg.get("qwen_model_name")
    if path is None:
        return None
    try:
        from transformers import AutoTokenizer
    except Exception as exc:
        if mode.startswith("qwen"):
            raise RuntimeError(
                "Qwen mode requires the optional transformers package. "
                "Install requirements-optional or switch critique.mode to local."
            ) from exc
        warnings.warn(
            f"transformers is not available; Stage-3 LM samples will be empty ({exc!r})",
            RuntimeWarning,
            stacklevel=2,
        )
        return None
    try:
        tokenizer = AutoTokenizer.from_pretrained(str(path), trust_remote_code=True)
    except Exception as exc:
        if mode.startswith("qwen"):
            raise RuntimeError(f"could not load Qwen tokenizer from {path!r}: {exc!r}") from exc
        warnings.warn(f"could not load critique tokenizer {path!r}: {exc!r}", RuntimeWarning)
        return None
    return tokenizer


def _seed_everything(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def _make_loader(config: dict, split: str, stage: int, tokenizer, *,
                 batch_size: Optional[int] = None,
                 shuffle: Optional[bool] = None,
                 paired_negatives: Optional[bool] = None):
    return build_dataloader(
        config,
        split=split,
        stage=stage,
        batch_size=batch_size,
        shuffle=shuffle,
        num_workers=int((config.get("training", {}) or {}).get("num_workers", 0)),
        paired_negatives=paired_negatives,
        tokenizer=tokenizer,
    )


def _precache(config: dict, tokenizer) -> None:
    print("[precache] warming chart/audio feature cache for all splits")
    for split in ("train", "val", "test"):
        try:
            loader = _make_loader(config, split, 1, tokenizer, batch_size=1, shuffle=False)
        except Exception as exc:
            print(f"[precache] {split}: skipped ({exc})")
            continue
        total = len(loader)
        print(f"[precache] {split}: {len(loader.dataset)} charts, {total} batches")
        for index, _batch in enumerate(loader):
            if index == 0 or (index + 1) % 20 == 0 or index + 1 == total:
                print(f"[precache] {split}: {index + 1}/{total}")
    print("[precache] done")


def _save_json(path: Path, payload: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, ensure_ascii=False, indent=2, default=str), encoding="utf-8")


def _stage_plan(args: argparse.Namespace) -> list[int]:
    if args.stage == "all":
        if args.resume:
            raise ValueError("--stage all cannot be combined with --resume; resume one stage at a time")
        return [1, 2, 3]
    return [int(args.stage)]


def main(argv: Optional[list[str]] = None) -> int:
    args = _parser().parse_args(argv)
    config = _load_config(args)
    _seed_everything(int((config.get("project", {}) or {}).get("seed", 42)))
    stages = _stage_plan(args)
    tokenizer = _build_tokenizer(config, args.tokenizer)
    if tokenizer is not None:
        print(f"[tokenizer] {type(tokenizer).__name__} vocab={getattr(tokenizer, 'vocab_size', '?')}")
    elif 3 in stages:
        warnings.warn(
            "Stage 3 has no critique tokenizer; the LM loss will be skipped. "
            "Set data.dataset.tokenizer_path or --tokenizer, or use Qwen mode.",
            RuntimeWarning,
            stacklevel=2,
        )

    if args.precache_only:
        _precache(config, tokenizer)
        return 0

    device = args.device
    print("[config] model dims:", config["model"]["d_model"],
          "audio layers:", config["model"]["audio_encoder"]["n_layers"],
          "chart layers:", config["model"]["chart_encoder"]["n_layers"])
    model = build_model(config)
    parameter_count = sum(parameter.numel() for parameter in model.parameters())
    print(f"[model] trainable parameters: {parameter_count / 1e6:.2f}M")
    trainer = CriticFormerTrainer(model, config, tokenizer=tokenizer, device=device)
    print(
        f"[trainer] device={trainer.device} amp={trainer.amp_mode} "
        f"accum={trainer.grad_accum_steps} "
        f"fused_adamw={bool(getattr(trainer, 'fused_optimizer', False))}"
    )
    resume_stage = None
    if args.resume:
        checkpoint = trainer.load_checkpoint(Path(args.resume))
        resume_stage = int(checkpoint.get("stage", 0) or 0)
        if args.start_epoch is None:
            args.start_epoch = int(checkpoint.get("epoch", 0) or 0)
        if args.start_step is None:
            args.start_step = int(checkpoint.get("step", 0) or 0)
        print(f"[resume] loaded {args.resume} stage={checkpoint.get('stage')} "
              f"epoch={args.start_epoch} step={trainer.step}")
    if args.start_epoch is None:
        args.start_epoch = 0
    if args.start_step is None:
        args.start_step = 0

    output_dir = Path(config["project"]["output_dir"])
    output_dir.mkdir(parents=True, exist_ok=True)

    for plan_index, stage in enumerate(stages):
        train_loader = _make_loader(
            config, "train", stage, tokenizer,
            shuffle=True,
            paired_negatives=(stage == 2),
        )
        try:
            val_loader = _make_loader(
                config, "val", stage, tokenizer,
                shuffle=False,
                paired_negatives=False,
            )
        except Exception as exc:
            warnings.warn(f"validation split unavailable, training without eval: {exc}", RuntimeWarning)
            val_loader = None
        print(
            f"[stage {stage}] train batches={len(train_loader)} "
            f"charts={len(train_loader.dataset)} "
            f"val batches={(len(val_loader) if val_loader is not None else 0)}"
        )
        start_epoch = int(args.start_epoch) if (args.resume and plan_index == 0) else 0
        start_step = int(args.start_step) if (args.resume and plan_index == 0) else 0
        # A checkpoint may come from the previous stage.  Its epoch/step live in
        # that stage's schedule, so reset stage-local counters when entering a
        # new stage while still loading the previous stage's weights.
        if args.resume and plan_index == 0 and resume_stage is not None and resume_stage != stage:
            start_epoch = 0
            start_step = 0
            args.start_epoch = 0
            args.start_step = 0
            trainer._step = 0
            trainer._epoch = 0
            print(f"[resume] cross-stage {resume_stage}->{stage}: reset stage epoch/step to 0")
        stage_total_epochs = (
            int(args.epochs)
            if args.epochs is not None
            else int(trainer.stage_cfgs[stage].get("epochs", 1))
        )
        stage_total_epochs = max(1, stage_total_epochs)
        epochs_this_run = stage_total_epochs
        if args.resume and plan_index == 0:
            epochs_this_run = max(1, stage_total_epochs - start_epoch)
        try:
            result = trainer.train_stage(
                stage,
                train_loader,
                val_loader=val_loader,
                epochs=epochs_this_run,
                start_epoch=start_epoch,
                start_step=start_step,
            )
        except TrainingPaused:
            paused_path = output_dir / f"stage{stage}_paused.pt"
            trainer.save_checkpoint(paused_path, stage=stage, step=trainer.step)
            if trainer.pause_file is not None and trainer.pause_file.exists():
                trainer.pause_file.unlink()
            print(f"[pause] checkpoint written to {paused_path}")
            print(
                f"[pause] resume with: python train.py --stage {stage} "
                f"--resume {paused_path} --start-epoch {trainer._epoch} "
                f"--start-step {trainer.step}"
            )
            return PAUSE_EXIT_CODE
        except KeyboardInterrupt:
            interrupt_path = output_dir / f"stage{stage}_interrupt.pt"
            trainer.save_checkpoint(interrupt_path, stage=stage, step=trainer.step)
            print(f"[interrupt] checkpoint written to {interrupt_path}")
            raise
        except torch.cuda.OutOfMemoryError as exc:
            raise RuntimeError(
                "CUDA out of memory. For RTX 3060: keep batch-size=1, lower "
                "--max-seq-len (e.g. 1536), raise --grad-accum-steps, keep "
                "--gradient-checkpointing enabled, and close other GPU applications."
            ) from exc
        final_path = output_dir / f"stage{stage}_final.pt"
        history = result.get("history") or []
        final_epoch = int(history[-1]["epoch"]) if history else start_epoch
        trainer.save_checkpoint(final_path, stage=stage, epoch=final_epoch, step=trainer.step)
        _save_json(output_dir / f"stage{stage}_history.json", result)
        print(f"[stage {stage}] done: loss={result.get('loss')} steps={result.get('steps')}")
        print(f"[stage {stage}] checkpoint: {final_path}")
        print(json.dumps(result.get("metrics", {}), ensure_ascii=False, indent=2))
    print("[done] all requested stages completed")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
