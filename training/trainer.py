"""Three-stage trainer for OsuMania4K-CriticFormer (CONTRACTS.md section 11).

The trainer owns every supervised objective (the model only forwards):

* Stage 1 -- InfoNCE over bar-level audio/chart embeddings + FocalSpanMCM on
  span-corrupted chart states (original states as targets) + VPC
  reconstruction/KL from the prior/posterior logits.
* Stage 2 -- AccentHierarchy ranking of the accent head, SimPO preference
  between the positive chart and its paired domain negative, and gate
  regularisation on the positive branch.
* Stage 3 -- heteroscedastic score regression, binary focal anomaly
  detection and label-smoothed LM cross entropy on decode_critique logits.

Optimisation: AdamW(betas=(0.9, 0.98), weight_decay=0.05), 5% linear warmup
then cosine decay to min_lr_ratio, optional native AMP (bf16, or fp16 with a
GradScaler), gradient accumulation, gradient clipping and hard finite checks
(non-finite losses / non-finite non-AMP gradients raise RuntimeError).
"""

from __future__ import annotations

import contextlib
import json
import math
import time
import warnings
from pathlib import Path
from typing import Any, Dict, List, Mapping, Optional, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F

from training.continuity import CrossModalContinuityLoss
from training.losses import (
    AccentHierarchyLoss,
    BinaryFocalLoss,
    FocalSpanMCMLoss,
    GateRegularizationLoss,
    HeteroscedasticScoreLoss,
    InfoNCELoss,
    LabelSmoothingCrossEntropy,
    SimPOLoss,
    VPCReconstructionLoss,
    generate_span_mask,
)

STAGES: Tuple[int, ...] = (1, 2, 3)


class TrainingPaused(RuntimeError):
    """Raised after a pause flag is seen at an optimizer-step boundary."""


PAUSE_EXIT_CODE = 42

# Per-stage loss module defaults (mirrors configs/default_config.yaml).  Any
# value present in training.stages.stageN overrides the value below.
_STAGE_DEFAULTS: Dict[int, Dict[str, Any]] = {
    1: {
        "epochs": 10,
        "weight_infonce": 1.0,
        "weight_span_mcm": 1.0,
        "weight_vpc": 0.1,
        "weight_continuity": 0.05,
        "span_mask_ratio": 0.15,
        "poisson_lambda": 6.0,
        "focal_gamma": 2.0,
        "focal_class_alpha": (0.1, 1.0, 1.2, 0.5, 1.2),
        "temperature_init": 0.07,
    },
    2: {
        "epochs": 4,
        "weight_accent": 1.0,
        "weight_simpo": 1.0,
        "weight_gate": 1.0,
        "weight_continuity": 0.05,
        "accent_margin": 0.25,
        "beta_pref": 2.0,
        "gamma_margin": 1.0,
        "onset_high": 0.65,
        "onset_low": 0.20,
    },
    3: {
        "epochs": 6,
        "weight_score": 1.0,
        "weight_anomaly": 1.0,
        "weight_lm": 1.0,
        "weight_continuity": 0.02,
        "huber_delta": 0.5,
        "label_smoothing": 0.1,
        "anomaly_focal_alpha": 0.75,
        "anomaly_focal_gamma": 2.0,
    },
}

_TRAIN_DEFAULTS: Dict[str, Any] = {
    "batch_size": 2,
    "grad_accum_steps": 8,
    "lr": 2.0e-4,
    "weight_decay": 0.05,
    "betas": (0.9, 0.98),
    "eps": 1.0e-8,
    "warmup_ratio": 0.05,
    "min_lr_ratio": 0.02,
    "amp": "bf16",
    "gradient_checkpointing": True,
    "max_grad_norm": 1.0,
    "log_every": 10,
    "save_every_steps": 0,
    "seed": 42,
}

__all__ = ["CriticFormerTrainer", "LinearWarmupCosine"]


class LinearWarmupCosine:
    """Linear warmup followed by cosine decay to min_lr_ratio * base_lr.

    The schedule is rebuilt at the beginning of every train_stage call so
    each stage gets its own 5% warmup.  Step 0 is the initial learning rate;
    step k is the rate used for the k-th optimizer update::

        warmup:  lr = base * min(1, (k + 1) / warmup_steps)
        cosine:  lr = base * (min_ratio + (1 - min_ratio)
                              * 0.5 * (1 + cos(pi * progress)))
    """

    def __init__(self, optimizer: torch.optim.Optimizer, warmup_steps: int = 0,
                 total_steps: Optional[int] = None,
                 min_lr_ratio: float = 0.02) -> None:
        self.optimizer = optimizer
        self.base_lrs: List[float] = [float(group["lr"]) for group in optimizer.param_groups]
        self.warmup_steps = max(0, int(warmup_steps))
        self.total_steps = max(1, int(total_steps)) if total_steps is not None else None
        self.min_lr_ratio = float(min_lr_ratio)
        self.last_epoch = -1
        self.step()

    def _factor(self, step: int) -> float:
        if self.warmup_steps > 0 and step < self.warmup_steps:
            return max(0.0, (step + 1) / float(self.warmup_steps))
        if self.total_steps is None:
            return 1.0
        span = max(1, self.total_steps - self.warmup_steps)
        progress = min(max((step - self.warmup_steps) / float(span), 0.0), 1.0)
        cosine = 0.5 * (1.0 + math.cos(math.pi * progress))
        return self.min_lr_ratio + (1.0 - self.min_lr_ratio) * cosine

    def _apply(self) -> None:
        factor = self._factor(self.last_epoch)
        for group, base_lr in zip(self.optimizer.param_groups, self.base_lrs):
            group["lr"] = base_lr * factor

    def step(self) -> List[float]:
        self.last_epoch += 1
        self._apply()
        return self.get_last_lr()

    def get_last_lr(self) -> List[float]:
        return [float(group["lr"]) for group in self.optimizer.param_groups]

    def state_dict(self) -> Dict[str, Any]:
        return {
            "base_lrs": list(self.base_lrs),
            "warmup_steps": self.warmup_steps,
            "total_steps": self.total_steps,
            "min_lr_ratio": self.min_lr_ratio,
            "last_epoch": self.last_epoch,
        }

    def load_state_dict(self, state: Mapping[str, Any]) -> None:
        self.base_lrs = [float(x) for x in state.get("base_lrs", self.base_lrs)]
        self.warmup_steps = int(state.get("warmup_steps", self.warmup_steps))
        total = state.get("total_steps", self.total_steps)
        self.total_steps = None if total is None else max(1, int(total))
        self.min_lr_ratio = float(state.get("min_lr_ratio", self.min_lr_ratio))
        self.last_epoch = int(state.get("last_epoch", self.last_epoch))
        self._apply()


class CriticFormerTrainer:
    """Stage-aware trainer for OsuMania4KCriticFormer.

    Parameters
    ----------
    model:
        Any module following the contract forward signature
        forward(batch, stage, span_mask, vpc_targets, decode_critique).
    config:
        Full project config (with a training section) or the training
        section alone.  All keys have safe defaults.
    train_dataset:
        Optional dataset kept for reference / sampler construction.
    tokenizer:
        Optional tokenizer used by predict() for critique generation.
    device:
        Explicit device override; otherwise project.device (auto -> cuda).
    """

    def __init__(self, model: nn.Module, config: Mapping[str, Any],
                 train_dataset: Any = None, tokenizer: Any = None,
                 device: Optional[Any] = None) -> None:
        if not isinstance(model, nn.Module):
            raise TypeError("CriticFormerTrainer expects an nn.Module model")
        self.model = model
        self.train_dataset = train_dataset
        self.tokenizer = tokenizer
        self.config: Dict[str, Any] = dict(config) if isinstance(config, Mapping) else {}

        self._split_config()
        self._device = self._resolve_device(device)
        self.model.to(self._device)

        # --- optimisation hyper-parameters --------------------------------
        def cfg_get(key: str, default: Any) -> Any:
            value = self.train_cfg.get(key, _TRAIN_DEFAULTS.get(key, default))
            return default if value is None else value

        self.grad_accum_steps = max(1, int(cfg_get("grad_accum_steps", 8)))
        self.max_grad_norm = float(cfg_get("max_grad_norm", 1.0))
        self.warmup_ratio = float(cfg_get("warmup_ratio", 0.05))
        self.min_lr_ratio = float(cfg_get("min_lr_ratio", 0.02))
        self.lr = float(cfg_get("lr", 2.0e-4))
        self.weight_decay = float(cfg_get("weight_decay", 0.05))
        betas = cfg_get("betas", (0.9, 0.98))
        self.betas = (float(betas[0]), float(betas[1]))
        self.eps = float(cfg_get("eps", 1.0e-8))
        self.log_every = int(cfg_get("log_every", 10))
        self.save_every_steps = int(cfg_get("save_every_steps", 0))
        self.seed = int(cfg_get("seed", 42))
        self.verbose = bool(self.train_cfg.get("verbose", True))
        inference_cfg = self.train_cfg.get("inference", {}) or {}
        self.confidence_z = float(inference_cfg.get("confidence_z", 1.96))

        self.stage_cfgs: Dict[int, Dict[str, Any]] = {
            stage: self._stage_cfg(stage) for stage in STAGES
        }

        # --- AMP ----------------------------------------------------------
        self.amp_enabled = False
        self.amp_dtype: Optional[torch.dtype] = None
        self.amp_mode = "off"
        self._scaler = None
        self._setup_amp()
        self._setup_device_performance()

        # --- gradient checkpointing hook ----------------------------------
        self.gradient_checkpointing = bool(cfg_get(
            "gradient_checkpointing",
            self.model_cfg.get("gradient_checkpointing", True)))
        self._gradient_checkpointing_enabled = False
        if self.gradient_checkpointing:
            self._enable_gradient_checkpointing()

        # --- losses -------------------------------------------------------
        self._build_losses()

        # --- optional Qwen/LoRA backend (mode B) --------------------------
        # In local mode this is a no-op.  In Qwen mode it loads the base model
        # and registers its trainable LoRA parameters before AdamW is built.
        self._critique_backend_parameters: List[nn.Parameter] = []
        prepare_backend = getattr(self.model, "prepare_critique_backend", None)
        if callable(prepare_backend):
            try:
                prepared = prepare_backend()
            except ImportError as exc:
                raise RuntimeError(
                    "model.heads.critique.mode='qwen2.5' requires the optional "
                    "transformers / peft / accelerate packages and model weights: "
                    f"{exc}"
                ) from exc
            if prepared:
                self._critique_backend_parameters = list(prepared)
                for parameter in self._critique_backend_parameters:
                    parameter.to(self._device)

        # --- optimiser / scheduler ---------------------------------------
        params: List[nn.Parameter] = []
        seen: set = set()

        def add(params_iter):
            for param in params_iter:
                if not param.requires_grad or id(param) in seen:
                    continue
                seen.add(id(param))
                params.append(param)

        add(self.model.parameters())
        add(self._critique_backend_parameters)
        for module in self._loss_modules():
            add(module.parameters())
        if not params:
            raise RuntimeError("CriticFormerTrainer found no trainable parameters")
        self.fused_optimizer = bool(cfg_get("fused_optimizer", True)) and self._device.type == "cuda"
        optimizer_kwargs = dict(
            params=params,
            lr=self.lr,
            betas=self.betas,
            eps=self.eps,
            weight_decay=self.weight_decay,
        )
        if self.fused_optimizer:
            try:
                self._optimizer = torch.optim.AdamW(fused=True, **optimizer_kwargs)
            except (RuntimeError, TypeError, ValueError) as exc:
                warnings.warn(
                    f"fused AdamW is unavailable on this CUDA build ({exc!r}); "
                    "falling back to the standard foreach implementation",
                    RuntimeWarning,
                    stacklevel=2,
                )
                self.fused_optimizer = False
                self._optimizer = torch.optim.AdamW(**optimizer_kwargs)
        else:
            self._optimizer = torch.optim.AdamW(**optimizer_kwargs)
        self._scheduler = LinearWarmupCosine(
            self._optimizer, warmup_steps=0, total_steps=None,
            min_lr_ratio=self.min_lr_ratio)

        # --- bookkeeping --------------------------------------------------
        self._step = 0
        self._epoch = 0
        self._accum_counter = 0
        self._skipped_optim_steps = 0
        self._last_grad_norm = 0.0
        self._last_clipped_grad_norm = 0.0
        self._last_clip_coef = 1.0
        self._span_generator = torch.Generator(device="cpu")
        self._span_generator.manual_seed(self.seed)
        self._last_batch_metrics: Dict[str, float] = {}

    # ------------------------------------------------------------------
    # config helpers
    # ------------------------------------------------------------------
    def _split_config(self) -> None:
        config = self.config
        if isinstance(config.get("training"), Mapping):
            self.train_cfg: Dict[str, Any] = dict(config["training"])
            self.model_cfg: Dict[str, Any] = dict(config.get("model", {}) or {})
            self.project_cfg: Dict[str, Any] = dict(config.get("project", {}) or {})
        else:  # flat training-section mapping
            self.train_cfg = dict(config)
            self.model_cfg = {}
            self.project_cfg = {}
        self.output_dir = Path(str(self.project_cfg.get("output_dir", "runs")))
        pause_value = self.train_cfg.get("pause_file", "PAUSE")
        self.pause_file: Optional[Path] = None
        if pause_value:
            self.pause_file = Path(str(pause_value))
            if not self.pause_file.is_absolute():
                self.pause_file = self.output_dir / self.pause_file
        progress_value = self.train_cfg.get("progress_file", "progress.json")
        self.progress_file: Optional[Path] = None
        if progress_value:
            self.progress_file = Path(str(progress_value))
            if not self.progress_file.is_absolute():
                self.progress_file = self.output_dir / self.progress_file
        self._stage_started_at = 0.0
        self._stage_start_step = 0
        self._last_logged_step = -1

    def _stage_cfg(self, stage: int) -> Dict[str, Any]:
        cfg = dict(_STAGE_DEFAULTS[stage])
        stages = self.train_cfg.get("stages", {}) or {}
        overrides = stages.get(f"stage{stage}", {}) or {}
        if isinstance(overrides, Mapping):
            cfg.update(overrides)
        return cfg

    def _resolve_device(self, device: Optional[Any]) -> torch.device:
        if device is not None:
            return torch.device(device)
        candidate = self.train_cfg.get("device") or self.project_cfg.get("device", "auto")
        if isinstance(candidate, torch.device):
            return candidate
        if candidate is not None and str(candidate).strip().lower() not in ("", "auto"):
            return torch.device(candidate)
        if torch.cuda.is_available():
            return torch.device("cuda")
        return torch.device("cpu")

    def _setup_device_performance(self) -> None:
        """Enable Ampere/RTX-friendly kernels where they are safe.

        TF32 is used only for residual float32 matmuls; autocast bf16 handles
        the transformer cores.  cuDNN benchmark helps the fixed-shape
        depthwise-conv front-end on a 3060, and is disabled only if requested.
        """
        if self._device.type != "cuda":
            return
        if bool(self.train_cfg.get("tf32", True)):
            torch.backends.cuda.matmul.allow_tf32 = True
            torch.backends.cudnn.allow_tf32 = True
            try:
                torch.set_float32_matmul_precision("high")
            except (RuntimeError, AttributeError) as exc:
                warnings.warn(f"could not set float32 matmul precision: {exc!r}", RuntimeWarning)
        if bool(self.train_cfg.get("cudnn_benchmark", True)):
            torch.backends.cudnn.benchmark = True

    # ------------------------------------------------------------------
    # AMP helpers
    # ------------------------------------------------------------------
    def _setup_amp(self) -> None:
        mode = str(self.train_cfg.get("amp", "off")).strip().lower()
        self.amp_mode = mode
        if mode in ("", "off", "none", "false", "disabled", "0"):
            return
        if mode in ("bf16", "bfloat16"):
            dtype = torch.bfloat16
        elif mode in ("fp16", "float16", "half"):
            dtype = torch.float16
        else:
            raise ValueError(f"Unsupported training.amp value: {mode!r}")
        if self._device.type != "cuda":
            # AMP kernels (and the fp16 GradScaler) are CUDA-only; CPU runs fp32.
            return
        if dtype == torch.bfloat16 and not torch.cuda.is_bf16_supported():
            dtype = torch.float16
        if dtype == torch.float16:
            try:
                self._scaler = torch.amp.GradScaler("cuda", enabled=True)
            except (TypeError, RuntimeError):
                self._scaler = torch.cuda.amp.GradScaler(enabled=True)
        self.amp_dtype = dtype
        self.amp_enabled = True

    @contextlib.contextmanager
    def _autocast(self):
        if self.amp_enabled and self.amp_dtype is not None:
            with torch.amp.autocast(device_type="cuda", dtype=self.amp_dtype):
                yield
        else:
            yield

    def _enable_gradient_checkpointing(self) -> None:
        hook = getattr(self.model, "gradient_checkpointing_enable", None)
        if callable(hook):
            hook()
            self._gradient_checkpointing_enabled = True

    def _disable_gradient_checkpointing(self) -> None:
        hook = getattr(self.model, "gradient_checkpointing_disable", None)
        if callable(hook):
            hook()
        self._gradient_checkpointing_enabled = False

    # ------------------------------------------------------------------
    # losses
    # ------------------------------------------------------------------
    def _build_losses(self) -> None:
        stage1 = self.stage_cfgs[1]
        stage2 = self.stage_cfgs[2]
        stage3 = self.stage_cfgs[3]
        vpc_cfg = self.model_cfg.get("vpc", {}) or {}
        self.infonce = InfoNCELoss(
            temperature_init=float(stage1.get("temperature_init", 0.07)),
            learnable=True)
        d_model = int(self.model_cfg.get("d_model", 0) or 0)
        proj_dim = int(stage1.get("infonce_proj_dim", 256))
        if d_model > 0:
            self.infonce_audio_proj = nn.Sequential(
                nn.LayerNorm(d_model), nn.Linear(d_model, proj_dim),
                nn.GELU(), nn.Linear(proj_dim, proj_dim))
            self.infonce_chart_proj = nn.Sequential(
                nn.LayerNorm(d_model), nn.Linear(d_model, proj_dim),
                nn.GELU(), nn.Linear(proj_dim, proj_dim))
            self.infonce_audio_pool = nn.Sequential(
                nn.Linear(d_model, max(32, d_model // 2)), nn.Tanh(),
                nn.Linear(max(32, d_model // 2), 1))
            self.infonce_chart_pool = nn.Sequential(
                nn.Linear(d_model, max(32, d_model // 2)), nn.Tanh(),
                nn.Linear(max(32, d_model // 2), 1))
        else:
            self.infonce_audio_proj = None
            self.infonce_chart_proj = None
            self.infonce_audio_pool = None
            self.infonce_chart_pool = None
        self.infonce_queue_size = max(0, int(stage1.get("infonce_queue_size", 2048)))
        self.infonce_queue_weight = float(stage1.get("infonce_queue_weight", 0.3))
        self._queue_audio = None
        self._queue_chart = None
        self.vpc_margin = float(stage1.get("vpc_margin", 0.02))
        self.vpc_margin_weight = float(stage1.get("vpc_margin_weight", 0.5))
        self.stage1_curriculum = list(stage1.get("curriculum", []) or [])
        self.span_mcm = FocalSpanMCMLoss(
            gamma=float(stage1.get("focal_gamma", 2.0)),
            class_alpha=tuple(stage1.get("focal_class_alpha",
                                         (0.1, 1.0, 1.2, 0.5, 1.2))))
        self.vpc_recon = VPCReconstructionLoss(
            kl_weight=float(vpc_cfg.get("kl_weight", 0.1)))
        self.audio_aux_weight = float(stage1.get("weight_audio_only", 0.2))
        self.accent = AccentHierarchyLoss(
            margin=float(stage2.get("accent_margin", 0.25)),
            onset_high=float(stage2.get("onset_high", 0.65)),
            onset_low=float(stage2.get("onset_low", 0.20)))
        self.simpo = SimPOLoss(
            beta=float(stage2.get("beta_pref", 2.0)),
            margin=float(stage2.get("gamma_margin", 1.0)))
        self.gate_reg = GateRegularizationLoss(onset_threshold=0.5, sparsity=0.01)
        self.score_loss = HeteroscedasticScoreLoss(
            delta=float(stage3.get("huber_delta", 0.5)))
        self.anomaly_loss = BinaryFocalLoss(
            alpha=float(stage3.get("anomaly_focal_alpha", 0.75)),
            gamma=float(stage3.get("anomaly_focal_gamma", 2.0)))
        self.lm_loss = LabelSmoothingCrossEntropy(
            smoothing=float(stage3.get("label_smoothing", 0.1)),
            ignore_index=-100)
        continuity_cfg = self.train_cfg.get("continuity", {}) or {}
        self.continuity = CrossModalContinuityLoss(
            window=int(continuity_cfg.get("window", 96)),
            pairs_per_token=int(continuity_cfg.get("pairs_per_token", 8)),
            min_offset=int(continuity_cfg.get("min_offset", 2)),
            audio_margin=float(continuity_cfg.get("audio_margin", 0.35)),
            variance_weight=float(continuity_cfg.get("variance_weight", 0.05)),
            negative_weight=float(continuity_cfg.get("negative_weight", 0.5)),
            same_bar=bool(continuity_cfg.get("same_bar", True)),
            d_model=int(self.model_cfg.get("d_model", 0)),
            projection_dim=int(continuity_cfg.get("projection_dim", 256)),
            projection_dropout=float(continuity_cfg.get("projection_dropout", 0.1)),
            frame_contrastive_weight=float(continuity_cfg.get("frame_contrastive_weight", 0.0)),
            frame_samples=int(continuity_cfg.get("frame_samples", 256)),
            frame_temperature=float(continuity_cfg.get("frame_temperature", 0.07)),
        )
        for module in self._loss_modules():
            module.to(self._device)

    def _loss_modules(self) -> List[nn.Module]:
        modules = [
            self.infonce, self.span_mcm, self.vpc_recon, self.accent,
            self.simpo, self.gate_reg, self.score_loss, self.anomaly_loss,
            self.lm_loss, self.continuity,
        ]
        for name in ("infonce_audio_proj", "infonce_chart_proj",
                     "infonce_audio_pool", "infonce_chart_pool"):
            module = getattr(self, name, None)
            if isinstance(module, nn.Module):
                modules.append(module)
        return modules

    # ------------------------------------------------------------------
    # public properties (CONTRACTS.md section 11)
    # ------------------------------------------------------------------
    @property
    def optimizer(self) -> torch.optim.Optimizer:
        return self._optimizer

    @property
    def scheduler(self) -> LinearWarmupCosine:
        return self._scheduler

    @property
    def device(self) -> torch.device:
        return self._device

    @property
    def step(self) -> int:
        return self._step

    @property
    def scaler(self):
        return self._scaler

    @property
    def accumulation_steps(self) -> int:
        return self.grad_accum_steps

    # ------------------------------------------------------------------
    # small utilities
    # ------------------------------------------------------------------
    @staticmethod
    def _to_float(value: Any) -> float:
        if isinstance(value, torch.Tensor):
            if value.numel() == 0:
                return 0.0
            return float(value.detach().float().mean().cpu().item())
        try:
            return float(value)
        except (TypeError, ValueError):
            return 0.0

    @staticmethod
    def _validate_stage(stage: int) -> None:
        if int(stage) not in STAGES:
            raise ValueError(f"stage must be one of {STAGES}, got {stage!r}")

    def _to_device(self, value: Any) -> Any:
        if isinstance(value, torch.Tensor):
            if value.device == self._device:
                return value
            return value.to(self._device)
        if isinstance(value, Mapping):
            return {key: self._to_device(item) for key, item in value.items()}
        if isinstance(value, list):
            return [self._to_device(item) for item in value]
        if isinstance(value, tuple):
            return tuple(self._to_device(item) for item in value)
        return value

    def _attention_mask(self, batch: Mapping[str, Any],
                        states: Optional[torch.Tensor] = None) -> torch.Tensor:
        mask = batch.get("attention_mask")
        if isinstance(mask, torch.Tensor):
            return mask.bool()
        if isinstance(states, torch.Tensor):
            return torch.ones(states.shape[:2], dtype=torch.bool, device=self._device)
        raise KeyError("batch is missing attention_mask and has no states fallback")

    def _graph_zero(self, *refs: Any) -> torch.Tensor:
        for ref in refs:
            if isinstance(ref, torch.Tensor):
                return ref.sum() * 0.0
        for param in self.model.parameters():
            return param.sum() * 0.0
        return torch.zeros((), dtype=torch.float32, device=self._device)

    def _output_zero(self, out: Mapping[str, Any]) -> torch.Tensor:
        for key in ("fused_features", "chart_features", "states_logits",
                    "scores", "gate_scalar", "prior_logits"):
            value = out.get(key) if isinstance(out, Mapping) else None
            if isinstance(value, torch.Tensor):
                return value.sum() * 0.0
        return self._graph_zero()

    def _assert_finite(self, value: Any, context: str) -> None:
        if not isinstance(value, torch.Tensor):
            raise TypeError(f"{context} loss must be a tensor, got {type(value)!r}")
        if not bool(torch.isfinite(value.detach()).all()):
            raise RuntimeError(
                f"Non-finite {context} loss encountered: {value.detach().item()!r}")

    def _forward(self, batch: Mapping[str, Any], stage: int,
                 span_mask: Optional[torch.Tensor] = None,
                 vpc_targets: Optional[torch.Tensor] = None,
                 decode_critique: bool = False) -> Mapping[str, Any]:
        with self._autocast():
            out = self.model(batch, stage=int(stage), span_mask=span_mask,
                             vpc_targets=vpc_targets,
                             decode_critique=bool(decode_critique))
        if not isinstance(out, Mapping):
            raise TypeError(
                "model.forward must return a mapping of tensors, got "
                f"{type(out)!r}")
        return out


    # ------------------------------------------------------------------
    # stage loss composition (the model never computes supervised losses)
    # ------------------------------------------------------------------
    def compute_stage_loss(self, stage: int, batch: Mapping[str, Any]) -> Dict[str, Any]:
        """Build the supervised total loss for one training stage.

        Returns {"loss": scalar tensor, "metrics": dict[str, float]}.  Stage 1
        uses InfoNCE + FocalSpanMCM + VPC, stage 2 uses Accent + SimPO + gate
        regularisation, stage 3 uses heteroscedastic score + anomaly focal +
        label-smoothed LM cross entropy.  Non-finite totals raise RuntimeError.
        """
        self._validate_stage(stage)
        if not isinstance(batch, Mapping):
            raise TypeError("compute_stage_loss expects a batch mapping")
        batch = self._to_device(batch)
        stage = int(stage)
        if stage == 1:
            result = self._stage1_loss(batch)
        elif stage == 2:
            result = self._stage2_loss(batch)
        else:
            result = self._stage3_loss(batch)
        loss = result["loss"]
        self._assert_finite(loss, f"stage{stage}")
        metrics = dict(result.get("metrics", {}))
        metrics["loss_total"] = self._to_float(loss)
        self._last_batch_metrics = metrics
        return {"loss": loss, "metrics": metrics}

    # -- stage 1: contrastive + span-MCM + VPC -------------------------
    def _stage1_loss(self, batch: Mapping[str, Any]) -> Dict[str, Any]:
        cfg = self.stage_cfgs[1]
        states = batch.get("states")
        if not isinstance(states, torch.Tensor):
            raise KeyError("stage 1 batch is missing required key 'states'")
        attention = self._attention_mask(batch, states)
        span_mask = generate_span_mask(
            states, attention,
            ratio=float(cfg.get("span_mask_ratio", 0.15)),
            poisson_lambda=float(cfg.get("poisson_lambda", 6.0)),
            generator=self._span_generator)
        # Span-corrupted model input, original states kept for every target.
        corrupted = dict(batch)
        corrupted["states"] = states.masked_fill(span_mask.unsqueeze(-1), 0)
        out = self._forward(corrupted, stage=1, span_mask=span_mask,
                            vpc_targets=states)

        infonce = self._infonce_loss(out, batch)
        states_logits = out.get("states_logits")
        if isinstance(states_logits, torch.Tensor):
            span_mcm = self.span_mcm(states_logits, states,
                                     span_mask & attention)
        else:
            span_mcm = self._output_zero(out)
        vpc_loss, vpc_metrics = self._vpc_loss(out, states, attention)
        continuity_loss = self._continuity_loss(out, batch)

        w_inf = float(cfg.get("weight_infonce", 1.0))
        w_span = float(cfg.get("weight_span_mcm", 1.0))
        w_vpc = float(cfg.get("weight_vpc", 0.1))
        w_cont = float(cfg.get("weight_continuity", 0.05))
        phase = self._curriculum_phase()
        if phase is not None:
            w_vpc = float(phase.get("weight_vpc", w_vpc))
            w_cont = float(phase.get("weight_continuity", w_cont))
        total = w_inf * infonce + w_span * span_mcm + w_vpc * vpc_loss + w_cont * continuity_loss

        n_valid = int(attention.sum().item())
        n_masked = int((span_mask & attention).sum().item())
        metrics = {
            "loss_infonce": self._to_float(infonce),
            "loss_span_mcm": self._to_float(span_mcm),
            "loss_vpc": self._to_float(vpc_loss),
            "loss_continuity": self._to_float(continuity_loss),
            "infonce_temperature": self._to_float(self.infonce.temperature),
            "span_mask_fraction": (n_masked / n_valid) if n_valid > 0 else 0.0,
        }
        metrics.update(vpc_metrics)
        return {"loss": total, "metrics": metrics}

    def _attention_pool(self, tokens: torch.Tensor, mask: torch.Tensor,
                        module: Optional[nn.Module]) -> torch.Tensor:
        if not isinstance(module, nn.Module):
            valid = mask.to(dtype=tokens.dtype).unsqueeze(-1)
            return (tokens * valid).sum(dim=1) / valid.sum(dim=1).clamp_min(1.0)
        scores = module(tokens).squeeze(-1)
        scores = scores.masked_fill(~mask.bool(), -1.0e4)
        weights = torch.softmax(scores, dim=1)
        return (tokens * weights.unsqueeze(-1)).sum(dim=1)

    def _curriculum_phase(self) -> Optional[Mapping[str, Any]]:
        phases = getattr(self, "stage1_curriculum", None)
        if not phases:
            return None
        epoch = int(getattr(self, "_epoch", 0))
        cursor = 0
        for phase in phases:
            if not isinstance(phase, Mapping):
                continue
            epochs = max(1, int(phase.get("epochs", 1)))
            if cursor <= epoch < cursor + epochs:
                return phase
            cursor += epochs
        return None

    @staticmethod
    def _audio_rows(batch: Mapping[str, Any], ref: torch.Tensor) -> torch.Tensor:
        missing = batch.get("audio_missing")
        if isinstance(missing, torch.Tensor):
            if missing.shape != (ref.shape[0],):
                raise ValueError("audio_missing must have shape [B]")
            return ~missing.to(device=ref.device, dtype=torch.bool)
        return torch.ones(ref.shape[0], dtype=torch.bool, device=ref.device)

    def _infonce_loss(self, out: Mapping[str, Any],
                      batch: Optional[Mapping[str, Any]] = None) -> torch.Tensor:
        audio = out.get("bar_audio_emb")
        chart = out.get("bar_chart_emb")
        if not isinstance(audio, torch.Tensor) or not isinstance(chart, torch.Tensor):
            return self._output_zero(out)
        if audio.dim() != 3 or chart.dim() != 3:
            return self._output_zero(out)
        bar_mask = out.get("bar_mask")
        if not isinstance(bar_mask, torch.Tensor) or \
                tuple(bar_mask.shape) != tuple(audio.shape[:2]):
            bar_mask = torch.ones(audio.shape[:2], dtype=torch.bool, device=audio.device)
        bar_mask = bar_mask.bool()
        valid = bar_mask & torch.isfinite(audio).all(dim=-1) & torch.isfinite(chart).all(dim=-1)
        valid = valid & self._audio_rows(batch or {}, audio)[:, None]
        if not valid.any():
            return audio[valid].sum() + chart[valid].sum()
        audio_sel = audio[valid]
        chart_sel = chart[valid]
        if isinstance(self.infonce_audio_proj, nn.Module):
            audio_sel = self.infonce_audio_proj(audio_sel.float())
        if isinstance(self.infonce_chart_proj, nn.Module):
            chart_sel = self.infonce_chart_proj(chart_sel.float())
        loss = self.infonce(audio_sel.float(), chart_sel.float())

        rows = valid.any(dim=1)
        pool_mask = valid[rows]
        audio_clean = audio[rows].masked_fill(~pool_mask[..., None], 0)
        chart_clean = chart[rows].masked_fill(~pool_mask[..., None], 0)
        audio_song = self._attention_pool(audio_clean.float(), pool_mask, self.infonce_audio_pool)
        chart_song = self._attention_pool(chart_clean.float(), pool_mask, self.infonce_chart_pool)
        loss = loss + 0.5 * self.infonce(audio_song.float(), chart_song.float())

        # Hard-negative memory queue.  Queue tensors are updated with detached
        # current-song embeddings only during optimization.
        if not self.model.training or not torch.is_grad_enabled() or self.infonce_queue_size <= 0:
            return loss
        if self._queue_audio is None or self._queue_chart is None:
            self._queue_audio = audio_song.detach()[-self.infonce_queue_size:]
            self._queue_chart = chart_song.detach()[-self.infonce_queue_size:]
        else:
            queue_audio = self._queue_audio
            queue_chart = self._queue_chart
            all_audio = torch.cat((audio_song, queue_audio), dim=0)
            all_chart = torch.cat((chart_song, queue_chart), dim=0)
            a = F.normalize(audio_song.float(), dim=-1, eps=1e-6)
            c = F.normalize(all_chart.float(), dim=-1, eps=1e-6)
            logits = (a @ c.t()) / self.infonce.temperature
            labels = torch.arange(audio_song.shape[0], device=logits.device)
            queue_loss = F.cross_entropy(logits, labels)
            c_cur = F.normalize(chart_song.float(), dim=-1, eps=1e-6)
            a_all = F.normalize(all_audio.float(), dim=-1, eps=1e-6)
            logits2 = (c_cur @ a_all.t()) / self.infonce.temperature
            queue_loss = 0.5 * (queue_loss + F.cross_entropy(logits2, labels))
            loss = loss + self.infonce_queue_weight * queue_loss
            self._queue_audio = torch.cat((queue_audio, audio_song.detach()), dim=0)[-self.infonce_queue_size:]
            self._queue_chart = torch.cat((queue_chart, chart_song.detach()), dim=0)[-self.infonce_queue_size:]
        return loss
    def _continuity_loss(self, out: Mapping[str, Any],
                         batch: Mapping[str, Any]) -> torch.Tensor:
        """Audio-similar frames should have similar chart tokens."""
        chart = out.get("chart_features")
        perc = out.get("perc_features")
        harm = out.get("harm_features")
        if not isinstance(chart, torch.Tensor):
            return self._output_zero(out)
        if isinstance(perc, torch.Tensor) and isinstance(harm, torch.Tensor):
            audio = 0.5 * (perc + harm)
        elif isinstance(perc, torch.Tensor):
            audio = perc
        elif isinstance(harm, torch.Tensor):
            audio = harm
        else:
            return self._output_zero(out)
        if audio.shape[:2] != chart.shape[:2]:
            return self._output_zero(out)
        attention = self._attention_mask(batch, chart) & self._audio_rows(batch, chart)[:, None]
        bar_index = batch.get("bar_index")
        if not isinstance(bar_index, torch.Tensor):
            bar_index = None
        return self.continuity(
            audio.float(), chart.float(), attention, bar_index
        )

    def _vpc_loss(self, out: Mapping[str, Any], states: torch.Tensor,
                  attention: torch.Tensor) -> Tuple[torch.Tensor, Dict[str, float]]:
        prior = out.get("prior_logits")
        posterior = out.get("posterior_logits")
        if isinstance(prior, torch.Tensor) and isinstance(posterior, torch.Tensor) \
                and prior.dim() == 4 and posterior.shape == prior.shape:
            result = self.vpc_recon(prior, posterior, states, attention)
            loss = result["loss"]
            metrics = {
                "vpc_prior_ce": self._to_float(result["prior_ce"]),
                "vpc_posterior_ce": self._to_float(result["posterior_ce"]),
                "vpc_kl": self._to_float(result["kl"]),
            }
            margin_penalty = F.relu(
                result["posterior_ce"] - result["prior_ce"].detach() + self.vpc_margin
            )
            loss = loss + self.vpc_margin_weight * margin_penalty
            metrics["vpc_margin_penalty"] = self._to_float(margin_penalty)
            audio_logits = out.get("audio_only_logits")
            if isinstance(audio_logits, torch.Tensor) and audio_logits.dim() == 4:
                target = states.long().clamp(0, audio_logits.shape[-1] - 1)
                valid = (states >= 0) & (states < audio_logits.shape[-1])
                valid = valid & attention.bool().unsqueeze(-1)
                ce = F.cross_entropy(
                    audio_logits.reshape(-1, audio_logits.shape[-1]),
                    target.reshape(-1), reduction="none",
                ).reshape(target.shape)
                aux = (ce * valid.to(dtype=ce.dtype)).sum() / valid.sum().clamp_min(1)
                loss = loss + self.audio_aux_weight * aux
                metrics["vpc_audio_only_ce"] = self._to_float(aux)
            return loss, metrics
        # Fallback: use the unsupervised VPC loss reported by the model itself.
        metrics = {
            "vpc_prior_ce": self._to_float(out.get("vpc_prior_ce")),
            "vpc_posterior_ce": self._to_float(out.get("vpc_posterior_ce")),
            "vpc_kl": self._to_float(out.get("vpc_kl")),
        }
        model_vpc = out.get("vpc_loss")
        if isinstance(model_vpc, torch.Tensor) and model_vpc.numel() > 0:
            return model_vpc.float().reshape(()), metrics
        return self._output_zero(out), metrics

    # -- stage 2: accent hierarchy + SimPO + gate ----------------------
    def _stage2_loss(self, batch: Mapping[str, Any]) -> Dict[str, Any]:
        cfg = self.stage_cfgs[2]
        attention = self._attention_mask(batch, batch.get("states"))
        out = self._forward(batch, stage=2)

        states = batch.get("states")
        kin = batch.get("kin")
        bar_index = batch.get("bar_index")
        onset_env = batch.get("onset_env")
        if not isinstance(onset_env, torch.Tensor) and \
                isinstance(states, torch.Tensor):
            # Fallback acoustic proxy: binary note presence (accent ranking
            # degenerates to zero without a real onset envelope, while the
            # gate term stays well defined).
            onset_env = (states > 0).any(dim=-1).to(torch.float32)

        accent_weight = out.get("accent_weight")
        if isinstance(accent_weight, torch.Tensor) and \
                isinstance(states, torch.Tensor) and \
                isinstance(onset_env, torch.Tensor):
            accent = self.accent(accent_weight, onset_env, states, kin,
                                 bar_index, attention)
        else:
            accent = self._output_zero(out)

        gate_scalar = out.get("gate_scalar")
        if isinstance(gate_scalar, torch.Tensor) and \
                isinstance(onset_env, torch.Tensor):
            gate = self.gate_reg(gate_scalar, onset_env, attention)
        else:
            gate = self._output_zero(out)

        chosen = self._preference_score(out)
        rejected = None
        neg_states = batch.get("neg_states")
        neg_kin = batch.get("neg_kin")
        if chosen is not None and isinstance(neg_states, torch.Tensor) and \
                isinstance(neg_kin, torch.Tensor):
            negative_batch = dict(batch)
            negative_batch["states"] = neg_states
            negative_batch["kin"] = neg_kin
            neg_onset = batch.get("neg_onset_env")
            if isinstance(neg_onset, torch.Tensor):
                negative_batch["onset_env"] = neg_onset
            neg_out = self._forward(negative_batch, stage=2)
            rejected = self._preference_score(neg_out)
        if chosen is not None and rejected is not None:
            simpo = self.simpo(chosen, rejected)
        else:
            simpo = self._output_zero(out)

        continuity_loss = self._continuity_loss(out, batch)
        w_acc = float(cfg.get("weight_accent", 1.0))
        w_simpo = float(cfg.get("weight_simpo", 1.0))
        w_gate = float(cfg.get("weight_gate", 0.1))
        w_cont = float(cfg.get("weight_continuity", 0.05))
        total = w_acc * accent + w_simpo * simpo + w_gate * gate + w_cont * continuity_loss

        metrics = {
            "loss_accent": self._to_float(accent),
            "loss_simpo": self._to_float(simpo),
            "loss_gate": self._to_float(gate),
            "loss_continuity": self._to_float(continuity_loss),
        }
        if isinstance(gate_scalar, torch.Tensor):
            metrics["gate_mean"] = self._to_float(gate_scalar)
        if isinstance(accent_weight, torch.Tensor):
            metrics["accent_weight_mean"] = self._to_float(accent_weight)
        if chosen is not None and rejected is not None:
            metrics["score_margin"] = self._to_float(chosen - rejected)
        else:
            metrics["score_margin"] = 0.0
        return {"loss": total, "metrics": metrics}

    def _preference_score(self, out: Mapping[str, Any]) -> Optional[torch.Tensor]:
        scores = out.get("scores")
        if isinstance(scores, torch.Tensor) and scores.numel() > 0:
            return scores.float().mean(dim=-1)
        overall = out.get("overall_score")
        if isinstance(overall, torch.Tensor) and overall.numel() > 0:
            return overall.float().reshape(-1)
        return None

    # -- stage 3: heteroscedastic score + anomaly + LM ----------------
    def _stage3_loss(self, batch: Mapping[str, Any]) -> Dict[str, Any]:
        cfg = self.stage_cfgs[3]
        out = self._forward(batch, stage=3)

        # Heteroscedastic score regression.
        score_targets = batch.get("score_targets")
        mu = out.get("scores")
        log_var = out.get("log_var")
        if isinstance(mu, torch.Tensor) and isinstance(score_targets, torch.Tensor) \
                and mu.dim() == 2 and score_targets.shape == mu.shape:
            if not isinstance(log_var, torch.Tensor) or log_var.shape != mu.shape:
                log_var = torch.zeros_like(mu)
            target = score_targets.to(device=mu.device, dtype=mu.dtype)
            valid = torch.isfinite(target).all(dim=-1)
            score_loss = self.score_loss(mu.float(), log_var.float(),
                                         target.float(), mask=valid)
        else:
            score_loss = self._output_zero(out)

        # Bar-level anomaly focal loss.
        anomaly_labels = batch.get("anomaly_labels")
        bar_logits = out.get("bar_anomaly_logits")
        bar_mask = out.get("bar_mask")
        if not isinstance(bar_mask, torch.Tensor):
            bar_mask = batch.get("bar_mask")
        if isinstance(bar_logits, torch.Tensor) and \
                isinstance(anomaly_labels, torch.Tensor) and \
                bar_logits.shape == anomaly_labels.shape:
            anomaly_loss = self.anomaly_loss(
                bar_logits, anomaly_labels,
                bar_mask if isinstance(bar_mask, torch.Tensor) else None)
            valid_bars = torch.isfinite(anomaly_labels)
            if isinstance(bar_mask, torch.Tensor):
                valid_bars = valid_bars & bar_mask.bool()
            pos_rate = self._to_float(
                (anomaly_labels > 0.5) & valid_bars)
        else:
            anomaly_loss = self._output_zero(out)
            pos_rate = 0.0

        # Label-smoothed LM cross entropy on decode_critique logits.
        lm_loss, lm_metrics = self._lm_loss(out, batch)
        continuity_loss = self._continuity_loss(out, batch)

        w_score = float(cfg.get("weight_score", 1.0))
        w_anomaly = float(cfg.get("weight_anomaly", 0.5))
        w_lm = float(cfg.get("weight_lm", 1.0))
        w_cont = float(cfg.get("weight_continuity", 0.02))
        total = w_score * score_loss + w_anomaly * anomaly_loss + w_lm * lm_loss + w_cont * continuity_loss

        metrics = {
            "loss_score": self._to_float(score_loss),
            "loss_anomaly": self._to_float(anomaly_loss),
            "loss_lm": self._to_float(lm_loss),
            "loss_continuity": self._to_float(continuity_loss),
            "anomaly_positive_rate": pos_rate,
        }
        metrics.update(lm_metrics)
        return {"loss": total, "metrics": metrics}

    def _lm_loss(self, out: Mapping[str, Any],
                 batch: Mapping[str, Any]) -> Tuple[torch.Tensor, Dict[str, float]]:
        ids = batch.get("critique_input_ids")
        labels = batch.get("critique_labels")
        if labels is None:
            labels = ids
        prefix = out.get("critique_prefix")
        empty = {"lm_tokens": 0.0}
        if not isinstance(ids, torch.Tensor) or not isinstance(labels, torch.Tensor) \
                or not isinstance(prefix, torch.Tensor):
            return self._output_zero(out), empty
        if ids.dim() != 2 or labels.dim() != 2 or ids.shape[1] == 0:
            return self._output_zero(out), empty
        if int((labels.long() != self.lm_loss.ignore_index).sum().item()) == 0:
            # No supervised critique tokens in this batch (unlabeled corpus).
            return self._output_zero(out), empty
        decode = getattr(self.model, "decode_critique", None)
        if not callable(decode):
            return self._output_zero(out), empty
        attention = batch.get("critique_attention_mask")
        with self._autocast():
            decoded = decode(prefix, ids,
                             attention_mask=attention if isinstance(
                                 attention, torch.Tensor) else None,
                             labels=None)
        logits = decoded.get("logits") if isinstance(decoded, Mapping) else decoded
        if not isinstance(logits, torch.Tensor):
            # Last-resort fallback: model-provided LM loss (not label smoothed).
            fallback = decoded.get("lm_loss") if isinstance(decoded, Mapping) else None
            if isinstance(fallback, torch.Tensor) and fallback.numel() > 0:
                return fallback.float().reshape(()), empty
            return self._output_zero(out), empty

        logits = logits.float()
        labels = labels.long()
        if logits.dim() != 3 or labels.dim() != 2:
            return self._output_zero(out), empty
        # decode_critique returns unshifted per-position logits: shift by one
        # so position i predicts token i+1 (CONTRACTS.md section 9).
        if logits.shape[1] == labels.shape[1]:
            shifted_logits = logits[:, :-1, :]
            shifted_labels = labels[:, 1:]
        elif logits.shape[1] == labels.shape[1] + 1:
            shifted_logits = logits
            shifted_labels = labels
        else:
            return self._output_zero(out), empty
        if shifted_logits.shape[1] == 0:
            return self._output_zero(out), empty
        n_tokens = int((shifted_labels != self.lm_loss.ignore_index).sum().item())
        lm = self.lm_loss(shifted_logits.reshape(-1, shifted_logits.shape[-1]),
                          shifted_labels.reshape(-1))
        return lm, {"lm_tokens": float(n_tokens)}

    # ------------------------------------------------------------------
    # optimisation
    # ------------------------------------------------------------------
    def optimize_step(self, loss: torch.Tensor) -> None:
        """Backward one micro-batch and step every grad_accum_steps batches."""
        if not isinstance(loss, torch.Tensor):
            raise TypeError(f"optimize_step expects a tensor loss, got {type(loss)!r}")
        self._assert_finite(loss, "training")
        if not loss.requires_grad:
            raise RuntimeError("optimize_step received a loss that does not require grad")
        scaled = loss / float(self.grad_accum_steps)
        if self._scaler is not None:
            self._scaler.scale(scaled).backward()
        else:
            scaled.backward()
        self._accum_counter += 1
        if self._accum_counter >= self.grad_accum_steps:
            self._apply_optimizer_step()

    def _apply_optimizer_step(self) -> None:
        params = [p for group in self._optimizer.param_groups
                  for p in group["params"] if p.requires_grad]
        if not params:
            self._accum_counter = 0
            return
        if self._scaler is not None:
            self._scaler.unscale_(self._optimizer)
        grad_norm = torch.nn.utils.clip_grad_norm_(
            params, self.max_grad_norm, error_if_nonfinite=False)
        try:
            grad_norm_value = float(grad_norm.detach().float().cpu().item())
        except (AttributeError, TypeError):
            grad_norm_value = float(grad_norm)
        # clip_grad_norm_ reports the norm BEFORE clipping; keep both values so
        # callers/tests can verify clipping actually bounded the update.
        self._last_grad_norm = grad_norm_value
        if math.isfinite(grad_norm_value) and grad_norm_value > 0.0:
            self._last_clip_coef = min(1.0, self.max_grad_norm / grad_norm_value)
            self._last_clipped_grad_norm = grad_norm_value * self._last_clip_coef
        else:
            self._last_clip_coef = 1.0
            self._last_clipped_grad_norm = grad_norm_value
        if not math.isfinite(grad_norm_value):
            if self._scaler is not None:
                # fp16 overflow: skip this update and let the scaler back off.
                self._optimizer.zero_grad(set_to_none=True)
                self._accum_counter = 0
                self._scaler.update()
                self._skipped_optim_steps += 1
                return
            raise RuntimeError(
                f"Non-finite gradient norm ({grad_norm_value!r}) during optimisation")
        if self._scaler is not None:
            self._scaler.step(self._optimizer)
            self._scaler.update()
        else:
            self._optimizer.step()
        self._optimizer.zero_grad(set_to_none=True)
        self._scheduler.step()
        self._step += 1
        self._accum_counter = 0
        if self.pause_file is not None and self.pause_file.exists():
            raise TrainingPaused(f"pause requested at step {self._step}")

    def request_pause(self) -> None:
        """Create the configured pause flag (safe to call from another process)."""
        if self.pause_file is None:
            return
        self.pause_file.parent.mkdir(parents=True, exist_ok=True)
        self.pause_file.write_text("pause\n", encoding="utf-8")

    def _flush_accumulated_gradients(self) -> None:
        """Apply a final partial gradient-accumulation window."""
        if self._accum_counter <= 0:
            return
        has_grad = any(p.grad is not None for group in self._optimizer.param_groups
                       for p in group["params"])
        if not has_grad:
            self._accum_counter = 0
            return
        self._apply_optimizer_step()

    def _configure_scheduler(self, total_steps: int, start_step: int = 0) -> None:
        total_steps = max(1, int(total_steps))
        warmup_steps = int(round(self.warmup_ratio * total_steps))
        if total_steps > 1:
            warmup_steps = max(1, min(warmup_steps, total_steps - 1))
        else:
            warmup_steps = 0
        # A resumed optimizer carries the previous schedule's current LR.  The
        # scheduler must always be rebuilt from the configured base LR,
        # otherwise each resume compounds the decay and can freeze training
        # (observed as lr ~4e-7 after a few pauses).
        for group in self._optimizer.param_groups:
            group["lr"] = self.lr
        self._scheduler = LinearWarmupCosine(
            self._optimizer, warmup_steps=warmup_steps,
            total_steps=total_steps, min_lr_ratio=self.min_lr_ratio)
        if start_step > 0:
            for _ in range(int(start_step)):
                self._scheduler.step()
            self._step = max(self._step, int(start_step))

    # ------------------------------------------------------------------
    # training / evaluation
    # ------------------------------------------------------------------
    def train_stage(self, stage: int, train_loader, val_loader=None,
                    epochs: Optional[int] = None, *,
                    start_epoch: int = 0, start_step: int = 0) -> Dict[str, Any]:
        self._validate_stage(stage)
        stage = int(stage)
        cfg = self.stage_cfgs[stage]
        if epochs is None:
            epochs = int(cfg.get("epochs",
                                 self.train_cfg.get("max_epochs_per_stage", 1)))
        epochs = max(1, int(epochs))
        steps_per_epoch = self._loader_length(train_loader)
        opt_steps_per_epoch = (int(math.ceil(steps_per_epoch / self.grad_accum_steps))
                              if steps_per_epoch > 0 else 0)
        total_steps = max(1, opt_steps_per_epoch * epochs)
        self._configure_scheduler(total_steps, int(start_step))
        self._accum_counter = 0
        self._stage_started_at = time.time()
        self._stage_start_step = int(start_step)
        self._last_logged_step = -1
        self.model.train()
        if self.gradient_checkpointing:
            self._enable_gradient_checkpointing()

        history: List[Dict[str, Any]] = []
        for epoch in range(int(start_epoch), int(start_epoch) + epochs):
            self._epoch = epoch
            epoch_losses: List[float] = []
            epoch_metrics: Dict[str, List[float]] = {}
            for batch in train_loader:
                result = self.compute_stage_loss(stage, batch)
                loss = result["loss"]
                previous_step = self._step
                self.optimize_step(loss)
                step_changed = self._step != previous_step
                epoch_losses.append(self._to_float(loss))
                for key, value in result["metrics"].items():
                    epoch_metrics.setdefault(key, []).append(float(value))
                if step_changed:
                    self._write_progress(
                        stage, epoch, epoch_losses[-1],
                        opt_steps_per_epoch=opt_steps_per_epoch,
                        planned_epochs=epochs,
                    )
                    if self.verbose and self.log_every > 0 and self._step > 0 and \
                            self._step % self.log_every == 0 and \
                            self._step != self._last_logged_step:
                        print(f"[stage {stage}] epoch {epoch} step {self._step} "
                              f"loss {epoch_losses[-1]:.4f}", flush=True)
                        self._last_logged_step = self._step
                if self.save_every_steps > 0 and self._step > 0 and \
                        self._step % self.save_every_steps == 0:
                    self._auto_save(stage, epoch)
            self._flush_accumulated_gradients()
            entry: Dict[str, Any] = {
                "epoch": epoch,
                "step": self._step,
                "loss": (float(sum(epoch_losses) / len(epoch_losses))
                         if epoch_losses else 0.0),
                "metrics": {key: float(sum(values) / len(values))
                            for key, values in epoch_metrics.items() if values},
                "num_batches": len(epoch_losses),
            }
            if val_loader is not None:
                entry["val"] = self.evaluate(stage, val_loader)
            history.append(entry)

        last = history[-1] if history else {
            "loss": 0.0, "metrics": {}, "step": self._step}
        return {
            "stage": stage,
            "epochs": epochs,
            "steps": self._step,
            "loss": last["loss"],
            "metrics": last["metrics"],
            "val": last.get("val"),
            "history": history,
        }

    def evaluate(self, stage: int, loader) -> Dict[str, Any]:
        self._validate_stage(stage)
        was_training = self.model.training
        self.model.eval()
        total_loss = 0.0
        n_batches = 0
        metric_sums: Dict[str, float] = {}
        try:
            with torch.no_grad():
                for batch in loader:
                    result = self.compute_stage_loss(stage, batch)
                    total_loss += self._to_float(result["loss"])
                    n_batches += 1
                    for key, value in result["metrics"].items():
                        metric_sums[key] = metric_sums.get(key, 0.0) + float(value)
        finally:
            self.model.train(was_training)
        denom = max(1, n_batches)
        return {
            "stage": int(stage),
            "loss": total_loss / denom,
            "metrics": {key: value / denom for key, value in metric_sums.items()},
            "num_batches": n_batches,
        }

    @staticmethod
    def _loader_length(loader) -> int:
        try:
            return int(len(loader))
        except (TypeError, AttributeError):
            return 0

    def _write_progress(
        self,
        stage: int,
        epoch: int,
        loss: float,
        *,
        opt_steps_per_epoch: int,
        planned_epochs: int,
    ) -> None:
        if self.progress_file is None:
            return
        now = time.time()
        elapsed = max(1.0e-6, now - self._stage_started_at)
        done = max(0, self._step - self._stage_start_step)
        rate = done / elapsed
        total_steps = max(1, int(opt_steps_per_epoch) * int(planned_epochs))
        remaining = max(0, total_steps - self._step)
        eta = (remaining / rate) if rate > 0 else None
        lr = None
        try:
            groups = getattr(self._optimizer, "param_groups", [])
            if groups:
                lr = float(groups[0].get("lr", 0.0))
        except (AttributeError, TypeError, ValueError):
            lr = None
        payload = {
            "stage": int(stage),
            "epoch": int(epoch),
            "step": int(self._step),
            "stage_start_step": int(self._stage_start_step),
            "total_step_target": int(total_steps),
            "progress": min(1.0, max(0.0, self._step / float(total_steps))),
            "loss": float(loss),
            "lr": lr,
            "elapsed_seconds": round(elapsed, 1),
            "steps_per_second": round(rate, 5),
            "eta_seconds": None if eta is None else round(eta, 1),
            "updated_at": time.strftime("%Y-%m-%dT%H:%M:%S%z"),
        }
        try:
            self.progress_file.parent.mkdir(parents=True, exist_ok=True)
            temporary = self.progress_file.with_suffix(".tmp")
            temporary.write_text(
                json.dumps(payload, ensure_ascii=False, indent=2),
                encoding="utf-8",
            )
            temporary.replace(self.progress_file)
        except OSError:
            pass

    def _auto_save(self, stage: int, epoch: int) -> None:
        try:
            path = self.output_dir / f"stage{stage}_step{self._step}.pt"
            self.save_checkpoint(path, stage=stage, epoch=epoch, step=self._step)
            keep_last = int(self.train_cfg.get("keep_last_checkpoints", 2))
            if keep_last > 0:
                checkpoints = sorted(
                    self.output_dir.glob(f"stage{stage}_step*.pt"),
                    key=lambda item: item.stat().st_mtime,
                )
                for old in checkpoints[:-keep_last]:
                    try:
                        old.unlink()
                    except OSError:
                        pass
        except OSError as exc:  # pragma: no cover - disk failure only
            print(f"warning: automatic checkpoint save failed: {exc}")

    # ------------------------------------------------------------------
    # inference
    # ------------------------------------------------------------------
    def predict(self, batch: Mapping[str, Any]) -> Dict[str, Any]:
        """Run stage-3 inference and return detached CPU tensors."""
        if not isinstance(batch, Mapping):
            raise TypeError("predict expects a batch mapping")
        batch = self._to_device(batch)
        was_training = self.model.training
        self.model.eval()
        try:
            with torch.no_grad():
                out = self._forward(batch, stage=3)
                texts = (self._generate_critiques(out, batch)
                         if self.tokenizer is not None else None)
        finally:
            self.model.train(was_training)
        result: Dict[str, Any] = {}
        for key in ("scores", "log_var", "overall_score", "bar_anomaly_logits",
                    "bar_anomaly_scores", "bar_times_ms",
                    "critique_topk_bar_indices", "critique_times_ms"):
            value = out.get(key)
            if isinstance(value, torch.Tensor):
                result[key] = value.detach().cpu()
        # Calibrated uncertainty: sigma = exp(0.5 * log_var); the confidence
        # interval is scores +/- confidence_z * sigma clamped to the [0,10]
        # score range (confidence_z from training.inference, default 1.96).
        scores = result.get("scores")
        log_var = result.get("log_var")
        if isinstance(scores, torch.Tensor) and isinstance(log_var, torch.Tensor) \
                and scores.shape == log_var.shape:
            score_std = torch.exp(0.5 * log_var.float()).detach()
            z = float(self.confidence_z)
            ci_low = (scores.float() - z * score_std).clamp(0.0, 10.0).detach()
            ci_high = (scores.float() + z * score_std).clamp(0.0, 10.0).detach()
            result["score_std"] = score_std
            result["score_ci_low"] = ci_low
            result["score_ci_high"] = ci_high
            result["confidence_interval"] = torch.stack([ci_low, ci_high], dim=-1)
        chart = out.get("chart_features")
        perc = out.get("perc_features")
        harm = out.get("harm_features")
        if isinstance(chart, torch.Tensor) and isinstance(perc, torch.Tensor):
            audio = 0.5 * (perc + harm) if isinstance(harm, torch.Tensor) else perc
            mask = self._attention_mask(batch, chart)
            bar = batch.get("bar_index")
            continuity = self.continuity.score(
                audio.float(),
                chart.float(),
                mask,
                bar if isinstance(bar, torch.Tensor) else None,
            ).detach().cpu()
            result["continuity_score"] = continuity
            consistency = (continuity.float() * 10.0).clamp(0.0, 10.0)
            result["consistency_score"] = consistency
            if isinstance(scores, torch.Tensor) and scores.shape[0] == consistency.shape[0]:
                result["scores_with_consistency"] = torch.cat(
                    [scores.float(), consistency.unsqueeze(-1)], dim=-1
                )
                result["overall_score_extended"] = result["scores_with_consistency"].mean(dim=-1)
        result["critique_texts"] = texts
        return result

    def _generate_critiques(self, out: Mapping[str, Any],
                            batch: Mapping[str, Any]) -> Optional[List[str]]:
        prefix = out.get("critique_prefix")
        decode = getattr(self.model, "decode_critique", None)
        if not isinstance(prefix, torch.Tensor) or not callable(decode):
            return None
        heads_cfg = self.model_cfg.get("heads", {}) or {}
        critique_cfg = heads_cfg.get("critique", {}) or {}
        max_new_tokens = int(critique_cfg.get("max_new_tokens", 160))
        if max_new_tokens <= 0:
            return None
        tokenizer = self.tokenizer
        start_id = getattr(tokenizer, "bos_token_id", None)
        if start_id is None:
            start_id = getattr(tokenizer, "eos_token_id", None)
        if start_id is None:
            start_id = 0
        eos_id = getattr(tokenizer, "eos_token_id", None)
        batch_size = int(prefix.shape[0])
        ids = torch.full((batch_size, 1), int(start_id), dtype=torch.long,
                         device=self._device)
        try:
            with torch.no_grad():
                for _ in range(max_new_tokens):
                    decoded = decode(prefix, ids,
                                     attention_mask=torch.ones_like(ids),
                                     labels=None)
                    logits = (decoded.get("logits")
                              if isinstance(decoded, Mapping) else decoded)
                    if not isinstance(logits, torch.Tensor):
                        return None
                    next_ids = logits[:, -1, :].argmax(dim=-1, keepdim=True)
                    ids = torch.cat([ids, next_ids], dim=1)
                    if eos_id is not None and bool((next_ids == int(eos_id)).all()):
                        break
        except (AttributeError, RuntimeError, TypeError):
            return None
        texts: List[str] = []
        if hasattr(tokenizer, "decode"):
            for row in ids.tolist():
                try:
                    texts.append(tokenizer.decode(row, skip_special_tokens=True))
                except TypeError:
                    texts.append(tokenizer.decode(row))
        else:  # pragma: no cover - tokenizer without decode
            texts = [str(row) for row in ids.tolist()]
        return texts

    # ------------------------------------------------------------------
    # checkpoints
    # ------------------------------------------------------------------
    def save_checkpoint(self, path, stage: Optional[int] = None,
                        epoch: Optional[int] = None,
                        step: Optional[int] = None) -> None:
        checkpoint_path = Path(path)
        if checkpoint_path.suffix == "" and checkpoint_path.is_dir():
            checkpoint_path = checkpoint_path / f"checkpoint_step{self._step}.pt"
        if str(checkpoint_path.parent) not in ("", "."):
            checkpoint_path.parent.mkdir(parents=True, exist_ok=True)
        loss_state = {}
        for index, module in enumerate(self._loss_modules()):
            loss_state[f"{module.__class__.__name__}_{index}"] = module.state_dict()
        checkpoint = {
            "model_state_dict": self.model.state_dict(),
            "optimizer_state_dict": self._optimizer.state_dict(),
            "scheduler_state_dict": self._scheduler.state_dict(),
            "scaler_state_dict": (self._scaler.state_dict()
                                  if self._scaler is not None else None),
            "loss_modules_state_dict": loss_state,
            "stage": stage,
            "epoch": self._epoch if epoch is None else int(epoch),
            "step": self._step if step is None else int(step),
            "config": self.config,
            "amp": {
                "mode": self.amp_mode,
                "enabled": self.amp_enabled,
                "dtype": (str(self.amp_dtype)
                          if self.amp_dtype is not None else None),
            },
            "torch_rng_state": torch.get_rng_state(),
        }
        if torch.cuda.is_available() and self._device.type == "cuda":
            checkpoint["cuda_rng_state"] = torch.cuda.get_rng_state(self._device)
        torch.save(checkpoint, checkpoint_path)

    def load_checkpoint(self, path, strict: bool = False) -> Dict[str, Any]:
        checkpoint = torch.load(Path(path), map_location=self._device,
                                weights_only=False)
        if not isinstance(checkpoint, Mapping):
            raise ValueError("checkpoint file does not contain a mapping")
        model_state = checkpoint.get("model_state_dict")
        if isinstance(model_state, Mapping):
            self.model.load_state_dict(model_state, strict=bool(strict))
        optimizer_state = checkpoint.get("optimizer_state_dict")
        if isinstance(optimizer_state, Mapping):
            try:
                self._optimizer.load_state_dict(optimizer_state)
            except (ValueError, RuntimeError, KeyError) as exc:  # pragma: no cover
                print(f"warning: could not restore optimizer state: {exc}")
        scheduler_state = checkpoint.get("scheduler_state_dict")
        if isinstance(scheduler_state, Mapping):
            try:
                self._scheduler.load_state_dict(scheduler_state)
            except (ValueError, RuntimeError, KeyError, TypeError) as exc:  # pragma: no cover
                print(f"warning: could not restore scheduler state: {exc}")
        scaler_state = checkpoint.get("scaler_state_dict")
        if self._scaler is not None and isinstance(scaler_state, Mapping):
            try:
                self._scaler.load_state_dict(scaler_state)
            except (ValueError, RuntimeError, KeyError) as exc:  # pragma: no cover
                print(f"warning: could not restore GradScaler state: {exc}")
        loss_states = checkpoint.get("loss_modules_state_dict")
        if isinstance(loss_states, Mapping):
            for index, module in enumerate(self._loss_modules()):
                key = f"{module.__class__.__name__}_{index}"
                if key in loss_states:
                    try:
                        module.load_state_dict(loss_states[key], strict=False)
                    except (ValueError, RuntimeError) as exc:  # pragma: no cover
                        print(f"warning: could not restore loss module {key}: {exc}")
        step = checkpoint.get("step")
        if step is not None:
            self._step = int(step)
        epoch = checkpoint.get("epoch")
        if epoch is not None:
            self._epoch = int(epoch)
        rng_state = checkpoint.get("torch_rng_state")
        if isinstance(rng_state, torch.Tensor):
            try:
                torch.set_rng_state(rng_state.cpu())
            except (RuntimeError, TypeError) as exc:  # pragma: no cover
                print(f"warning: could not restore torch RNG state: {exc}")
        return dict(checkpoint)
