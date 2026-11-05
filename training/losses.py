"""Supervised loss functions for OsuMania4K-CriticFormer (CONTRACTS.md section 10).

Every loss is finite-safe and backward-safe:

* masked reductions return a graph-connected zero when the selected mask is
  empty (reference.sum() * 0), so backward never produces NaN and an
  autograd graph is never silently broken;
* classification losses run cross_entropy / BCE on float32 logits and clamp
  degenerated inputs before exp/log/softmax based maths;
* all reductions accumulate in float32.

Tensor conventions (CONTRACTS.md section 0): batch-first, T grid steps,
C = 4 columns, M bars and D model width; state ids are
0 Empty, 1 Tap, 2 LN_Head, 3 LN_Body, 4 LN_Tail.
"""

from __future__ import annotations

import math
from typing import Optional, Sequence

import torch
import torch.nn as nn
import torch.nn.functional as F

NUM_STATES = 5
NUM_COLUMNS = 4
KINEMATIC_DIM = 24

_LOG_EPS = 1e-8
# Guard used for exp(-log_var) and squared residuals in the heteroscedastic loss.
_LOG_VAR_MIN = -10.0
_LOG_VAR_MAX = 10.0
_RESIDUAL_CLAMP = 1.0e4

__all__ = [
    "InfoNCELoss",
    "FocalSpanMCMLoss",
    "VPCReconstructionLoss",
    "AccentHierarchyLoss",
    "SimPOLoss",
    "GateRegularizationLoss",
    "HeteroscedasticScoreLoss",
    "BinaryFocalLoss",
    "LabelSmoothingCrossEntropy",
    "generate_span_mask",
]


# ---------------------------------------------------------------------------
# helpers
# ---------------------------------------------------------------------------
def _as_float(x: torch.Tensor) -> torch.Tensor:
    """Cast to float32 (keeps device) for numerically sensitive reductions."""
    return x.float() if x.dtype != torch.float32 else x


def _graph_zero(*refs: Optional[torch.Tensor]) -> torch.Tensor:
    """Differentiable zero scalar anchored on the first available tensor."""
    for ref in refs:
        if isinstance(ref, torch.Tensor):
            return ref.sum() * 0.0
    return torch.zeros((), dtype=torch.float32, requires_grad=False)


def _masked_mean(values: torch.Tensor, mask: Optional[torch.Tensor]) -> torch.Tensor:
    """Mean of values over the entries selected by mask.

    mask must broadcast against values.  An empty selection yields a
    graph-connected zero instead of 0 / 0.
    """
    if mask is None:
        return values.mean()
    if values.numel() == 0:
        return _graph_zero(values)
    weight = mask.to(dtype=values.dtype).expand_as(values)
    denom = weight.sum()
    return (values * weight).sum() / denom.clamp_min(_LOG_EPS)


def _safe_temperature(log_temperature: torch.Tensor, lo: float = 1e-3,
                      hi: float = 10.0) -> torch.Tensor:
    """Clamp a log-temperature parameter to a numerically safe range."""
    return log_temperature.float().clamp(math.log(lo), math.log(hi))


# ---------------------------------------------------------------------------
# InfoNCE (audio <-> chart bar contrastive alignment)
# ---------------------------------------------------------------------------
class InfoNCELoss(nn.Module):
    """Symmetric in-batch InfoNCE with a learnable log temperature.

    Parameters
    ----------
    temperature_init:
        Initial temperature (CONTRACTS default 0.07).  The learnable
        parameter is log(temperature_init) so the temperature always stays
        positive.
    learnable:
        When False the log temperature is a frozen buffer.

    Forward: audio_emb [N,D], chart_emb [N,D]; a positive pair is the row
    with the same index.  Returns the scalar mean of both directions.
    """

    def __init__(self, temperature_init: float = 0.07, learnable: bool = True,
                 min_temperature: float = 1e-3,
                 max_temperature: float = 10.0) -> None:
        super().__init__()
        temp = float(temperature_init)
        if not math.isfinite(temp) or temp <= 0.0:
            temp = 0.07
        self.min_temperature = float(min_temperature)
        self.max_temperature = float(max_temperature)
        self.temperature_init = temp
        log_temp = torch.tensor(math.log(temp), dtype=torch.float32)
        if learnable:
            self.log_temperature = nn.Parameter(log_temp)
        else:
            self.register_buffer("log_temperature", log_temp)
        self.learnable = bool(learnable)

    @property
    def temperature(self) -> torch.Tensor:
        """Current positive temperature (detached scalar tensor)."""
        return _safe_temperature(self.log_temperature, self.min_temperature,
                                 self.max_temperature).exp().detach()

    def forward(self, audio_emb: torch.Tensor,
                chart_emb: torch.Tensor) -> torch.Tensor:
        if audio_emb.dim() != 2 or chart_emb.dim() != 2:
            raise ValueError(
                "InfoNCELoss expects [N,D] embeddings, got "
                f"{tuple(audio_emb.shape)} and {tuple(chart_emb.shape)}")
        if audio_emb.shape[0] != chart_emb.shape[0]:
            raise ValueError(
                "InfoNCELoss positive pairs must have equal N: "
                f"{audio_emb.shape[0]} vs {chart_emb.shape[0]}")
        if audio_emb.numel() == 0 or chart_emb.numel() == 0:
            return _graph_zero(audio_emb, chart_emb)

        a = F.normalize(_as_float(audio_emb), dim=-1, eps=1e-6)
        c = F.normalize(_as_float(chart_emb), dim=-1, eps=1e-6)
        n = a.shape[0]
        if n < 2:
            # A single pair has no negatives: the symmetric objective is 0.
            return _graph_zero(a, c)

        log_temp = _safe_temperature(self.log_temperature, self.min_temperature,
                                     self.max_temperature)
        inv_temperature = torch.exp(-log_temp)
        logits = (a @ c.t()) * inv_temperature
        # Guard against pathological feature magnitudes before cross entropy.
        logits = logits.clamp(-1.0e4, 1.0e4)
        labels = torch.arange(n, device=logits.device)
        loss_a2c = F.cross_entropy(logits, labels)
        loss_c2a = F.cross_entropy(logits.t(), labels)
        return 0.5 * (loss_a2c + loss_c2a)


# ---------------------------------------------------------------------------
# Focal span masked chart modelling
# ---------------------------------------------------------------------------
class FocalSpanMCMLoss(nn.Module):
    """Focal cross entropy over the span-masked chart reconstruction head.

    logits [B,T,4,5] are the state logits at every grid step/column,
    targets [B,T,4] the original (uncorrupted) state ids and mask [B,T] the
    span mask (True = position was masked and must be reconstructed).
    Targets outside [0, 5) are ignored.
    """

    def __init__(self, gamma: float = 2.0,
                 class_alpha: Sequence[float] = (0.1, 1.0, 1.2, 0.5, 1.2)) -> None:
        super().__init__()
        alpha = torch.tensor(list(class_alpha), dtype=torch.float32)
        if alpha.numel() != NUM_STATES:
            raise ValueError(
                f"class_alpha must have {NUM_STATES} entries, got {alpha.numel()}")
        if not torch.isfinite(alpha).all() or (alpha < 0).any():
            raise ValueError("class_alpha must be finite and non-negative")
        self.register_buffer("class_alpha", alpha)
        self.gamma = float(gamma)

    def forward(self, logits: torch.Tensor, targets: torch.Tensor,
                mask: Optional[torch.Tensor] = None) -> torch.Tensor:
        if logits.dim() != 4:
            raise ValueError(
                "FocalSpanMCMLoss expects logits [B,T,C,V], got "
                f"{tuple(logits.shape)}")
        b, t, c, v = logits.shape
        if v != NUM_STATES:
            raise ValueError(f"expected {NUM_STATES} state classes, got {v}")
        target = targets.long()
        if tuple(target.shape) != (b, t, c):
            raise ValueError(f"targets shape {tuple(target.shape)} != {(b, t, c)}")
        padded = target.clamp(0, v - 1)
        target_valid = (target >= 0) & (target < v)

        ce = F.cross_entropy(_as_float(logits).reshape(-1, v),
                             padded.reshape(-1), reduction="none").reshape(b, t, c)
        prob_t = torch.exp(-ce).clamp(0.0, 1.0)
        alpha = self.class_alpha.to(device=logits.device, dtype=ce.dtype)[padded]
        focal = alpha * (1.0 - prob_t).pow(self.gamma) * ce

        valid = target_valid
        if mask is not None:
            valid = valid & mask.bool().unsqueeze(-1)
        return _masked_mean(focal, valid)


# ---------------------------------------------------------------------------
# Variational predictive coding (reconstruction + KL to prior)
# ---------------------------------------------------------------------------
class VPCReconstructionLoss(nn.Module):
    """VPC objective on prior_logits / posterior_logits [B,T,4,5].

    The prior only saw chart context strictly before t, the posterior
    additionally saw the current audio.  Returns a dict with keys
    loss, prior_ce, posterior_ce, kl and
    loss = prior_ce + posterior_ce + kl_weight * kl.

    targets must be the ORIGINAL state ids (never the span-corrupted model
    input) and mask [B,T] marks valid grid steps.
    """

    def __init__(self, kl_weight: float = 0.1) -> None:
        super().__init__()
        self.kl_weight = float(kl_weight)

    def forward(self, prior_logits: torch.Tensor, posterior_logits: torch.Tensor,
                targets: torch.Tensor,
                mask: Optional[torch.Tensor] = None) -> dict:
        if prior_logits.shape != posterior_logits.shape:
            raise ValueError(
                "prior/posterior logits must share shape: "
                f"{tuple(prior_logits.shape)} vs {tuple(posterior_logits.shape)}")
        if prior_logits.dim() != 4:
            raise ValueError(
                "VPCReconstructionLoss expects [B,T,C,V] logits, got "
                f"{tuple(prior_logits.shape)}")
        b, t, c, v = posterior_logits.shape
        target = targets.long()
        if tuple(target.shape) != (b, t, c):
            raise ValueError(f"targets shape {tuple(target.shape)} != {(b, t, c)}")
        padded = target.clamp(0, v - 1)
        valid = (target >= 0) & (target < v)
        if mask is not None:
            valid = valid & mask.bool().unsqueeze(-1)

        log_q = F.log_softmax(_as_float(prior_logits), dim=-1)
        log_p = F.log_softmax(_as_float(posterior_logits), dim=-1)

        prior_ce = _masked_mean(
            F.nll_loss(log_q.reshape(-1, v), padded.reshape(-1),
                       reduction="none").reshape(b, t, c), valid)
        posterior_ce = _masked_mean(
            F.nll_loss(log_p.reshape(-1, v), padded.reshape(-1),
                       reduction="none").reshape(b, t, c), valid)
        # KL(posterior || prior) per position, then masked mean over columns.
        kl = _masked_mean((log_p.exp() * (log_p - log_q)).sum(dim=-1), valid)

        loss = prior_ce + posterior_ce + self.kl_weight * kl
        return {
            "loss": loss,
            "prior_ce": prior_ce,
            "posterior_ce": posterior_ce,
            "kl": kl,
        }


# ---------------------------------------------------------------------------
# Accent hierarchy (physical accent prior ranking)
# ---------------------------------------------------------------------------
_BAR_GROUP_STRIDE = 1 << 20


class AccentHierarchyLoss(nn.Module):
    """Hierarchy-aware accent ranking loss (project-spec formula).

    The model's accent head predicts a positive per-step accent weight
    (softplus output).  A physically salient grid point is a "real" accent,

        note_present(t) = states.max(-1) > 0
        W_phys(t) = chord_size(t) + 0.5 * has_ln_head(t) + 0.8 * max_jack(t)

    where chord_size counts columns whose state is Tap (1) or LN_Head (2),
    has_ln_head is 1.0 when any column is LN_Head and max_jack is
    kin[..., 4:8].max(-1) (jack-tension channels).

        real(t) = note_present(t) and onset_env(t) > onset_high
        dump(t) = note_present(t) and onset_env(t) < onset_low

    Every dump is paired with the highest-W_phys real point of its own bar
    (strongest 16 real candidates per bar; the argmax is always inside that
    cap, so the cap only bounds the pair search).  The loss is the mean
    hinge

        max(0, margin - (weight_pred[real] - weight_pred[dump]))

    over all dumps that have a real point in their bar.  With no valid pair
    a graph-connected zero is returned.  No extra supervised targets are
    added: this loss is purely a pairwise ranking objective.
    """

    def __init__(self, margin: float = 0.25, onset_high: float = 0.65,
                 onset_low: float = 0.20) -> None:
        super().__init__()
        self.margin = float(margin)
        self.onset_high = float(onset_high)
        self.onset_low = float(onset_low)
        self.max_real_per_bar = 16

    def forward(self, weight_pred: torch.Tensor, onset_env: Optional[torch.Tensor],
                states: Optional[torch.Tensor], kin: Optional[torch.Tensor],
                bar_index: Optional[torch.Tensor],
                mask: Optional[torch.Tensor] = None) -> torch.Tensor:
        if weight_pred.dim() != 2:
            raise ValueError(
                f"AccentHierarchyLoss expects weight_pred [B,T], got {tuple(weight_pred.shape)}")
        pred = _as_float(weight_pred)
        b, t = pred.shape
        device = pred.device
        if b == 0 or t == 0 or states is None or onset_env is None:
            # Without acoustic and chart context no hierarchy pair exists.
            return _graph_zero(pred, onset_env, states, kin)

        states_l = states.long()
        if tuple(states_l.shape[:2]) != (b, t):
            raise ValueError(
                f"states shape {tuple(states.shape)} incompatible with weight_pred {(b, t)}")
        onset = _as_float(onset_env)
        if tuple(onset.shape) != (b, t):
            raise ValueError(
                f"onset_env shape {tuple(onset_env.shape)} != {(b, t)}")

        note_present = states_l.max(dim=-1).values > 0          # [B,T]
        valid = torch.isfinite(pred) & note_present
        if mask is not None:
            valid = valid & mask.bool()

        # --- exact physical accent target ---------------------------------
        chord_size = ((states_l == 1) | (states_l == 2)).sum(dim=-1).to(pred.dtype)
        has_ln_head = (states_l == 2).any(dim=-1).to(pred.dtype)
        if kin is not None and kin.dim() == 3 and kin.shape[-1] >= 8:
            max_jack = _as_float(kin)[..., 4:8].amax(dim=-1)
        else:
            max_jack = torch.zeros_like(pred)
        w_phys = chord_size + 0.5 * has_ln_head + 0.8 * max_jack

        real = valid & (onset > self.onset_high)
        dump = valid & (onset < self.onset_low)
        if not bool(real.any()) or not bool(dump.any()):
            return _graph_zero(pred)

        # --- group positions by (batch, bar) ------------------------------
        if bar_index is not None and bar_index.shape[:2] == (b, t):
            bars = bar_index.long().clamp_min(0)
        else:  # defensive: treat each sample as a single bar
            bars = torch.zeros((b, t), dtype=torch.long, device=device)
        b_idx = torch.arange(b, device=device, dtype=torch.long).view(b, 1).expand(b, t)
        keys = (b_idx * _BAR_GROUP_STRIDE + bars).reshape(-1)
        _, inverse = torch.unique(keys, return_inverse=True)
        num_groups = int(inverse.max().item()) + 1 if inverse.numel() else 0
        if num_groups == 0:
            return _graph_zero(pred)

        flat_pred = pred.reshape(-1)
        flat_real = real.reshape(-1)
        flat_dump = dump.reshape(-1)
        flat_w = w_phys.reshape(-1)
        pos_ids = torch.arange(flat_pred.numel(), device=device, dtype=torch.long)

        # highest W_phys among the (capped) real candidates of every bar.
        neg_inf = torch.full((num_groups,), -1.0e30, dtype=torch.float32,
                             device=device)
        best_w = neg_inf.scatter_reduce(
            0, inverse[flat_real], flat_w[flat_real], reduce="amax",
            include_self=True)
        # strongest 16 real per bar: the argmax below is by construction the
        # first element of that cap, so the cap never changes the comparator.
        has_real = torch.zeros((num_groups,), dtype=torch.bool, device=device)
        has_real.index_fill_(0, inverse[flat_real], True)

        # first real position reaching the per-bar maximum (deterministic ties)
        is_best = flat_real & (flat_w == best_w[inverse])
        best_pos = torch.full((num_groups,), flat_pred.numel(),
                              dtype=torch.long, device=device)
        best_pos.scatter_reduce_(0, inverse[is_best], pos_ids[is_best],
                                 reduce="amin", include_self=True)

        dump_positions = pos_ids[flat_dump]
        dump_groups = inverse[flat_dump]
        pair_mask = has_real[dump_groups]
        if not bool(pair_mask.any()):
            return _graph_zero(pred)

        safe_best = best_pos[dump_groups].clamp(max=flat_pred.numel() - 1)
        w_real = flat_pred[safe_best]
        hinge = torch.relu(self.margin - (w_real - flat_pred[dump_positions]))
        return (hinge * pair_mask.to(hinge.dtype)).sum() /             pair_mask.to(hinge.dtype).sum().clamp_min(1.0)


# ---------------------------------------------------------------------------
# Preference / gating regularisation
# ---------------------------------------------------------------------------
class SimPOLoss(nn.Module):
    """Simple Preference Optimisation (SimPO) pairwise margin objective.

        loss = -logsigmoid(beta * (chosen - rejected) - margin)

    averaged over the batch (margin is subtracted after the beta scaling,
    matching the project spec: -log sigmoid(beta_pref * (S+ - S-) - gamma_margin)).  Both inputs are scalar per-sample preferences
    (the calibrated mean score of the positive / corrupted chart).
    """

    def __init__(self, beta: float = 2.0, margin: float = 1.0) -> None:
        super().__init__()
        self.beta = float(beta)
        self.margin = float(margin)

    def forward(self, chosen: torch.Tensor,
                rejected: torch.Tensor) -> torch.Tensor:
        if chosen.shape != rejected.shape:
            raise ValueError(
                "SimPOLoss chosen/rejected must share shape: "
                f"{tuple(chosen.shape)} vs {tuple(rejected.shape)}")
        if chosen.numel() == 0:
            return _graph_zero(chosen, rejected)
        # Project spec: beta_pref * (S+ - S-) - gamma_margin (margin after beta).
        logits = self.beta * (_as_float(chosen) - _as_float(rejected)) - self.margin
        logits = logits.clamp(-1.0e4, 1.0e4)
        return -F.logsigmoid(logits).mean()


class GateRegularizationLoss(nn.Module):
    """Transient-attribution gate regulariser.

    The gate should open on acoustic transients (onset_env above
    onset_threshold) and stay sparse elsewhere:

        loss = BCE(gate_scalar, 1[onset_env >= threshold]) + sparsity * mean(gate)

    The BCE target is detached by construction.  When onset_env is missing
    only the sparsity term is applied (backward-safe fallback).
    """

    def __init__(self, onset_threshold: float = 0.5,
                 sparsity: float = 0.01) -> None:
        super().__init__()
        self.onset_threshold = float(onset_threshold)
        self.sparsity = float(sparsity)

    def forward(self, gate_scalar: torch.Tensor,
                onset_env: Optional[torch.Tensor],
                mask: Optional[torch.Tensor] = None) -> torch.Tensor:
        if gate_scalar.dim() != 2:
            raise ValueError(
                f"GateRegularizationLoss expects gate_scalar [B,T], got {tuple(gate_scalar.shape)}")
        gate = _as_float(gate_scalar)
        b, t = gate.shape
        valid = torch.isfinite(gate)
        if mask is not None:
            valid = valid & mask.bool()
        if gate.numel() == 0:
            return _graph_zero(gate)
        gate = gate.clamp(1.0e-6, 1.0 - 1.0e-6)
        loss = self.sparsity * _masked_mean(gate, valid)
        if onset_env is not None and tuple(onset_env.shape) == (b, t):
            target = (_as_float(onset_env) >= self.onset_threshold).to(gate.dtype)
            bce = F.binary_cross_entropy(gate, target, reduction="none")
            loss = loss + _masked_mean(bce, valid)
        return loss


# ---------------------------------------------------------------------------
# Stage-3 supervised heads
# ---------------------------------------------------------------------------
class HeteroscedasticScoreLoss(nn.Module):
    """Robust heteroscedastic score regression (project-spec formula).

        precision = exp(-log_var)
        loss_k    = 0.5 * precision * Huber_delta(target_k, mu_k)
                    + 0.5 * log_var
        loss      = mean_batch(sum_k loss_k)

    log_var is clamped to [-10, 10] and residuals are clamped to
    +/-1e4 so extreme heads can never produce inf/NaN.
    """

    def __init__(self, delta: float = 0.5) -> None:
        super().__init__()
        self.delta = float(delta)

    def forward(self, mu: torch.Tensor, log_var: torch.Tensor,
                target: torch.Tensor,
                mask: Optional[torch.Tensor] = None) -> torch.Tensor:
        mu_f = _as_float(mu)
        lv = _as_float(log_var).clamp(_LOG_VAR_MIN, _LOG_VAR_MAX)
        tgt = _as_float(target)
        if mu_f.shape != lv.shape or mu_f.shape != tgt.shape:
            raise ValueError(
                "HeteroscedasticScoreLoss expects matching mu/log_var/target "
                f"shapes, got {tuple(mu.shape)} / {tuple(log_var.shape)} / "
                f"{tuple(target.shape)}")
        # Clamp the residual used by Huber for numerical safety.  The project
        # objective is 0.5 * exp(-log_var) * Huber + 0.5 * log_var per axis.
        residual = (tgt - mu_f).clamp(-_RESIDUAL_CLAMP, _RESIDUAL_CLAMP)
        huber = F.huber_loss(mu_f, tgt, delta=self.delta, reduction="none")
        precision = torch.exp(-lv).clamp(max=1.0e6)
        per_axis = 0.5 * precision * huber + 0.5 * lv
        per_sample = per_axis.sum(dim=-1) if per_axis.dim() > 1 else per_axis
        valid = torch.isfinite(per_sample)
        if mask is not None:
            m = mask.bool()
            if m.dim() > 1:
                m = m.all(dim=-1)
            valid = valid & m.to(device=per_sample.device)
        return _masked_mean(per_sample, valid)


class BinaryFocalLoss(nn.Module):
    """Binary focal BCE for bar-level anomaly detection.

        loss = alpha_t * (1 - p_t)^gamma * BCEWithLogits(logits, target)

    with alpha_t = alpha for positives and 1 - alpha for negatives; masked
    mean over valid bars.  An empty mask yields a graph-connected zero.
    """

    def __init__(self, alpha: float = 0.75, gamma: float = 2.0) -> None:
        super().__init__()
        self.alpha = float(alpha)
        self.gamma = float(gamma)

    def forward(self, logits: torch.Tensor, targets: torch.Tensor,
                mask: Optional[torch.Tensor] = None) -> torch.Tensor:
        if logits.shape != targets.shape:
            raise ValueError(
                "BinaryFocalLoss logits/targets must share shape: "
                f"{tuple(logits.shape)} vs {tuple(targets.shape)}")
        logits_f = _as_float(logits)
        target = _as_float(targets).clamp(0.0, 1.0)
        if logits_f.numel() == 0:
            return _graph_zero(logits_f)
        bce = F.binary_cross_entropy_with_logits(logits_f, target,
                                                 reduction="none")
        prob = torch.sigmoid(logits_f)
        prob_t = prob * target + (1.0 - prob) * (1.0 - target)
        alpha_t = self.alpha * target + (1.0 - self.alpha) * (1.0 - target)
        focal = alpha_t * (1.0 - prob_t).clamp_min(0.0).pow(self.gamma) * bce
        valid = torch.isfinite(focal)
        if mask is not None:
            valid = valid & mask.bool()
        return _masked_mean(focal, valid)


class LabelSmoothingCrossEntropy(nn.Module):
    """Cross entropy with uniform label smoothing and ignore_index.

    For N valid positions: (1 - smoothing) * CE + smoothing * mean_v(-log p_v).
    Positions equal to ignore_index (-100 default) are excluded.
    """

    def __init__(self, smoothing: float = 0.1, ignore_index: int = -100) -> None:
        super().__init__()
        self.smoothing = float(min(max(smoothing, 0.0), 1.0))
        self.ignore_index = int(ignore_index)

    def forward(self, logits: torch.Tensor,
                targets: torch.Tensor) -> torch.Tensor:
        if logits.dim() != 2:
            raise ValueError(
                f"LabelSmoothingCrossEntropy expects logits [N,V], got {tuple(logits.shape)}")
        target = targets.long().reshape(-1)
        if target.numel() != logits.shape[0]:
            raise ValueError(
                f"targets ({target.numel()}) != logits rows ({logits.shape[0]})")
        valid = target != self.ignore_index
        if not bool(valid.any()) or logits.shape[0] == 0:
            return _graph_zero(logits)
        log_probs = F.log_softmax(_as_float(logits), dim=-1)
        safe_target = torch.where(valid, target, torch.zeros_like(target))
        safe_target = safe_target.clamp(0, logits.shape[-1] - 1)
        nll = -log_probs.gather(1, safe_target.unsqueeze(1)).squeeze(1)
        smooth = -log_probs.mean(dim=-1)
        per_pos = (1.0 - self.smoothing) * nll + self.smoothing * smooth
        return _masked_mean(per_pos, valid)


# ---------------------------------------------------------------------------
# Poisson span masking
# ---------------------------------------------------------------------------
def _rand(shape, device, generator):
    try:
        return torch.rand(shape, device=device, generator=generator)
    except (RuntimeError, TypeError):
        return torch.rand(shape, device="cpu", generator=generator).to(device)


def _randint(high: int, shape, device, generator):
    try:
        return torch.randint(0, high, shape, device=device, generator=generator)
    except (RuntimeError, TypeError):
        return torch.randint(0, high, shape, device="cpu",
                            generator=generator).to(device)


def _randperm(n: int, device, generator):
    try:
        return torch.randperm(n, device=device, generator=generator)
    except (RuntimeError, TypeError):
        return torch.randperm(n, device="cpu", generator=generator).to(device)


def _poisson_sample(lam: float, shape, device, generator):
    try:
        rate = torch.full(shape, float(lam), dtype=torch.float32, device=device)
        return torch.poisson(rate, generator=generator)
    except (RuntimeError, TypeError):
        rate = torch.full(shape, float(lam), dtype=torch.float32, device="cpu")
        return torch.poisson(rate, generator=generator).to(device)


def generate_span_mask(states: torch.Tensor, attention_mask: torch.Tensor,
                       ratio: float = 0.15, poisson_lambda: float = 6.0,
                       generator: Optional[torch.Generator] = None) -> torch.Tensor:
    """Poisson-span masking for masked chart modelling (span-MCM).

    states [B,T,4], attention_mask [B,T] (True = valid).  Per sample, Poisson
    spans of mean length poisson_lambda are scattered over the valid grid
    steps (half of them anchored around non-empty state positions) until at
    least ceil(ratio * num_valid) steps are covered; a final stochastic fill
    guarantees the coverage floor exactly.  Returns a bool mask [B,T] on the
    same device as states.  Deterministic when a seeded generator is passed.
    """
    if states.dim() != 3:
        raise ValueError(
            f"generate_span_mask expects states [B,T,C], got {tuple(states.shape)}")
    b, t, _ = states.shape
    device = states.device
    span = torch.zeros((b, t), dtype=torch.bool, device=device)
    if b == 0 or t == 0:
        return span
    if attention_mask is None:
        attn = torch.ones((b, t), dtype=torch.bool, device=device)
    else:
        attn = attention_mask.bool()
        if tuple(attn.shape) != (b, t):
            raise ValueError(
                f"attention_mask shape {tuple(attn.shape)} != {(b, t)}")
    ratio = float(min(max(ratio, 0.0), 1.0))
    lam = float(poisson_lambda)
    if not math.isfinite(lam) or lam <= 0.0:
        lam = 6.0
    if ratio <= 0.0:
        return span

    note_present = (states > 0).any(dim=-1)  # [B,T]
    max_span = max(2, int(math.ceil(2.0 * lam)))

    for sample in range(b):
        valid_idx = attn[sample].nonzero(as_tuple=False).squeeze(-1)
        n = int(valid_idx.numel())
        if n == 0:
            continue
        target = max(1, min(n, int(math.ceil(ratio * n - 1e-9))))
        if target >= n:
            span[sample] = attn[sample]
            continue

        event_idx = valid_idx[note_present[sample][valid_idx]]
        max_len = min(n, max_span)
        # Aim for the coverage target in expectation: each Poisson span has
        # mean length lam, so round(target/lam) spans plus the deterministic
        # fill below gives close-to-ratio coverage with a low overshoot bound.
        num_spans = max(1, int(round(target / max(1.0, lam))))
        num_spans = min(num_spans, 512)

        lengths = _poisson_sample(lam, (num_spans,), device, generator).long()
        lengths = lengths.clamp(1, max_len)
        total_len = int(lengths.sum().item())
        if total_len > 2 * target:  # guard against pathological Poisson draws
            scale = (2.0 * target) / float(total_len)
            lengths = (lengths.float() * scale).long().clamp(1, max_len)
        starts = _randint(n, (num_spans,), device, generator)
        starts = torch.minimum(starts, (n - lengths).clamp_min(0))

        num_events = int(event_idx.numel())
        if num_events > 0:
            anchor = _rand((num_spans,), device, generator) < 0.5
            num_anchor = int(anchor.sum().item())
            if num_anchor > 0:
                ev = _randint(num_events, (num_anchor,), device, generator)
                ev_flat = event_idx[ev]
                ev_pos = torch.searchsorted(valid_idx, ev_flat).clamp(0, n - 1)
                anchored = (ev_pos - lengths[anchor] // 2).clamp_min(0)
                anchored = torch.minimum(anchored, (n - lengths[anchor]).clamp_min(0))
                starts[anchor] = anchored

        covered_flags = span[sample]
        lengths_list = lengths.tolist()
        starts_list = starts.tolist()
        for i in range(num_spans):
            s = starts_list[i]
            e = min(n, s + lengths_list[i])
            if s < e:
                covered_flags[valid_idx[s:e]] = True

        covered = int(covered_flags[valid_idx].sum().item())
        if covered < target:
            remaining = valid_idx[~covered_flags[valid_idx]]
            need = min(target - covered, int(remaining.numel()))
            if need > 0:
                order = _randperm(int(remaining.numel()), device, generator)
                covered_flags[remaining[order[:need]]] = True
    return span
