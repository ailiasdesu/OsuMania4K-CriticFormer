"""Dump-aware gated cross-modal attention and novelty/VPC estimation.

This module implements the two central ideas of CriticFormer:

1. GatedCrossAttentionFusion routes each chart token to either an onset-anchored
   percussion branch (real sound) or a groove/kinematic dump branch (sparse or
   sustained sound) using a per-dimension transient gate.
2. NoveltyVPC estimates chart-pattern surprisal from a causal prior and the
   audio-chart information gain from a posterior, which lets the scorer reward
   novel-but-justified patterns instead of treating all surprises as errors.
"""
from __future__ import annotations

from typing import Dict, Optional

import torch
import torch.nn as nn
import torch.nn.functional as F
from einops import rearrange

from models.layers import RMSNorm, windowed_sdpa


def _masked_mean(x: torch.Tensor, mask: Optional[torch.Tensor], eps: float = 1e-6) -> torch.Tensor:
    """Mean over a boolean mask, safe for fully-masked batches."""
    if mask is None:
        return x.mean()
    w = mask.to(dtype=x.dtype)
    denom = w.sum().clamp_min(eps)
    return (x * w).sum() / denom


class MetricalPriorBias(nn.Module):
    """Learned metrical-subdivision compatibility bias.

    The matrix is indexed by (query phase, key phase).  Its initial value is a
    musically motivated prior: strong downbeat subdivisions are more attractive
    as keys, while strong query phases have a slightly sharper preference.  A
    full 9x9 learnable delta lets training discover more specific groove rules.

    Phase ids: 0=1/1, 1=1/2, 2=1/3, 3=1/4, 4=1/6, 5=1/8, 6=1/12, 7=1/16,
    8=Other.
    """

    def __init__(self, num_phases: int = 9, scale: float = 1.0) -> None:
        super().__init__()
        self.num_phases = int(num_phases)
        self.scale = float(scale)
        strength = torch.tensor(
            [1.0, 0.82, 0.58, 0.68, 0.42, 0.34, 0.24, 0.16, 0.08],
            dtype=torch.float32,
        )
        if self.num_phases != 9:
            idx = torch.linspace(1.0, 0.08, self.num_phases)
            strength = idx
        base = (
            0.6 * strength.unsqueeze(0) * torch.ones((self.num_phases, 1))
            + 0.4 * strength.unsqueeze(1) * strength.unsqueeze(0)
        )
        base = base + 0.08 * torch.eye(self.num_phases)
        self.register_buffer("prior", base, persistent=True)
        self.delta = nn.Parameter(torch.zeros(self.num_phases, self.num_phases))

    def matrix(self) -> torch.Tensor:
        return (self.prior + self.delta) * self.scale

    def forward(
        self,
        query_phase: torch.Tensor,
        key_phases: torch.Tensor,
        valid: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        """Compute additive attention bias.

        Args:
            query_phase: [B, T] long phase ids.
            key_phases: [B, T, L] long phase ids for the local window.
            valid: optional [B, T, L] bool.
        Returns:
            [B, 1, T, L] additive logits.
        """
        q = query_phase.clamp(0, self.num_phases - 1)
        k = key_phases.clamp(0, self.num_phases - 1)
        mat = self.matrix()
        bias = mat[q.unsqueeze(-1), k]  # [B,T,L]
        if valid is not None:
            bias = bias.masked_fill(~valid, 0.0)
        return bias.unsqueeze(1)


class TransientAttributionGate(nn.Module):
    """Per-dimension gate g_t in (0,1)^D.

    Inputs are the chart embedding, percussion embedding and raw transient
    features.  The gate approaches 1 for a real audio onset and 0 for a note
    that is present in the chart without a supporting transient (dump).
    """

    def __init__(self, d_model: int, hidden_dim: int = 256, perc_dim: int = 80, dropout: float = 0.1) -> None:
        super().__init__()
        self.norm = RMSNorm(d_model * 2 + perc_dim)
        self.mlp = nn.Sequential(
            nn.Linear(d_model * 2 + perc_dim, hidden_dim),
            nn.GELU(),
            nn.Dropout(float(dropout)),
            nn.Linear(hidden_dim, d_model),
        )

    def forward(
        self,
        chart: torch.Tensor,
        perc: torch.Tensor,
        perc_audio: torch.Tensor,
        attention_mask: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        # chart/perc [B,T,D], perc_audio [B,T,perc_dim]
        x = torch.cat((chart, perc, perc_audio), dim=-1)  # [B,T,2D+perc_dim]
        g = torch.sigmoid(self.mlp(self.norm(x)))          # [B,T,D]
        if attention_mask is not None:
            g = g * attention_mask.to(dtype=g.dtype).unsqueeze(-1)
        return g


class GatedCrossAttentionFusion(nn.Module):
    """Dump-aware gated cross-attention layer.

    Branch A (onset anchored):
        Q = chart, K/V = percussion, local SDPA window.
    Branch B (groove / dump):
        Q = chart, K/V = concat(harmonic, chart), local SDPA window plus a
        learned metrical-subdivision prior bias on the attention logits.
    The two branches are fused with the per-dimension transient gate.
    """

    def __init__(
        self,
        d_model: int,
        n_heads: int,
        window_size: int = 96,
        dropout: float = 0.1,
        metrical_bias_scale: float = 1.0,
        gate_hidden: int = 256,
        num_phases: int = 9,
        perc_dim: int = 80,
        attn_dropout: float = 0.0,
        chunk_size: int = 256,
    ) -> None:
        super().__init__()
        if d_model % n_heads != 0:
            raise ValueError("d_model must be divisible by n_heads")
        self.d_model = int(d_model)
        self.n_heads = int(n_heads)
        self.head_dim = self.d_model // self.n_heads
        self.window_size = int(window_size)
        self.chunk_size = int(chunk_size)
        self.attn_dropout = float(attn_dropout)

        self.norm_chart = RMSNorm(d_model)
        self.norm_perc = RMSNorm(d_model)
        self.norm_harm = RMSNorm(d_model)

        self.q_onset = nn.Linear(d_model, d_model)
        self.k_onset = nn.Linear(d_model, d_model)
        self.v_onset = nn.Linear(d_model, d_model)
        self.out_onset = nn.Linear(d_model, d_model)

        self.q_dump = nn.Linear(d_model, d_model)
        self.k_dump = nn.Linear(2 * d_model, d_model)
        self.v_dump = nn.Linear(2 * d_model, d_model)
        self.out_dump = nn.Linear(d_model, d_model)

        self.metrical_prior = MetricalPriorBias(num_phases=num_phases, scale=metrical_bias_scale)
        self.gate = TransientAttributionGate(d_model, hidden_dim=gate_hidden, perc_dim=perc_dim, dropout=dropout)
        self.norm_out = RMSNorm(d_model)
        self.dropout = nn.Dropout(float(dropout))

    def _local_phase_matrix(
        self,
        phase_id: torch.Tensor,
        window_size: int,
        attention_mask: Optional[torch.Tensor],
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Gather key phases for every query's local window.

        Returns:
            key_phases [B, T, L] and local_valid [B, T, L].
        """
        b, t = phase_id.shape
        w = int(window_size)
        offsets = torch.arange(-w, w + 1, device=phase_id.device)
        idx = torch.arange(t, device=phase_id.device).unsqueeze(1) + offsets.unsqueeze(0)
        local_valid = (idx >= 0) & (idx < t)
        safe = idx.clamp(0, max(0, t - 1))
        flat_safe = safe.reshape(1, -1).expand(b, -1)       # [B,T*L]
        key_phases = torch.gather(phase_id, 1, flat_safe).reshape(b, t, -1)  # [B,T,L]
        if attention_mask is not None:
            mask = attention_mask.bool()
            mask_pad = F.pad(mask.float(), (w, w), value=0.0)
            local_mask = mask_pad.unfold(1, 2 * w + 1, 1).bool()
            local_valid = local_valid.unsqueeze(0) & local_mask
        else:
            local_valid = local_valid.unsqueeze(0).expand(b, -1, -1)
        return key_phases, local_valid

    def forward(
        self,
        chart: torch.Tensor,
        perc: torch.Tensor,
        harm: torch.Tensor,
        perc_audio: torch.Tensor,
        phase_id: torch.Tensor,
        attention_mask: Optional[torch.Tensor] = None,
    ) -> Dict[str, torch.Tensor]:
        # chart/perc/harm [B,T,D], perc_audio [B,T,80], phase_id [B,T]
        if chart.dim() != 3:
            raise ValueError("chart must be [B,T,D]")
        b, t, d = chart.shape
        h = self.n_heads
        mask = None if attention_mask is None else attention_mask.bool()

        chart_n = self.norm_chart(chart)
        perc_n = self.norm_perc(perc)
        harm_n = self.norm_harm(harm)

        # ---------------- Branch A: onset-anchored percussion attention -------
        q_a = rearrange(self.q_onset(chart_n), "b t (h d) -> b h t d", h=h)
        k_a = rearrange(self.k_onset(perc_n), "b t (h d) -> b h t d", h=h)
        v_a = rearrange(self.v_onset(perc_n), "b t (h d) -> b h t d", h=h)
        onset_ctx = windowed_sdpa(
            q_a,
            k_a,
            v_a,
            window_size=self.window_size,
            key_padding_mask=mask,
            chunk_size=self.chunk_size,
            dropout_p=self.attn_dropout if self.training else 0.0,
        )
        onset_ctx = rearrange(onset_ctx, "b h t d -> b t (h d)")
        h_onset = self.dropout(self.out_onset(onset_ctx))

        # ---------------- Branch B: groove / dump attention ------------------
        kv_in = torch.cat((harm_n, chart_n), dim=-1)  # [B,T,2D]
        q_b = rearrange(self.q_dump(chart_n), "b t (h d) -> b h t d", h=h)
        k_b = rearrange(self.k_dump(kv_in), "b t (h d) -> b h t d", h=h)
        v_b = rearrange(self.v_dump(kv_in), "b t (h d) -> b h t d", h=h)
        key_phases, local_valid = self._local_phase_matrix(phase_id, self.window_size, mask)
        metrical_bias = self.metrical_prior(phase_id, key_phases, local_valid)
        dump_ctx = windowed_sdpa(
            q_b,
            k_b,
            v_b,
            window_size=self.window_size,
            key_padding_mask=mask,
            attn_bias=metrical_bias,
            chunk_size=self.chunk_size,
            dropout_p=self.attn_dropout if self.training else 0.0,
        )
        dump_ctx = rearrange(dump_ctx, "b h t d -> b t (h d)")
        h_dump = self.dropout(self.out_dump(dump_ctx))

        # ---------------- Transient gate + gated fusion ----------------------
        gate = self.gate(chart, perc, perc_audio, mask)  # [B,T,D]
        fused = chart + gate * h_onset + (1.0 - gate) * h_dump
        fused = self.norm_out(fused)  # [B,T,D]
        return {
            "fused": fused,
            "gate": gate,
            "gate_scalar": gate.mean(dim=-1),
            "onset_repr": h_onset,
            "dump_repr": h_dump,
        }


# ---------------------------------------------------------------------------
# Variational predictive coding / novelty estimator
# ---------------------------------------------------------------------------
class CausalPriorPredictor(nn.Module):
    """Predict S_t from chart tokens strictly before t.

    The shift-by-one plus left-padded 1-D convolutions make the receptive field
    strictly causal.  A learned start token handles t=0.
    """

    def __init__(
        self,
        d_model: int,
        hidden_dim: int = 256,
        kernel_size: int = 5,
        num_columns: int = 4,
        num_states: int = 5,
        dropout: float = 0.1,
    ) -> None:
        super().__init__()
        self.num_columns = int(num_columns)
        self.num_states = int(num_states)
        self.kernel_size = int(kernel_size)
        self.start = nn.Parameter(torch.zeros(d_model))
        self.in_norm = RMSNorm(d_model)
        self.conv1 = nn.Conv1d(d_model, hidden_dim, kernel_size, padding=0)
        self.conv2 = nn.Conv1d(hidden_dim, hidden_dim, kernel_size, padding=0)
        self.norm = RMSNorm(hidden_dim)
        self.dropout = nn.Dropout(float(dropout))
        self.head = nn.Linear(hidden_dim, self.num_columns * self.num_states)

    def _causal_conv(self, x: torch.Tensor, conv: nn.Conv1d) -> torch.Tensor:
        # x [B,D,T]
        pad = self.kernel_size - 1
        x = F.pad(x, (pad, 0))
        return F.gelu(conv(x))

    def forward(self, chart: torch.Tensor, attention_mask: Optional[torch.Tensor] = None) -> Dict[str, torch.Tensor]:
        # chart [B,T,D]
        b, t, d = chart.shape
        if t == 0:
            hidden = chart.new_zeros((b, 0, self.conv1.out_channels))
            logits = chart.new_zeros((b, 0, self.num_columns, self.num_states))
            return {"logits": logits, "hidden": hidden}
        prev = torch.cat((self.start.reshape(1, 1, d).expand(b, 1, -1), chart[:, :-1]), dim=1)
        if attention_mask is not None:
            prev_mask = torch.ones((b, t), dtype=torch.bool, device=chart.device)
            prev_mask[:, 1:] = attention_mask[:, :-1].bool()
            prev = torch.where(prev_mask.unsqueeze(-1), prev, self.start.reshape(1, 1, d))
        x = self.in_norm(prev)                       # [B,T,D]
        x = x.transpose(1, 2)                        # [B,D,T]
        x = self._causal_conv(x, self.conv1)          # [B,Hid,T]
        x = self._causal_conv(self.dropout(x), self.conv2)
        x = self.norm(x.transpose(1, 2))             # [B,T,Hid]
        hidden = x
        logits = self.head(self.dropout(x)).reshape(b, t, self.num_columns, self.num_states)
        return {"logits": logits, "hidden": hidden}


class PosteriorPredictor(nn.Module):
    """Predict S_t from chart context plus the current audio embedding."""

    def __init__(
        self,
        d_model: int,
        prior_hidden: int = 256,
        num_columns: int = 4,
        num_states: int = 5,
        dropout: float = 0.1,
    ) -> None:
        super().__init__()
        self.num_columns = int(num_columns)
        self.num_states = int(num_states)
        self.net = nn.Sequential(
            RMSNorm(prior_hidden + 2 * d_model),
            nn.Linear(prior_hidden + 2 * d_model, prior_hidden),
            nn.GELU(),
            nn.Dropout(float(dropout)),
            nn.Linear(prior_hidden, self.num_columns * self.num_states),
        )

    def forward(self, prior_hidden: torch.Tensor, perc: torch.Tensor, harm: torch.Tensor) -> torch.Tensor:
        # prior_hidden [B,T,H], perc/harm [B,T,D] -> [B,T,4,5]
        b, t, _ = prior_hidden.shape
        audio = torch.cat((perc, harm), dim=-1)
        x = torch.cat((prior_hidden, audio), dim=-1)
        return self.net(x).reshape(b, t, self.num_columns, self.num_states)


class NoveltyVPC(nn.Module):
    """Variational predictive coding head for novelty / information gain.

    Prior:      p(S_t | E_chart(<t))
    Posterior:  q(S_t | E_chart(<t), E_perc(t), E_harm(t))

    The loss is prior_ce + posterior_ce + kl_weight * KL(q || p).  During
    inference without labels, surprisal is the prior entropy and information
    gain is the expected KL(q || p).
    """

    def __init__(
        self,
        d_model: int,
        hidden_dim: int = 256,
        kernel_size: int = 5,
        kl_weight: float = 0.1,
        num_columns: int = 4,
        num_states: int = 5,
        dropout: float = 0.1,
        temperature: float = 1.0,
        prior_dropout: float = 0.0,
    ) -> None:
        super().__init__()
        self.kl_weight = float(kl_weight)
        self.prior_dropout = max(0.0, min(1.0, float(prior_dropout)))
        self.num_columns = int(num_columns)
        self.num_states = int(num_states)
        self.temperature = max(float(temperature), 1e-3)
        self.prior = CausalPriorPredictor(
            d_model=d_model,
            hidden_dim=hidden_dim,
            kernel_size=kernel_size,
            num_columns=num_columns,
            num_states=num_states,
            dropout=dropout,
        )
        self.posterior = PosteriorPredictor(
            d_model=d_model,
            prior_hidden=hidden_dim,
            num_columns=num_columns,
            num_states=num_states,
            dropout=dropout,
        )
        self.audio_only = nn.Sequential(
            RMSNorm(2 * int(d_model)),
            nn.Linear(2 * int(d_model), int(hidden_dim)),
            nn.GELU(),
            nn.Dropout(float(dropout)),
            nn.Linear(int(hidden_dim), self.num_columns * self.num_states),
        )

    def _logits_to_logp(self, logits: torch.Tensor) -> torch.Tensor:
        return F.log_softmax(logits / self.temperature, dim=-1)

    def forward(
        self,
        chart: torch.Tensor,
        perc: torch.Tensor,
        harm: torch.Tensor,
        targets: Optional[torch.Tensor] = None,
        attention_mask: Optional[torch.Tensor] = None,
    ) -> Dict[str, torch.Tensor]:
        # chart/perc/harm [B,T,D]; targets [B,T,4]
        prior_out = self.prior(chart, attention_mask)
        prior_logits = prior_out["logits"]               # [B,T,4,5]
        posterior_hidden = prior_out["hidden"]
        if self.training and self.prior_dropout > 0.0:
            # Force the posterior to rely on audio for some samples.  Without
            # this, the posterior can simply copy the chart prior and KL
            # collapses to ~0.
            keep = (torch.rand(
                (posterior_hidden.shape[0], 1, 1),
                device=posterior_hidden.device,
                dtype=posterior_hidden.dtype,
            ) >= self.prior_dropout).to(posterior_hidden.dtype)
            posterior_hidden = posterior_hidden * keep
        posterior_logits = self.posterior(posterior_hidden, perc, harm)
        audio_only_logits = self.audio_only(torch.cat((perc, harm), dim=-1)).reshape(
            posterior_logits.shape[0], posterior_logits.shape[1],
            self.num_columns, self.num_states,
        )
        log_p = self._logits_to_logp(prior_logits)        # [B,T,4,5]
        log_q = self._logits_to_logp(posterior_logits)
        p = log_p.exp()
        q = log_q.exp()
        mask = attention_mask.bool() if attention_mask is not None else None

        kl_per_col = (q * (log_q - log_p)).sum(dim=-1).clamp_min(0.0)  # [B,T,4]
        kl_ts = kl_per_col.mean(dim=-1)                                # [B,T]

        if targets is not None:
            tgt = targets.long().clamp(0, self.num_states - 1)          # [B,T,4]
            logp_t = torch.gather(log_p, -1, tgt.unsqueeze(-1)).squeeze(-1)
            logq_t = torch.gather(log_q, -1, tgt.unsqueeze(-1)).squeeze(-1)
            nll_prior_col = -logp_t
            nll_post_col = -logq_t
            prior_ce = _masked_mean(nll_prior_col.mean(dim=-1), mask)
            posterior_ce = _masked_mean(nll_post_col.mean(dim=-1), mask)
            surprisal = _masked_mean(nll_prior_col, mask.unsqueeze(-1) if mask is not None else None)
            surprisal_ts = nll_prior_col.mean(dim=-1)
            info_gain_ts = (logq_t - logp_t).mean(dim=-1)
            info_gain = _masked_mean(info_gain_ts, mask)
        else:
            ent_p = -(p * log_p).sum(dim=-1)                            # [B,T,4]
            surprisal_ts = ent_p.mean(dim=-1)
            info_gain_ts = kl_ts
            surprisal = _masked_mean(surprisal_ts, mask)
            info_gain = _masked_mean(info_gain_ts, mask)
            prior_ce = surprisal
            posterior_ce = surprisal
        kl = _masked_mean(kl_ts, mask)
        loss = prior_ce + posterior_ce + self.kl_weight * kl

        if mask is not None:
            surprisal_ts = surprisal_ts * mask.to(dtype=surprisal_ts.dtype)
            info_gain_ts = info_gain_ts * mask.to(dtype=info_gain_ts.dtype)
        novelty_context = torch.tanh(torch.stack((surprisal_ts, info_gain_ts), dim=-1) / 4.0)
        return {
            "prior_logits": prior_logits,
            "posterior_logits": posterior_logits,
            "audio_only_logits": audio_only_logits,
            "surprisal": surprisal_ts,
            "info_gain": info_gain_ts,
            "novelty_context": novelty_context,
            "loss": loss,
            "prior_ce": prior_ce,
            "posterior_ce": posterior_ce,
            "kl": kl,
        }
