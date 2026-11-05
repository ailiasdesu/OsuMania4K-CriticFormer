"""Output heads and critique decoders for OsuMania4K-CriticFormer.

This module implements CONTRACTS.md section 8 exactly:

    ScoreHead                  -- heteroscedastic rubric scores via learned-query MHA pooling
    AnomalyHead                -- per-bar corruption/anomaly logits
    StateReconstructionHead    -- span-MCM reconstruction logits [B,T,4,5]
    AccentWeightHead           -- positive, mask-safe physical accent weight [B,T]
    PerceiverResampler         -- [B,T,D] -> learned prefix [B,n_latents,D]
    CritiqueDecoder            -- local causal+ cross-attention LM decoder (SDPA),
                                  or lazily loaded Qwen2.5-1.5B-Instruct + LoRA
    QwenCritiqueBackend        -- optional lazy HF/PEFT backend for CritiqueDecoder
    format_critique_snippet    -- "[mm:ss:mmm | Dimension] text" helper

Design rules enforced throughout:
  * every attention call goes through F.scaled_dot_product_attention; the
    deprecated multi_head_attention_forward API is never used,
  * masking is NaN-safe: rows whose entire key set is padding produce exactly zero
    attention output instead of softmax(NaN), so variable-length batches and fully
    padded batch elements stay finite,
  * bf16/fp16 safety: RMSNorm already accumulates in fp32, log_var is clamped and
    variance-like quantities are produced by sigmoid/softplus rather than raw exp,
  * all constructors accept **kwargs and consume common config aliases
    (e.g. pooling_queries, perceiver_latents, anomaly_hidden) so that the model
    config can be splatted defensively during integration.

Tensor convention: batch-first; B batch, T padded time steps, M bars, D = d_model,
C = 4 columns, S = 5 state categories.
"""

from __future__ import annotations

import math
import warnings
from typing import Any, Mapping, Optional, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F
from einops import rearrange, repeat

try:  # normal package import from the project root (from models.heads import ...)
    from .layers import RMSNorm, SwiGLU
except ImportError:  # pragma: no cover - direct script execution fallback
    from models.layers import RMSNorm, SwiGLU


__all__ = [
    "ScoreHead",
    "AnomalyHead",
    "StateReconstructionHead",
    "AccentWeightHead",
    "PerceiverResampler",
    "CritiqueDecoder",
    "QwenCritiqueBackend",
    "format_critique_snippet",
]


_NUM_COLUMNS = 4
_IGNORE_INDEX = -100


# ---------------------------------------------------------------------------
# Small shared helpers
# ---------------------------------------------------------------------------
def _alias(value: Any, kwargs: dict, *names: str) -> Any:
    """Pop the first present alias from kwargs and return it (config plumbing)."""
    for name in names:
        if name in kwargs:
            value = kwargs.pop(name)
    return value


def _masked_sdpa(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    key_valid: Optional[torch.Tensor] = None,
    dropout_p: float = 0.0,
) -> torch.Tensor:
    """Scaled dot-product attention with a NaN-safe boolean key mask.

    Args:
        q:                  [B, H, Q, head_dim] queries.
        k, v:               [B, H, K, head_dim] keys / values.
        key_valid:          optional bool tensor, True for keys that may be
                            attended. Accepted shapes: [B, K] (shared by every
                            query), [B, Q, K], or [B, 1, Q, K] (causal masks,
                            broadcast across the head dimension).
        dropout_p:          attention dropout probability (0.0 at eval time).
    Returns:
        [B, H, Q, head_dim] output, always finite. Query rows with no valid key
        return exactly zero instead of NaN.

    Implementation note: SDPA's softmax over an all-(-inf) / all-False row would
    produce NaN. Those rows are temporarily allowed to attend to every key (a
    finite mathematical no-op because the result is multiplied by 0 afterwards).
    """
    if q.dim() != 4 or k.dim() != 4 or v.dim() != 4:
        raise ValueError(
            f"_masked_sdpa expects q/k/v [B,H,T,D], got {tuple(q.shape)} "
            f"{tuple(k.shape)} {tuple(v.shape)}"
        )
    b, h, qlen, head_dim = q.shape
    klen = k.shape[2]
    if klen == 0 or qlen == 0:
        # SDPA has no well-defined empty-key path; zero output is the correct limit.
        return q.new_zeros((b, h, qlen, head_dim))

    p = float(dropout_p) if torch.is_grad_enabled() else 0.0
    if key_valid is None:
        return F.scaled_dot_product_attention(
            q, k, v, attn_mask=None, dropout_p=p, is_causal=False
        )

    valid = key_valid.to(device=q.device).bool()
    if valid.dim() == 2:
        valid = valid.unsqueeze(1)                      # [B, 1, K]
    elif valid.dim() == 4:
        # [B, 1, Q, K]: a causal/padding mask broadcastable across heads.
        if valid.shape[1] != 1:
            raise ValueError(
                "4D key_valid must have a singleton head dimension [B,1,Q,K], "
                f"got {tuple(valid.shape)}"
            )
        valid = valid[:, 0]                             # [B, Q, K]
    if valid.dim() != 3:
        raise ValueError(
            "key_valid must be [B,K], [B,Q,K] or [B,1,Q,K], "
            f"got {tuple(valid.shape)}"
        )
    if valid.shape[0] != b or valid.shape[2] != klen:
        raise ValueError(
            f"key_valid {tuple(valid.shape)} incompatible with q {tuple(q.shape)} "
            f"and k {tuple(k.shape)}"
        )
    if valid.shape[1] not in (1, qlen):
        raise ValueError(
            f"key_valid query dimension must be 1 or {qlen}, got {valid.shape[1]}"
        )

    has_key = valid.any(dim=-1)                         # [B, Q_eff]
    # [B, 1, Q_eff, K]; True = keep. Empty rows get an all-True fallback mask.
    mask = valid.unsqueeze(1) | (~has_key)[:, None, :, None]
    out = F.scaled_dot_product_attention(
        q, k, v, attn_mask=mask, dropout_p=p, is_causal=False
    )
    return out * has_key.to(dtype=out.dtype)[:, None, :, None]


# ---------------------------------------------------------------------------
# Score head: learned-query multi-head attention pooling + heteroscedastic MLP
# ---------------------------------------------------------------------------
class _MultiHeadAttentionPooling(nn.Module):
    """Pool a variable-length token sequence with learned queries (SDPA).

    Args:
        d_model:   token width D.
        n_queries: number of learned pooling queries.
        n_heads:   attention heads (must divide d_model).
        dropout:   output dropout.
        attn_dropout: attention dropout inside SDPA.
    Shape:
        x       [B, T, D]
        mask    [B, T] bool, True = valid token (None = all valid)
        pooled  [B, D] (mean over query outputs; zero for fully padded rows)
        query_outputs [B, n_queries, D]
    """

    def __init__(
        self,
        d_model: int,
        n_queries: int = 8,
        n_heads: int = 4,
        dropout: float = 0.0,
        attn_dropout: float = 0.0,
    ) -> None:
        super().__init__()
        if n_heads <= 0:
            raise ValueError(f"n_heads must be positive, got {n_heads}")
        if d_model % n_heads != 0:
            raise ValueError(f"d_model={d_model} must be divisible by n_heads={n_heads}")
        self.d_model = int(d_model)
        self.n_queries = int(n_queries)
        self.n_heads = int(n_heads)
        self.head_dim = self.d_model // self.n_heads
        self.attn_dropout = float(attn_dropout)

        # Learned queries, small init to keep early attention logits mild.
        self.queries = nn.Parameter(
            torch.randn(self.n_queries, self.d_model) / math.sqrt(self.d_model)
        )
        self.query_norm = RMSNorm(self.d_model)
        self.token_norm = RMSNorm(self.d_model)
        self.q_proj = nn.Linear(self.d_model, self.d_model, bias=False)
        self.k_proj = nn.Linear(self.d_model, self.d_model, bias=False)
        self.v_proj = nn.Linear(self.d_model, self.d_model, bias=False)
        self.out_proj = nn.Linear(self.d_model, self.d_model)
        self.dropout = nn.Dropout(float(dropout))

    def forward(
        self,
        x: torch.Tensor,
        mask: Optional[torch.Tensor] = None,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        if x.dim() != 3 or x.shape[-1] != self.d_model:
            raise ValueError(
                f"MHA pooling expected x [B,T,{self.d_model}], got {tuple(x.shape)}"
            )
        b, t, _ = x.shape
        h = self.n_heads
        if b == 0:
            return (
                x.new_zeros((0, self.d_model)),
                x.new_zeros((0, self.n_queries, self.d_model)),
            )
        if t == 0:
            return (
                x.new_zeros((b, self.d_model)),
                x.new_zeros((b, self.n_queries, self.d_model)),
            )

        valid: Optional[torch.Tensor] = None
        if mask is not None:
            if mask.shape != (b, t):
                raise ValueError(f"mask must be [B,T]={b, t}, got {tuple(mask.shape)}")
            valid = mask.to(device=x.device).bool()
            if not bool(valid.any()):                       # whole batch padded
                return (
                    x.new_zeros((b, self.d_model)),
                    x.new_zeros((b, self.n_queries, self.d_model)),
                )

        tokens = self.token_norm(x)
        keys = rearrange(self.k_proj(tokens), "b t (h e) -> b h t e", h=h)
        values = rearrange(self.v_proj(tokens), "b t (h e) -> b h t e", h=h)

        queries = repeat(
            self.queries.to(dtype=x.dtype, device=x.device), "nq d -> b nq d", b=b
        )
        queries = rearrange(
            self.q_proj(self.query_norm(queries)), "b nq (h e) -> b h nq e", h=h
        )

        attn = _masked_sdpa(
            queries,
            keys,
            values,
            key_valid=valid,
            dropout_p=self.attn_dropout if self.training else 0.0,
        )                                                # [B, H, nq, head_dim]
        attn = rearrange(attn, "b h nq e -> b nq (h e)")  # [B, nq, D]
        attn = self.dropout(self.out_proj(attn))          # [B, nq, D]
        if valid is not None:
            row_ok = valid.any(dim=1)                     # [B]
            attn = attn * row_ok.to(dtype=attn.dtype)[:, None, None]
        pooled = attn.mean(dim=1)                         # [B, D]
        return pooled, attn


class ScoreHead(nn.Module):
    """Five-dimension heteroscedastic score head (CONTRACTS.md section 8).

    A bank of learned queries performs multi-head attention pooling over the fused
    token sequence (padded tokens masked out, SDPA), the pooled vector is mapped by
    an RMSNorm+GELU MLP to 2 * score_dim raw outputs and split into:

        scores  = 10 * sigmoid(raw_score)                in (0, 10)
        log_var = clamp(raw_logvar, logvar_min, logvar_max)

    Args:
        d_model:    token width D.
        score_dim:  number of rubric dimensions (5).
        n_queries:  learned pooling queries (config pooling_queries).
        n_heads:    pooling attention heads (config pooling_heads).
        dropout:    MLP / attention-output dropout.
        logvar_min: lower clamp for predicted log variance (config -6.0).
        logvar_max: upper clamp for predicted log variance (config 3.0).
        **kwargs:   defensive config aliases: pooling_queries, pooling_heads,
                    num_scores, score_logvar_min, score_logvar_max,
                    d_ff / mlp_hidden (MLP width), attn_dropout.
    Shape:
        x [B, T, D], mask [B, T] | None
        -> dict(scores [B,5] in [0,10], log_var [B,5] in [min,max], pooled [B,D])
    """

    def __init__(
        self,
        d_model: int,
        score_dim: int = 5,
        n_queries: int = 8,
        n_heads: int = 4,
        dropout: float = 0.1,
        logvar_min: float = -6.0,
        logvar_max: float = 3.0,
        **kwargs: Any,
    ) -> None:
        super().__init__()
        d_model = int(d_model)
        score_dim = int(_alias(score_dim, kwargs, "num_scores", "n_scores"))
        n_queries = int(_alias(n_queries, kwargs, "pooling_queries"))
        n_heads = int(_alias(n_heads, kwargs, "pooling_heads"))
        dropout = float(_alias(dropout, kwargs, "head_dropout"))
        logvar_min = float(_alias(logvar_min, kwargs, "score_logvar_min"))
        logvar_max = float(_alias(logvar_max, kwargs, "score_logvar_max"))
        attn_dropout = float(kwargs.pop("attn_dropout", 0.0))
        if "d_ff" in kwargs:
            mlp_hidden = int(kwargs.pop("d_ff"))
        elif "mlp_hidden" in kwargs:
            mlp_hidden = int(kwargs.pop("mlp_hidden"))
        else:
            mlp_hidden = max(4 * d_model, 32)
        kwargs.clear()  # remaining keys are other heads' config entries: ignore

        if score_dim <= 0:
            raise ValueError(f"score_dim must be positive, got {score_dim}")
        if logvar_min >= logvar_max:
            raise ValueError(
                f"logvar_min={logvar_min} must be smaller than logvar_max={logvar_max}"
            )

        self.d_model = d_model
        self.score_dim = score_dim
        self.logvar_min = logvar_min
        self.logvar_max = logvar_max
        self.score_scale = 10.0

        self.pooling = _MultiHeadAttentionPooling(
            d_model=d_model,
            n_queries=n_queries,
            n_heads=n_heads,
            dropout=dropout,
            attn_dropout=attn_dropout,
        )
        self.mlp = nn.Sequential(
            RMSNorm(d_model),
            nn.Linear(d_model, mlp_hidden),
            nn.GELU(),
            nn.Dropout(float(dropout)),
            nn.Linear(mlp_hidden, 2 * score_dim),
        )

    def forward(
        self,
        x: torch.Tensor,
        mask: Optional[torch.Tensor] = None,
    ) -> dict:
        # x [B,T,D] -> pooled [B,D] -> raw [B,2*score_dim]
        pooled, _ = self.pooling(x, mask)
        raw = self.mlp(pooled)
        raw_scores = raw[..., : self.score_dim]
        raw_logvar = raw[..., self.score_dim :]
        scores = self.score_scale * torch.sigmoid(raw_scores)       # [B,5] in (0,10)
        log_var = torch.clamp(raw_logvar, self.logvar_min, self.logvar_max)  # [B,5]
        return {"scores": scores, "log_var": log_var, "pooled": pooled}


# ---------------------------------------------------------------------------
# Per-bar anomaly head
# ---------------------------------------------------------------------------
class AnomalyHead(nn.Module):
    """Per-bar corruption/anomaly logit head.

    Args:
        d_model:    bar-summary width D.
        hidden_dim: MLP width (config anomaly_hidden).
        dropout:    MLP dropout.
    Shape:
        bar_summaries [B, M, D], bar_mask [B, M] | None -> logits [B, M]
    Note:
        Padded bars are forced to logit 0.0 for deterministic outputs; the binary
        focal loss must still use bar_mask so that they never contribute.
    """

    def __init__(
        self,
        d_model: int,
        hidden_dim: int = 256,
        dropout: float = 0.1,
        **kwargs: Any,
    ) -> None:
        super().__init__()
        d_model = int(d_model)
        hidden_dim = int(_alias(hidden_dim, kwargs, "anomaly_hidden", "mlp_hidden"))
        dropout = float(_alias(dropout, kwargs, "head_dropout"))
        kwargs.clear()

        self.d_model = d_model
        self.hidden_dim = hidden_dim
        self.norm = RMSNorm(d_model)
        self.mlp = nn.Sequential(
            nn.Linear(d_model, hidden_dim),
            nn.GELU(),
            nn.Dropout(float(dropout)),
            nn.Linear(hidden_dim, 1),
        )

    def forward(
        self,
        bar_summaries: torch.Tensor,
        bar_mask: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        if bar_summaries.dim() != 3 or bar_summaries.shape[-1] != self.d_model:
            raise ValueError(
                f"AnomalyHead expected [B,M,{self.d_model}], got {tuple(bar_summaries.shape)}"
            )
        b, m, _ = bar_summaries.shape
        logits = self.mlp(self.norm(bar_summaries)).squeeze(-1)     # [B, M]
        if bar_mask is not None:
            valid = bar_mask.to(device=bar_summaries.device).bool()
            if valid.shape != (b, m):
                raise ValueError(f"bar_mask must be [B,M]={b, m}, got {tuple(valid.shape)}")
            logits = logits.masked_fill(~valid, 0.0)
        return logits


# ---------------------------------------------------------------------------
# Span-MCM state reconstruction head / stage-2 accent weight head
# ---------------------------------------------------------------------------
class StateReconstructionHead(nn.Module):
    """Linear state-reconstruction head for span masked chart modelling.

    Args:
        d_model:    fused token width D.
        num_states: state categories S (5: empty, tap, LN head/body/tail).
    Shape:
        x [B, T, D] -> logits [B, T, 4, 5]
    """

    def __init__(self, d_model: int, num_states: int = 5, **kwargs: Any) -> None:
        super().__init__()
        d_model = int(d_model)
        num_states = int(_alias(num_states, kwargs, "state_categories"))
        num_columns = int(kwargs.pop("num_columns", _NUM_COLUMNS))
        kwargs.clear()
        if num_states <= 0 or num_columns <= 0:
            raise ValueError("num_states and num_columns must be positive")
        self.d_model = d_model
        self.num_states = num_states
        self.num_columns = num_columns
        self.norm = RMSNorm(d_model)
        self.proj = nn.Linear(d_model, num_columns * num_states)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if x.dim() != 3 or x.shape[-1] != self.d_model:
            raise ValueError(
                f"StateReconstructionHead expected [B,T,{self.d_model}], got {tuple(x.shape)}"
            )
        # [B,T,D] -> [B,T,4*S] -> [B,T,4,S]
        logits = self.proj(self.norm(x))
        return rearrange(
            logits,
            "b t (c s) -> b t c s",
            c=self.num_columns,
            s=self.num_states,
        )


class AccentWeightHead(nn.Module):
    """Positive, mask-safe physical accent weight head (stage 2).

    weight = softplus(MLP(RMSNorm(x))) is strictly positive, and padded time
    steps are multiplied by 0 so that a masked batch never contributes fake accents.

    Args:
        d_model:    token width D.
        hidden_dim: MLP width (config alias accent_hidden).
    Shape:
        x [B, T, D], mask [B, T] | None -> weight [B, T] >= 0
    """

    def __init__(
        self,
        d_model: int,
        hidden_dim: int = 128,
        dropout: float = 0.0,
        **kwargs: Any,
    ) -> None:
        super().__init__()
        d_model = int(d_model)
        hidden_dim = int(_alias(hidden_dim, kwargs, "accent_hidden", "mlp_hidden"))
        dropout = float(_alias(dropout, kwargs, "head_dropout"))
        kwargs.clear()
        self.d_model = d_model
        self.hidden_dim = hidden_dim
        self.norm = RMSNorm(d_model)
        self.dropout = nn.Dropout(float(dropout))
        self.mlp = nn.Sequential(
            nn.Linear(d_model, hidden_dim),
            nn.GELU(),
            nn.Linear(hidden_dim, 1),
        )

    def forward(
        self,
        x: torch.Tensor,
        mask: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        if x.dim() != 3 or x.shape[-1] != self.d_model:
            raise ValueError(
                f"AccentWeightHead expected [B,T,{self.d_model}], got {tuple(x.shape)}"
            )
        b, t, _ = x.shape
        raw = self.mlp(self.dropout(self.norm(x))).squeeze(-1)       # [B, T]
        weight = F.softplus(raw)                                     # > 0
        if mask is not None:
            valid = mask.to(device=x.device).bool()
            if valid.shape != (b, t):
                raise ValueError(f"mask must be [B,T]={b, t}, got {tuple(valid.shape)}")
            weight = weight * valid.to(dtype=weight.dtype)           # exact 0 on padding
        return weight


# ---------------------------------------------------------------------------
# Attention primitives shared by the perceiver and the local critique decoder
# ---------------------------------------------------------------------------
class _SelfAttention(nn.Module):
    """Multi-head self attention through SDPA.

    Shape:
        x [B, T, D] -> [B, T, D]
    key_valid may be [B, T] (padding), [B, T, T], or [B, 1, T, T]
    (causal + padding mask, broadcast across heads).
    """

    def __init__(self, d_model: int, n_heads: int, attn_dropout: float = 0.0) -> None:
        super().__init__()
        if d_model % n_heads != 0:
            raise ValueError(f"d_model={d_model} must be divisible by n_heads={n_heads}")
        self.d_model = int(d_model)
        self.n_heads = int(n_heads)
        self.head_dim = self.d_model // self.n_heads
        self.attn_dropout = float(attn_dropout)
        self.qkv = nn.Linear(self.d_model, 3 * self.d_model, bias=False)
        self.out_proj = nn.Linear(self.d_model, self.d_model)

    def forward(
        self,
        x: torch.Tensor,
        key_valid: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        b, t, d = x.shape
        if t == 0:
            return x.new_zeros((b, 0, d))
        qkv = rearrange(
            self.qkv(x), "b t (three h e) -> three b h t e", three=3, h=self.n_heads
        )
        out = _masked_sdpa(
            qkv[0],
            qkv[1],
            qkv[2],
            key_valid=key_valid,
            dropout_p=self.attn_dropout if self.training else 0.0,
        )                                                        # [B,H,T,hd]
        out = rearrange(out, "b h t e -> b t (h e)")             # [B,T,D]
        return self.out_proj(out)


class _CrossAttention(nn.Module):
    """Multi-head cross attention (SDPA) with an internal memory RMSNorm.

    Shape:
        queries [B, Q, D], memory [B, M, D], memory_valid [B, M] | None
        -> [B, Q, D]
    """

    def __init__(self, d_model: int, n_heads: int, attn_dropout: float = 0.0) -> None:
        super().__init__()
        if d_model % n_heads != 0:
            raise ValueError(f"d_model={d_model} must be divisible by n_heads={n_heads}")
        self.d_model = int(d_model)
        self.n_heads = int(n_heads)
        self.head_dim = self.d_model // self.n_heads
        self.attn_dropout = float(attn_dropout)
        self.memory_norm = RMSNorm(self.d_model)
        self.q_proj = nn.Linear(self.d_model, self.d_model, bias=False)
        self.kv_proj = nn.Linear(self.d_model, 2 * self.d_model, bias=False)
        self.out_proj = nn.Linear(self.d_model, self.d_model)

    def forward(
        self,
        queries: torch.Tensor,
        memory: torch.Tensor,
        memory_valid: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        b, q_len, d = queries.shape
        m_len = memory.shape[1]
        if q_len == 0:
            return queries.new_zeros((b, 0, d))
        if m_len == 0:
            # No memory: the cross-attention residual contributes nothing.
            return queries.new_zeros((b, q_len, d))
        q = rearrange(self.q_proj(queries), "b q (h e) -> b h q e", h=self.n_heads)
        kv = rearrange(
            self.kv_proj(self.memory_norm(memory)),
            "b m (two h e) -> two b h m e",
            two=2,
            h=self.n_heads,
        )
        out = _masked_sdpa(
            q,
            kv[0],
            kv[1],
            key_valid=memory_valid,
            dropout_p=self.attn_dropout if self.training else 0.0,
        )                                                        # [B,H,Q,hd]
        out = rearrange(out, "b h q e -> b q (h e)")             # [B,Q,D]
        return self.out_proj(out)


# ---------------------------------------------------------------------------
# Perceiver resampler: fixed-size learned prefix from a long token sequence
# ---------------------------------------------------------------------------
class _PerceiverLayer(nn.Module):
    """One perceiver layer = cross-attn -> latent self-attn -> SwiGLU FFN."""

    def __init__(
        self,
        d_model: int,
        n_heads: int,
        d_ff: int,
        dropout: float,
        attn_dropout: float = 0.0,
    ) -> None:
        super().__init__()
        self.norm_cross = RMSNorm(d_model)
        self.cross = _CrossAttention(d_model, n_heads, attn_dropout=attn_dropout)
        self.norm_self = RMSNorm(d_model)
        self.self_attn = _SelfAttention(d_model, n_heads, attn_dropout=attn_dropout)
        self.norm_ff = RMSNorm(d_model)
        self.ff = SwiGLU(d_model, d_ff, dropout=dropout)
        self.dropout = nn.Dropout(float(dropout))

    def forward(
        self,
        latents: torch.Tensor,
        memory: torch.Tensor,
        memory_valid: Optional[torch.Tensor],
    ) -> torch.Tensor:
        # latents [B,N,D]; memory [B,T,D]
        latents = latents + self.dropout(
            self.cross(self.norm_cross(latents), memory, memory_valid)
        )
        latents = latents + self.dropout(self.self_attn(self.norm_self(latents)))
        latents = latents + self.dropout(self.ff(self.norm_ff(latents)))
        return latents


class PerceiverResampler(nn.Module):
    """Compress [B,T,D] into n_latents learned prefix tokens.

    n_layers perceiver layers, each with one cross-attention (SDPA over the
    padded token sequence) and one latent self-attention; FFN is SwiGLU. All
    normalisation is RMSNorm from models.layers.

    Args:
        d_model:   token width D.
        n_latents: number of learned latents (config perceiver_latents, 64).
        n_layers:  number of layers (config perceiver_layers, 2).
        n_heads:   attention heads (config perceiver_heads, 8).
        d_ff:      SwiGLU width (config perceiver_ff, 1024).
        dropout:   residual/MLP dropout.
        **kwargs:  defensive config aliases perceiver_latents,
                   perceiver_layers, perceiver_heads, perceiver_ff,
                   num_latents / num_layers / heads / ffn_dim.
    Shape:
        x [B,T,D], mask [B,T] | None -> prefix [B, n_latents, D]
    """

    def __init__(
        self,
        d_model: int,
        n_latents: int = 64,
        n_layers: int = 2,
        n_heads: int = 8,
        d_ff: int = 1024,
        dropout: float = 0.1,
        **kwargs: Any,
    ) -> None:
        super().__init__()
        d_model = int(d_model)
        n_latents = int(_alias(n_latents, kwargs, "perceiver_latents", "num_latents"))
        n_layers = int(_alias(n_layers, kwargs, "perceiver_layers", "num_layers"))
        n_heads = int(_alias(n_heads, kwargs, "perceiver_heads", "heads"))
        d_ff = int(_alias(d_ff, kwargs, "perceiver_ff", "ffn_dim"))
        dropout = float(_alias(dropout, kwargs, "head_dropout"))
        attn_dropout = float(kwargs.pop("attn_dropout", 0.0))
        kwargs.clear()

        if d_model % n_heads != 0:
            raise ValueError(f"d_model={d_model} must be divisible by n_heads={n_heads}")
        if n_latents <= 0:
            raise ValueError(f"n_latents must be positive, got {n_latents}")
        self.d_model = d_model
        self.n_latents = n_latents
        self.n_layers = n_layers
        self.n_heads = n_heads
        self.d_ff = d_ff

        self.latents = nn.Parameter(torch.randn(n_latents, d_model) * 0.02)
        self.latent_dropout = nn.Dropout(float(dropout))
        self.layers = nn.ModuleList(
            [
                _PerceiverLayer(
                    d_model=d_model,
                    n_heads=n_heads,
                    d_ff=d_ff,
                    dropout=dropout,
                    attn_dropout=attn_dropout,
                )
                for _ in range(n_layers)
            ]
        )
        self.norm_out = RMSNorm(d_model)

    def forward(
        self,
        x: torch.Tensor,
        mask: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        if x.dim() != 3 or x.shape[-1] != self.d_model:
            raise ValueError(
                f"PerceiverResampler expected [B,T,{self.d_model}], got {tuple(x.shape)}"
            )
        b, t, _ = x.shape
        if b == 0:
            return x.new_zeros((0, self.n_latents, self.d_model))
        memory_valid: Optional[torch.Tensor] = None
        if mask is not None:
            memory_valid = mask.to(device=x.device).bool()
            if memory_valid.shape != (b, t):
                raise ValueError(f"mask must be [B,T]={b, t}, got {tuple(memory_valid.shape)}")

        latents = repeat(
            self.latents.to(dtype=x.dtype, device=x.device), "n d -> b n d", b=b
        )                                                     # [B, n_latents, D]
        latents = self.latent_dropout(latents)
        for layer in self.layers:
            # Fully padded batch elements keep their (finite) initial latents because
            # each cross-attention output is exactly zero for them.
            latents = layer(latents, x, memory_valid)
        return self.norm_out(latents)                         # [B, n_latents, D]


# ---------------------------------------------------------------------------
# Critique decoder -- config plumbing
# ---------------------------------------------------------------------------
_DEFAULT_CRITIQUE_CONFIG: dict = {
    "mode": "local",
    "vocab_size": 16384,
    "n_heads": 8,
    "d_ff": 1024,
    "n_layers": 4,
    "max_position": 512,
    "max_new_tokens": 160,
    "dropout": 0.1,
    "attn_dropout": 0.0,
    "label_smoothing": 0.0,
    "ignore_index": _IGNORE_INDEX,
    "pad_token_id": None,
    "bos_token_id": 0,
    "eos_token_id": None,
    "tie_embeddings": False,
    "qwen_model_name": "Qwen/Qwen2.5-1.5B-Instruct",
    "lora_r": 16,
    "lora_alpha": 32,
    "lora_dropout": 0.05,
    "load_in_4bit": False,
    "freeze_base": True,
    "qwen_hidden_size": 1536,
    "qwen_dtype": "auto",
    "qwen_gradient_checkpointing": False,
    "tokenizer_vocab_size": 151936,
}


def _unwrap_critique_config(config: Any) -> dict:
    """Extract the heads.critique mapping from a full/model/heads-level config.

    Accepts (in order): the critique config itself, a heads config containing a
    critique key, a model config containing heads.critique, or the full project
    config containing model.heads.critique.
    """
    if not isinstance(config, Mapping):
        return {}
    cfg = dict(config)
    nested = cfg.get("critique")
    if isinstance(nested, Mapping):
        return dict(nested)
    heads = cfg.get("heads")
    if isinstance(heads, Mapping) and isinstance(heads.get("critique"), Mapping):
        return dict(heads["critique"])
    model = cfg.get("model")
    if isinstance(model, Mapping):
        if isinstance(model.get("critique"), Mapping):
            return dict(model["critique"])
        model_heads = model.get("heads")
        if isinstance(model_heads, Mapping) and isinstance(
            model_heads.get("critique"), Mapping
        ):
            return dict(model_heads["critique"])
    # Already a critique config (has mode / vocab_size / qwen_model_name / ...).
    return cfg


def _infer_d_model(config: Any) -> int:
    """Best-effort d_model lookup from a full/model-level config."""
    if isinstance(config, Mapping):
        model = config.get("model")
        if isinstance(model, Mapping) and "d_model" in model:
            return int(model["d_model"])
        if "d_model" in config:
            return int(config["d_model"])
    return 256


def _find_label_smoothing(config: Any) -> Optional[float]:
    """Look for stage-3 label smoothing in the full training config."""
    if not isinstance(config, Mapping):
        return None
    try:
        if "label_smoothing" in config:
            return float(config["label_smoothing"])
        training = config.get("training")
        if isinstance(training, Mapping):
            stages = training.get("stages")
            if isinstance(stages, Mapping):
                stage3 = stages.get("stage3")
                if isinstance(stage3, Mapping) and "label_smoothing" in stage3:
                    return float(stage3["label_smoothing"])
    except (TypeError, ValueError):
        return None
    return None


def _merge_critique_config(config: Any, overrides: Optional[Mapping] = None) -> dict:
    """Merge defaults <- heads.critique <- explicit kwargs overrides."""
    critique_cfg = _unwrap_critique_config(config)
    merged = dict(_DEFAULT_CRITIQUE_CONFIG)
    smoothing = _find_label_smoothing(config)
    if smoothing is not None:
        merged["label_smoothing"] = smoothing
    merged.update(critique_cfg)
    if overrides:
        merged.update({k: v for k, v in overrides.items()})
    return merged


def _normalise_mode(mode: Any) -> str:
    """Map config spellings onto the two contract modes: local / qwen2.5."""
    if mode is None:
        return "local"
    text = str(mode).strip().lower()
    if text in {"local", "local_decoder", "decoder", "transformer"}:
        return "local"
    if text.startswith("qwen"):
        return "qwen2.5"
    raise ValueError(
        f"Unsupported critique decoder mode {mode!r}; expected 'local' or 'qwen2.5'"
    )


# ---------------------------------------------------------------------------
# Local causal Transformer decoder
# ---------------------------------------------------------------------------
class _LocalDecoderLayer(nn.Module):
    """Pre-RMSNorm decoder layer: causal self-attn -> cross-attn -> SwiGLU FFN."""

    def __init__(
        self,
        d_model: int,
        n_heads: int,
        d_ff: int,
        dropout: float,
        attn_dropout: float = 0.0,
    ) -> None:
        super().__init__()
        self.norm_self = RMSNorm(d_model)
        self.self_attn = _SelfAttention(d_model, n_heads, attn_dropout=attn_dropout)
        self.norm_cross = RMSNorm(d_model)
        self.cross_attn = _CrossAttention(d_model, n_heads, attn_dropout=attn_dropout)
        self.norm_ff = RMSNorm(d_model)
        self.ff = SwiGLU(d_model, d_ff, dropout=dropout)
        self.dropout = nn.Dropout(float(dropout))

    def forward(
        self,
        x: torch.Tensor,
        memory: torch.Tensor,
        causal_valid: torch.Tensor,
        memory_valid: Optional[torch.Tensor],
    ) -> torch.Tensor:
        # x [B,L,D]; memory [B,P,D]; causal_valid [B,1,L,L]
        x = x + self.dropout(self.self_attn(self.norm_self(x), key_valid=causal_valid))
        x = x + self.dropout(self.cross_attn(self.norm_cross(x), memory, memory_valid))
        x = x + self.dropout(self.ff(self.norm_ff(x)))
        return x


# ---------------------------------------------------------------------------
# Optional Qwen2.5-1.5B-Instruct + LoRA backend (fully lazy)
# ---------------------------------------------------------------------------
class QwenCritiqueBackend(nn.Module):
    """Lazy Qwen2.5-1.5B-Instruct critique-LM backend.

    Construction is dependency-free and offline: no transformers / peft import
    and no weight download happens in __init__ (only the small prefix_proj
    soft-prompt projection is created so that a trainer can build its optimiser
    before the base model exists). The first call to load()/forward()/generate()
    triggers the lazy load.

    Design:
      * AutoModelForCausalLM loads Qwen/Qwen2.5-1.5B-Instruct;
      * the base model is frozen and a LoRA adapter (r=16, lora_alpha=32,
        lora_dropout from config) is attached with PEFT;
      * the critic prefix [B,P,d_model] is projected to the Qwen hidden size
        (1536 for Qwen2.5-1.5B) and prepended to the token embeddings as a soft
        prompt; labels for the soft-prompt slots are -100;
      * only token-position logits [B,L,vocab] are returned.

    The pretrained base weights are intentionally not registered as PyTorch
    submodules (a 3 GB checkpoint must not leak into model.state_dict()); call
    trainable_parameters() for the optimiser and save_lora()/load_lora() for
    adapter checkpoints. prefix_proj is a normal submodule and travels with the
    host model.

    Args:
        config: critique config, heads config, model config or full project config.
        d_model: critic prefix width (defaults to config value / 256).
        **kwargs: explicit config overrides (qwen_model_name, lora_r, ...).

    Raises:
        RuntimeError: informative message if transformers/peft are missing or the
            pretrained weights cannot be loaded. Set critique.mode to "local" to
            fall back to the dependency-light decoder.
    """

    def __init__(
        self,
        config: Any = None,
        d_model: Optional[int] = None,
        **kwargs: Any,
    ) -> None:
        super().__init__()
        merged = _merge_critique_config(config, kwargs)
        self._config = dict(merged)
        self.d_model = int(d_model if d_model is not None else merged.get("d_model", 256))
        self.model_name = str(merged.get("qwen_model_name", "Qwen/Qwen2.5-1.5B-Instruct"))
        self.hidden_size = int(merged.get("qwen_hidden_size", 1536))
        self.lora_r = int(merged.get("lora_r", 16))
        self.lora_alpha = int(merged.get("lora_alpha", 32))
        self.lora_dropout = float(merged.get("lora_dropout", 0.05))
        self.load_in_4bit = bool(merged.get("load_in_4bit", False))
        self.freeze_base = bool(merged.get("freeze_base", True))
        self.gradient_checkpointing = bool(merged.get("qwen_gradient_checkpointing", False))
        self.max_new_tokens = int(merged.get("max_new_tokens", 160))
        self.qwen_dtype = str(merged.get("qwen_dtype", "auto"))
        target_modules = merged.get("lora_target_modules")
        self.lora_target_modules = (
            list(target_modules)
            if isinstance(target_modules, (list, tuple))
            else ["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"]
        )

        # Soft-prompt projection: created eagerly so it is part of the host module
        # (parameters / state_dict / optimiser) even before the base model exists.
        self.prefix_proj = nn.Linear(self.d_model, self.hidden_size)
        nn.init.normal_(self.prefix_proj.weight, std=0.02)
        if self.prefix_proj.bias is not None:
            nn.init.zeros_(self.prefix_proj.bias)

        # Plain (non-submodule) storage for the 1.5B base model + tokenizer.
        object.__setattr__(self, "_base_model", None)
        self._tokenizer = None
        self._load_error: Optional[str] = None

    # -- availability / properties ------------------------------------------
    @staticmethod
    def available() -> Tuple[bool, str]:
        """Check whether the optional dependencies can be imported (no download)."""
        try:
            import transformers  # noqa: F401
        except Exception as exc:  # pragma: no cover - depends on environment
            return False, f"transformers is not installed ({exc})"
        try:
            import peft  # noqa: F401
        except Exception as exc:  # pragma: no cover - depends on environment
            return False, f"peft is not installed ({exc})"
        return True, "ok"

    @property
    def is_loaded(self) -> bool:
        """True once the Qwen base model and LoRA adapter have been loaded."""
        return self._base_model is not None

    @property
    def tokenizer_vocab_size(self) -> int:
        """Qwen tokenizer vocabulary size (config fallback before loading)."""
        if self._base_model is not None:
            base_cfg = getattr(self._base_model, "config", None)
            vocab = getattr(base_cfg, "vocab_size", None)
            if vocab is not None:
                return int(vocab)
        return int(self._config.get("tokenizer_vocab_size", 151936))

    @property
    def vocab_size(self) -> int:
        """Alias of tokenizer_vocab_size (LM-head width)."""
        return self.tokenizer_vocab_size

    @property
    def tokenizer(self):
        """Lazy AutoTokenizer (the tokenizer is external to the model)."""
        if self._tokenizer is None:
            self._ensure_tokenizer()
        return self._tokenizer

    # -- lazy loading --------------------------------------------------------
    def _resolve_dtype(self) -> torch.dtype:
        choice = self.qwen_dtype.lower()
        if choice in {"auto", ""}:
            if torch.cuda.is_available() and torch.cuda.is_bf16_supported():
                return torch.bfloat16
            if torch.cuda.is_available():
                return torch.float16
            return torch.float32
        if choice in {"bf16", "bfloat16"}:
            return torch.bfloat16
        if choice in {"fp16", "float16", "half"}:
            return torch.float16
        if choice in {"fp32", "float32", "full"}:
            return torch.float32
        raise ValueError(
            f"Unsupported qwen_dtype={self.qwen_dtype!r}; use auto/bf16/fp16/fp32"
        )

    def _ensure_tokenizer(self) -> Any:
        try:
            from transformers import AutoTokenizer
        except Exception as exc:  # pragma: no cover - depends on environment
            raise RuntimeError(
                "Qwen2.5 critique backend requires the optional dependency "
                "'transformers' (pip install 'transformers>=4.44'). "
                "Set critique.mode='local' to use the built-in decoder instead. "
                f"Original import error: {exc}"
            ) from exc
        try:
            tokenizer = AutoTokenizer.from_pretrained(
                self.model_name, trust_remote_code=True
            )
        except Exception as exc:
            raise RuntimeError(
                f"Could not load the Qwen tokenizer '{self.model_name}'. Check network "
                "access / the HF cache, or set critique.mode='local'. "
                f"Original error: {exc}"
            ) from exc
        self._tokenizer = tokenizer
        return tokenizer

    def load(self, force: bool = False) -> "QwenCritiqueBackend":
        """Load (or return the already loaded) Qwen base model + LoRA adapter.

        Raises:
            RuntimeError: with an actionable message when the optional
                dependencies or pretrained weights are unavailable.
        """
        if self.is_loaded and not force:
            return self

        ok, reason = self.available()
        if not ok:
            raise RuntimeError(
                "Qwen2.5 critique backend unavailable: "
                f"{reason}. Install 'transformers>=4.44' and 'peft>=0.12' (see "
                "requirements.txt) or set critique.mode='local'."
            )
        try:
            from transformers import AutoModelForCausalLM
        except Exception as exc:  # pragma: no cover - depends on environment
            raise RuntimeError(
                "Qwen2.5 critique backend requires 'transformers>=4.44'; "
                f"import failed: {exc}. Set critique.mode='local' to fall back."
            ) from exc

        resolved_device = self.prefix_proj.weight.device
        resolved_dtype = self._resolve_dtype()

        load_kwargs: dict = {
            "pretrained_model_name_or_path": self.model_name,
            "trust_remote_code": True,
            "low_cpu_mem_usage": True,
        }
        if self.load_in_4bit:
            try:
                from transformers import BitsAndBytesConfig
            except Exception as exc:  # pragma: no cover
                raise RuntimeError(
                    "load_in_4bit=True requires 'bitsandbytes' "
                    f"({exc}). Set critique.load_in_4bit=false or critique.mode='local'."
                ) from exc
            load_kwargs["quantization_config"] = BitsAndBytesConfig(
                load_in_4bit=True,
                bnb_4bit_quant_type="nf4",
                bnb_4bit_compute_dtype=resolved_dtype,
                bnb_4bit_use_double_quant=True,
            )
        else:
            load_kwargs["torch_dtype"] = resolved_dtype

        try:
            base = AutoModelForCausalLM.from_pretrained(**load_kwargs)
        except Exception as exc:
            raise RuntimeError(
                f"Failed to load Qwen model '{self.model_name}' for the critique "
                "decoder (network access or a populated HF cache is required, "
                f"~3 GB for the 1.5B checkpoint). Original error: {exc}. "
                "Set critique.mode='local' to train without the Qwen backend."
            ) from exc

        try:
            if self.load_in_4bit:
                from peft import prepare_model_for_kbit_training

                base = prepare_model_for_kbit_training(base)
            if self.freeze_base:
                for param in base.parameters():
                    param.requires_grad_(False)
            from peft import LoraConfig, get_peft_model

            lora_config = LoraConfig(
                r=self.lora_r,
                lora_alpha=self.lora_alpha,
                lora_dropout=self.lora_dropout,
                target_modules=list(self.lora_target_modules),
                bias="none",
                task_type="CAUSAL_LM",
            )
            base = get_peft_model(base, lora_config)
        except Exception as exc:
            raise RuntimeError(
                "Failed to attach the PEFT LoRA adapter to the Qwen critique "
                f"model: {exc}. Ensure 'peft>=0.12' is installed and the model "
                "specifies Qwen2 target modules (q_proj/k_proj/v_proj/o_proj/"
                "gate_proj/up_proj/down_proj). Set critique.mode='local' to fall "
                "back to the built-in decoder."
            ) from exc

        actual_hidden = int(getattr(base.config, "hidden_size", self.hidden_size))
        if actual_hidden != self.hidden_size:
            warnings.warn(
                f"Qwen critique model hidden_size={actual_hidden} differs from the "
                f"configured qwen_hidden_size={self.hidden_size}; rebuilding the "
                "soft-prompt projection.",
                RuntimeWarning,
                stacklevel=2,
            )
            self.prefix_proj = nn.Linear(self.d_model, actual_hidden)
            nn.init.normal_(self.prefix_proj.weight, std=0.02)
            if self.prefix_proj.bias is not None:
                nn.init.zeros_(self.prefix_proj.bias)
            self.hidden_size = actual_hidden

        base.to(device=resolved_device)
        if self.gradient_checkpointing:
            try:
                base.gradient_checkpointing_enable()
            except Exception as exc:  # pragma: no cover - backend specific
                warnings.warn(
                    f"Qwen backend gradient checkpointing could not be enabled: {exc!r}",
                    RuntimeWarning,
                    stacklevel=2,
                )
        # Keep the base model out of state_dict / parameter registration.
        object.__setattr__(self, "_base_model", base)
        self._tokenizer = None
        return self

    def _ensure_loaded(self) -> Any:
        if self._base_model is None:
            self.load()
        base = self._base_model
        device = self.prefix_proj.weight.device
        try:
            current = next(base.parameters()).device
        except StopIteration:  # pragma: no cover - defensive
            current = device
        if current != device:
            base.to(device)
        return base

    # -- parameter helpers for the trainer ----------------------------------
    def trainable_parameters(self) -> list:
        """All trainable parameters (prefix projection + LoRA adapters)."""
        params = [p for p in self.parameters() if p.requires_grad]
        if self._base_model is not None:
            params.extend(p for p in self._base_model.parameters() if p.requires_grad)
        return params

    def lora_state_dict(self) -> dict:
        """PEFT LoRA adapter tensors only (small checkpoint)."""
        if self._base_model is None:
            return {}
        try:
            from peft import get_peft_model_state_dict

            return get_peft_model_state_dict(self._base_model)
        except Exception:  # pragma: no cover - peft version differences
            return {
                name: tensor.detach().clone()
                for name, tensor in self._base_model.state_dict().items()
                if "lora_" in name
            }

    def save_lora(self, path: str) -> None:
        """Save only the PEFT adapter (adapter_model.*) to path."""
        if self._base_model is None:
            raise RuntimeError(
                "Qwen critique backend is not loaded; call load() before save_lora()."
            )
        self._base_model.save_pretrained(str(path))

    def load_lora(self, path: str, is_trainable: bool = True) -> None:
        """Load a PEFT adapter saved by save_lora() into the loaded base."""
        base = self._ensure_loaded()
        from peft import PeftModel

        object.__setattr__(
            self,
            "_base_model",
            PeftModel.from_pretrained(base, str(path), is_trainable=is_trainable),
        )

    # -- forward / generate ---------------------------------------------------
    def forward(
        self,
        prefix: torch.Tensor,
        input_ids: Optional[torch.Tensor] = None,
        target_ids: Optional[torch.Tensor] = None,
        attention_mask: Optional[torch.Tensor] = None,
        prefix_mask: Optional[torch.Tensor] = None,
    ) -> dict:
        """Teacher-forced critique forward with a soft-prompt prefix.

        Args:
            prefix:       [B, P, d_model] critic prefix (soft prompt).
            input_ids:    [B, L] tokenized critique ids.
            target_ids:   [B, L] LM labels (-100 ignored), or None.
            attention_mask: [B, L] bool/float token mask, or None (all valid).
            prefix_mask:  [B, P] bool/float soft-prompt mask, or None (all valid).
        Returns:
            dict(logits [B, L, tokenizer_vocab_size], lm_loss scalar | None)
        """
        if input_ids is None:
            raise ValueError("QwenCritiqueBackend.forward requires input_ids")
        base = self._ensure_loaded()
        device = self.prefix_proj.weight.device
        dtype = self.prefix_proj.weight.dtype

        prefix = prefix.to(device=device, dtype=dtype)
        input_ids = input_ids.to(device=device).long()
        b, l = input_ids.shape
        p = prefix.shape[1]
        if l == 0:
            logits = prefix.new_zeros((b, 0, self.tokenizer_vocab_size))
            lm_loss = None
            if target_ids is not None:
                lm_loss = prefix.sum() * 0.0
            return {"logits": logits, "lm_loss": lm_loss}

        if prefix.dim() != 3 or prefix.shape[-1] != self.d_model:
            raise ValueError(
                f"prefix must be [B,P,{self.d_model}], got {tuple(prefix.shape)}"
            )
        if prefix.shape[0] != b:
            raise ValueError(f"prefix batch {prefix.shape[0]} != input_ids batch {b}")

        if attention_mask is None:
            token_valid = torch.ones((b, l), dtype=torch.bool, device=device)
        else:
            token_valid = attention_mask.to(device=device).bool()
            if token_valid.shape != (b, l):
                raise ValueError(
                    f"attention_mask must be [B,L]={b, l}, got {tuple(token_valid.shape)}"
                )
        if prefix_mask is None:
            prefix_valid = torch.ones((b, p), dtype=torch.bool, device=device)
        else:
            prefix_valid = prefix_mask.to(device=device).bool()
            if prefix_valid.shape != (b, p):
                raise ValueError(
                    f"prefix_mask must be [B,P]={b, p}, got {tuple(prefix_valid.shape)}"
                )

        base_dtype = next(base.parameters()).dtype
        embed_layer = base.get_input_embeddings()
        token_embeds = embed_layer(input_ids).to(dtype=base_dtype)      # [B,L,H]
        prefix_embeds = self.prefix_proj(prefix).to(dtype=base_dtype)  # [B,P,H]
        if p > 0:
            inputs_embeds = torch.cat((prefix_embeds, token_embeds), dim=1)  # [B,P+L,H]
        else:
            inputs_embeds = token_embeds

        full_mask = torch.cat((prefix_valid, token_valid), dim=1)        # [B,P+L]
        labels = None
        if target_ids is not None:
            if target_ids.shape != input_ids.shape:
                raise ValueError(
                    f"target_ids must be [B,L]={tuple(input_ids.shape)}, "
                    f"got {tuple(target_ids.shape)}"
                )
            labels_tok = (
                target_ids.to(device=device).long().masked_fill(~token_valid, _IGNORE_INDEX)
            )
            prefix_labels = torch.full(
                (b, p), _IGNORE_INDEX, dtype=torch.long, device=device
            )
            labels = torch.cat((prefix_labels, labels_tok), dim=1)       # [B,P+L]

        outputs = base(
            inputs_embeds=inputs_embeds,
            attention_mask=full_mask.long(),
            labels=labels,
            use_cache=False,
            return_dict=True,
        )
        logits = outputs.logits[:, p:, :]                                # [B,L,vocab]
        lm_loss = getattr(outputs, "loss", None)
        return {"logits": logits, "lm_loss": lm_loss}

    @torch.no_grad()
    def generate(
        self,
        prefix: torch.Tensor,
        max_new_tokens: Optional[int] = None,
        tokenizer: Any = None,
        input_ids: Optional[torch.Tensor] = None,
        attention_mask: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        """Greedy decode a critique continuation conditioned on prefix.

        The prefix is injected as a soft prompt via inputs_embeds; the returned
        LongTensor contains only the newly generated token ids [B, n_new]
        (the soft prompt has no token ids). tokenizer is accepted for API
        compatibility (and to pick pad/eos); decoding text is the caller's job.
        """
        base = self._ensure_loaded()
        device = self.prefix_proj.weight.device
        dtype = self.prefix_proj.weight.dtype
        prefix = prefix.to(device=device, dtype=dtype)
        p = prefix.shape[1]
        b = prefix.shape[0]
        n = int(self.max_new_tokens if max_new_tokens is None else max_new_tokens)
        if n <= 0:
            return torch.zeros((b, 0), dtype=torch.long, device=device)

        base_dtype = self._base_dtype()
        was_training = base.training
        base.eval()
        try:
            prefix_embeds = self.prefix_proj(prefix).to(dtype=base_dtype)
            soft_mask = torch.ones((b, p), dtype=torch.long, device=device)
            if input_ids is not None:
                # Optional token prompt: embed and append after the soft prompt.
                ids = input_ids.to(device=device).long()
                token_embeds = base.get_input_embeddings()(ids).to(dtype=base_dtype)
                inputs_embeds = torch.cat((prefix_embeds, token_embeds), dim=1)
                if attention_mask is not None:
                    extra = attention_mask.to(device=device).long()
                else:
                    extra = torch.ones((b, ids.shape[1]), dtype=torch.long, device=device)
                full_mask = torch.cat((soft_mask, extra), dim=1)
            else:
                inputs_embeds = prefix_embeds
                full_mask = soft_mask
            pad_id = getattr(tokenizer, "pad_token_id", None) if tokenizer is not None else None
            if pad_id is None and self._tokenizer is not None:
                pad_id = self._tokenizer.pad_token_id
            generated = base.generate(
                inputs_embeds=inputs_embeds,
                attention_mask=full_mask,
                max_new_tokens=n,
                do_sample=False,
                num_beams=1,
                use_cache=True,
                pad_token_id=pad_id,
            )
        except Exception as exc:
            raise RuntimeError(
                f"Qwen critique generation failed for '{self.model_name}': {exc}. "
                "Set critique.mode='local' if the Qwen backend is not usable in "
                "this environment."
            ) from exc
        finally:
            base.train(was_training)
        return generated.long()

    def _base_dtype(self) -> torch.dtype:
        if self._base_model is None:
            return self.prefix_proj.weight.dtype
        try:
            return next(self._base_model.parameters()).dtype
        except StopIteration:  # pragma: no cover - defensive
            return self.prefix_proj.weight.dtype

    # -- module state propagation -------------------------------------------
    def train(self, mode: bool = True) -> "QwenCritiqueBackend":
        super().train(mode)
        if self._base_model is not None:
            self._base_model.train(mode)
        return self


# ---------------------------------------------------------------------------
# Critique decoder facade: local Transformer or lazy Qwen2.5 backend
# ---------------------------------------------------------------------------
class CritiqueDecoder(nn.Module):
    """Critique language-model decoder (CONTRACTS.md section 8).

    Two interchangeable modes:

    mode="local"
        A small pre-RMSNorm Transformer decoder: token embedding + learned
        positional embedding, n_layers blocks of causal self-attention
        (SDPA, explicit lower-triangular boolean mask) -> cross-attention over the
        critic prefix (SDPA) -> SwiGLU FFN, then a linear LM head. Fully
        trainable, no optional dependencies.

    mode="qwen2.5"
        Lazily loaded Qwen/Qwen2.5-1.5B-Instruct + LoRA (r=16, alpha=32,
        dropout from config); the critic prefix is projected to the Qwen hidden
        size and prepended as a soft prompt. Construction never downloads
        weights; QwenCritiqueBackend raises an actionable RuntimeError if the
        optional dependencies / weights are unavailable.

    Args:
        config:  critique config, heads config, model config or full project
                 config (auto-unwrapped).
        d_model: critic prefix / token width D (defaults to the config value).
        **kwargs: explicit overrides merged over the config values.

    Shape:
        forward(prefix [B,P,d_model], input_ids [B,L], target_ids [B,L] | None,
                attention_mask [B,L] | None)
        -> dict(logits [B,L,vocab], lm_loss scalar | None)
    """

    def __init__(
        self,
        config: dict,
        d_model: Optional[int] = None,
        **kwargs: Any,
    ) -> None:
        super().__init__()
        merged = _merge_critique_config(config, kwargs)
        self.critique_config = dict(merged)
        self.mode = _normalise_mode(merged.get("mode", "local"))
        self.d_model = int(d_model if d_model is not None else _infer_d_model(config))
        self.max_new_tokens = int(merged.get("max_new_tokens", 160))
        self.ignore_index = int(merged.get("ignore_index", _IGNORE_INDEX))
        self.max_position = int(merged.get("max_position", 512))
        self.bos_token_id = merged.get("bos_token_id", 0)
        self.eos_token_id = merged.get("eos_token_id", None)
        self.label_smoothing = float(merged.get("label_smoothing", 0.0))

        if self.mode == "qwen2.5":
            self.backend = QwenCritiqueBackend(merged, d_model=self.d_model)
            self.vocab_size = self.backend.tokenizer_vocab_size
            self._build_local = False
            return

        # ---------------- local decoder -----------------------------------
        self._build_local = True
        vocab_size = int(merged.get("vocab_size", 16384))
        n_heads = int(merged.get("n_heads", 8))
        d_ff = int(merged.get("d_ff", 1024))
        n_layers = int(merged.get("n_layers", 4))
        dropout = float(merged.get("dropout", 0.1))
        attn_dropout = float(merged.get("attn_dropout", 0.0))
        pad_token_id = merged.get("pad_token_id", None)
        self.vocab_size = vocab_size
        self.n_heads = n_heads
        self.n_layers = n_layers
        self.d_ff = d_ff

        if self.d_model % n_heads != 0:
            raise ValueError(
                f"CritiqueDecoder d_model={self.d_model} must be divisible by "
                f"n_heads={n_heads}"
            )
        if vocab_size <= 0:
            raise ValueError(f"vocab_size must be positive, got {vocab_size}")
        if self.max_position <= 0:
            raise ValueError(f"max_position must be positive, got {self.max_position}")

        if pad_token_id is None:
            self.token_embed = nn.Embedding(vocab_size, self.d_model)
        else:
            self.token_embed = nn.Embedding(
                vocab_size, self.d_model, padding_idx=int(pad_token_id)
            )
        nn.init.normal_(self.token_embed.weight, std=0.02)
        self.pos_embed = nn.Embedding(self.max_position, self.d_model)
        nn.init.normal_(self.pos_embed.weight, std=0.02)
        self.embed_scale = math.sqrt(float(self.d_model))
        self.embed_dropout = nn.Dropout(dropout)
        self.layers = nn.ModuleList(
            [
                _LocalDecoderLayer(
                    d_model=self.d_model,
                    n_heads=n_heads,
                    d_ff=d_ff,
                    dropout=dropout,
                    attn_dropout=attn_dropout,
                )
                for _ in range(n_layers)
            ]
        )
        self.norm_out = RMSNorm(self.d_model)
        self.lm_head = nn.Linear(self.d_model, vocab_size, bias=False)
        nn.init.normal_(self.lm_head.weight, std=0.02)
        self.tie_embeddings = bool(merged.get("tie_embeddings", False))
        if self.tie_embeddings:
            self.lm_head.weight = self.token_embed.weight

    # -- helpers -------------------------------------------------------------
    @property
    def tokenizer_vocab_size(self) -> int:
        """LM-head vocabulary width for the active mode."""
        if self.mode == "qwen2.5":
            return self.backend.tokenizer_vocab_size
        return int(self.vocab_size)

    def _build_causal_mask(
        self,
        length: int,
        attention_mask: Optional[torch.Tensor],
        batch: int,
        device: torch.device,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """Return ([B,1,L,L] causal+padding mask, [B,L] token mask)."""
        if attention_mask is None:
            token_valid = torch.ones((batch, length), dtype=torch.bool, device=device)
        else:
            token_valid = attention_mask.to(device=device).bool()
            if token_valid.shape != (batch, length):
                raise ValueError(
                    f"attention_mask must be [B,L]={batch, length}, got "
                    f"{tuple(token_valid.shape)}"
                )
        causal = torch.ones((length, length), dtype=torch.bool, device=device).tril()
        causal_valid = causal.unsqueeze(0).unsqueeze(0) & token_valid[:, None, None, :]
        return causal_valid, token_valid

    # -- forward -------------------------------------------------------------
    def forward(
        self,
        prefix: torch.Tensor,
        input_ids: torch.Tensor,
        target_ids: Optional[torch.Tensor] = None,
        attention_mask: Optional[torch.Tensor] = None,
        prefix_mask: Optional[torch.Tensor] = None,
    ) -> dict:
        """See class docstring.

        Args:
            prefix:         [B, P, d_model] critic prefix / memory.
            input_ids:      [B, L] token ids (L <= max_position for local mode).
            target_ids:     [B, L] LM labels aligned with input_ids
                            (-100 positions are ignored), or None.
            attention_mask: [B, L] bool token validity, or None (all valid).
            prefix_mask:    [B, P] bool prefix validity, or None (all valid).
        Returns:
            dict(logits [B,L,vocab], lm_loss scalar | None)
        """
        if self.mode == "qwen2.5":
            return self.backend(
                prefix,
                input_ids,
                target_ids=target_ids,
                attention_mask=attention_mask,
                prefix_mask=prefix_mask,
            )

        if prefix.dim() != 3 or prefix.shape[-1] != self.d_model:
            raise ValueError(
                f"prefix must be [B,P,{self.d_model}], got {tuple(prefix.shape)}"
            )
        if input_ids.dim() != 2:
            raise ValueError(f"input_ids must be [B,L], got {tuple(input_ids.shape)}")
        b, length = input_ids.shape
        if prefix.shape[0] != b:
            raise ValueError(f"prefix batch {prefix.shape[0]} != input_ids batch {b}")
        device = input_ids.device
        if length == 0:
            logits = prefix.new_zeros((b, 0, self.vocab_size))
            lm_loss = None if target_ids is None else (prefix.sum() * 0.0)
            return {"logits": logits, "lm_loss": lm_loss}

        memory_valid: Optional[torch.Tensor] = None
        if prefix_mask is not None:
            memory_valid = prefix_mask.to(device=device).bool()
            if memory_valid.shape != (b, prefix.shape[1]):
                raise ValueError(
                    f"prefix_mask must be [B,P]={b, prefix.shape[1]}, got "
                    f"{tuple(memory_valid.shape)}"
                )

        causal_valid, token_valid = self._build_causal_mask(
            length, attention_mask, b, device
        )

        positions = torch.arange(length, device=device).clamp_(max=self.max_position - 1)
        # [B,L,D] = scaled token embedding + learned positional embedding
        x = self.token_embed(input_ids.long()) * self.embed_scale
        x = x + self.pos_embed(positions).unsqueeze(0)
        x = self.embed_dropout(x)
        for layer in self.layers:
            x = layer(x, prefix, causal_valid, memory_valid)
        x = self.norm_out(x)                                     # [B,L,D]
        logits = self.lm_head(x)                                 # [B,L,vocab]

        lm_loss: Optional[torch.Tensor] = None
        if target_ids is not None:
            if target_ids.shape != input_ids.shape:
                raise ValueError(
                    f"target_ids must be [B,L]={tuple(input_ids.shape)}, got "
                    f"{tuple(target_ids.shape)}"
                )
            labels = target_ids.to(device=device).long()
            if attention_mask is not None:
                labels = labels.masked_fill(~token_valid, self.ignore_index)
            num_valid = int((labels != self.ignore_index).sum().item())
            if num_valid == 0:
                # Keep the graph connected so backward() never sees a detached loss.
                lm_loss = logits.sum() * 0.0
            else:
                lm_loss = F.cross_entropy(
                    logits.reshape(-1, self.vocab_size),
                    labels.reshape(-1),
                    ignore_index=self.ignore_index,
                    label_smoothing=self.label_smoothing,
                )
        return {"logits": logits, "lm_loss": lm_loss}

    # -- generation ----------------------------------------------------------
    @torch.no_grad()
    def generate(
        self,
        prefix: torch.Tensor,
        max_new_tokens: Optional[int] = None,
        tokenizer: Any = None,
        input_ids: Optional[torch.Tensor] = None,
        attention_mask: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        """Greedy autoregressive critique generation.

        Args:
            prefix:          [B, P, d_model] critic prefix.
            max_new_tokens:  number of tokens to generate (default config 160).
            tokenizer:       optional external tokenizer (BOS/EOS ids / decode).
            input_ids:       optional [B, L] prompt token ids to continue.
            attention_mask:  optional [B, L] prompt mask.
        Returns:
            LongTensor [B, n] with n >= 1 (prompt tokens included when input_ids
            is supplied, matching HF generate semantics).
        """
        if self.mode == "qwen2.5":
            return self.backend.generate(
                prefix,
                max_new_tokens=max_new_tokens,
                tokenizer=tokenizer,
            )

        if prefix.dim() != 3 or prefix.shape[-1] != self.d_model:
            raise ValueError(
                f"prefix must be [B,P,{self.d_model}], got {tuple(prefix.shape)}"
            )
        b = prefix.shape[0]
        device = prefix.device
        steps = int(self.max_new_tokens if max_new_tokens is None else max_new_tokens)
        if steps <= 0:
            return torch.zeros((b, 0), dtype=torch.long, device=device)

        eos_token_id = (
            getattr(tokenizer, "eos_token_id", None) if tokenizer is not None else None
        )
        if eos_token_id is None:
            eos_token_id = self.eos_token_id

        if input_ids is not None:
            ids = input_ids.to(device=device).long()
            if ids.shape[0] != b:
                raise ValueError(f"input_ids batch {ids.shape[0]} != prefix batch {b}")
            if attention_mask is not None:
                token_mask = attention_mask.to(device=device).bool()
            else:
                token_mask = torch.ones(ids.shape, dtype=torch.bool, device=device)
        else:
            bos = getattr(tokenizer, "bos_token_id", None) if tokenizer is not None else None
            if bos is None:
                bos = getattr(tokenizer, "pad_token_id", None) if tokenizer is not None else None
            if bos is None:
                bos = self.bos_token_id if self.bos_token_id is not None else 0
            ids = torch.full((b, 1), int(bos), dtype=torch.long, device=device)
            token_mask = torch.ones((b, 1), dtype=torch.bool, device=device)

        ones = torch.ones((b, 1), dtype=torch.bool, device=device)
        for _ in range(steps):
            out = self.forward(prefix, ids, attention_mask=token_mask)
            next_ids = out["logits"][:, -1, :].argmax(dim=-1, keepdim=True)  # [B,1]
            ids = torch.cat((ids, next_ids), dim=1)
            token_mask = torch.cat((token_mask, ones), dim=1)
            if eos_token_id is not None and bool(
                (next_ids.squeeze(-1) == int(eos_token_id)).all()
            ):
                break
        return ids


# ---------------------------------------------------------------------------
# Critique snippet formatting helper
# ---------------------------------------------------------------------------
def format_critique_snippet(time_ms: float, dimension: str, text: str) -> str:
    """Format one critique sentence as "[mm:ss:mmm | Dimension] text".

    Args:
        time_ms:   absolute chart time in milliseconds (clamped to >= 0).
        dimension: rubric dimension, e.g. "Playability_Flow".
        text:      critique sentence (Chinese in the dataset).
    Returns:
        e.g. format_critique_snippet(83456.0, "Playability_Flow", "...")
        -> "[01:23:456 | Playability_Flow] ...".
    """
    try:
        value = float(time_ms)
    except (TypeError, ValueError):
        value = 0.0
    if not math.isfinite(value) or value < 0.0:
        value = 0.0
    total_ms = int(round(value))
    minutes, remainder = divmod(total_ms, 60_000)
    seconds, millis = divmod(remainder, 1_000)
    return f"[{minutes:02d}:{seconds:02d}:{millis:03d} | {dimension}] {text}"
