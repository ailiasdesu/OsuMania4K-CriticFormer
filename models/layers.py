"""Core tensor operators for OsuMania4K-CriticFormer.

Everything in this module is written for efficient long-sequence training:
  * pre-norm RMSNorm + SwiGLU transformer blocks,
  * 1-D and dual-scale RoPE,
  * local (sliding-window) attention that always dispatches through
    torch.nn.functional.scaled_dot_product_attention (SDPA / FlashAttention-2
    kernels on supported CUDA devices),
  * per-bar global summary-token injection,
  * numerically safe masking for variable-length batches.
"""
from __future__ import annotations

import math
from typing import Optional, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F
from einops import rearrange, repeat


# ---------------------------------------------------------------------------
# Normalisation / feed-forward
# ---------------------------------------------------------------------------
class RMSNorm(nn.Module):
    """Root-mean-square layer normalisation.

    Args:
        dim: feature width D.
        eps: numerical epsilon.
    Shape:
        input  [..., D]
        output [..., D]
    """

    def __init__(self, dim: int, eps: float = 1e-6) -> None:
        super().__init__()
        self.dim = int(dim)
        self.eps = float(eps)
        self.weight = nn.Parameter(torch.ones(dim))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # [..., D] -> [..., D]
        dtype = x.dtype
        x32 = x.float()
        normed = x32 * torch.rsqrt(x32.pow(2).mean(dim=-1, keepdim=True) + self.eps)
        return (normed * self.weight.float()).to(dtype)


class SwiGLU(nn.Module):
    """SwiGLU feed-forward network: W2(SiLU(W1 x) * W3 x).

    Shape:
        input  [B, T, D]
        output [B, T, D]
    """

    def __init__(self, dim: int, hidden_dim: int, dropout: float = 0.0) -> None:
        super().__init__()
        hidden_dim = int(hidden_dim)
        self.w1 = nn.Linear(dim, hidden_dim, bias=False)
        self.w3 = nn.Linear(dim, hidden_dim, bias=False)
        self.w2 = nn.Linear(hidden_dim, dim, bias=False)
        self.dropout = nn.Dropout(float(dropout))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # [B, T, D] -> [B, T, hidden_dim] -> [B, T, D]
        return self.dropout(self.w2(F.silu(self.w1(x)) * self.w3(x)))


# ---------------------------------------------------------------------------
# Rotary position embeddings
# ---------------------------------------------------------------------------
def _rotate_half(x: torch.Tensor) -> torch.Tensor:
    """Rotate the even/odd halves of the last dimension.

    [x0, x1] -> [-x1, x0] used by the classic RoPE formulation.
    """
    d = x.shape[-1]
    x1 = x[..., : d // 2]
    x2 = x[..., d // 2 :]
    return torch.cat((-x2, x1), dim=-1)


class RotaryEmbedding1D(nn.Module):
    """One-dimensional rotary position embedding.

    Positions are float because the physical-time scale uses milliseconds.
    Shape:
        q/k           [B, H, T, head_dim]
        positions     [T] or [B, T]
        returned q/k  [B, H, T, head_dim]
    """

    def __init__(self, head_dim: int, base: float = 10000.0) -> None:
        super().__init__()
        if head_dim % 2 != 0:
            raise ValueError(f"RoPE head_dim must be even, got {head_dim}")
        self.head_dim = int(head_dim)
        self.base = float(base)
        inv_freq = 1.0 / (self.base ** (torch.arange(0, head_dim, 2).float() / head_dim))
        self.register_buffer("inv_freq", inv_freq, persistent=False)

    def _cos_sin(self, positions: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        # positions [T] or [B, T] -> cos/sin [B, T, head_dim]
        if positions.dim() == 1:
            positions = positions.unsqueeze(0)
        # [B, T, head_dim/2]
        freqs = positions.float().unsqueeze(-1) * self.inv_freq.to(positions.device)
        emb = torch.cat((freqs, freqs), dim=-1)
        return emb.cos(), emb.sin()

    def apply_rope(
        self,
        q: torch.Tensor,
        k: torch.Tensor,
        positions: torch.Tensor,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        # q/k [B, H, T, D]; cos/sin [1 or B, T, D] -> [1 or B, 1, T, D]
        cos, sin = self._cos_sin(positions.to(q.device))
        cos = cos.to(dtype=q.dtype).unsqueeze(1)
        sin = sin.to(dtype=q.dtype).unsqueeze(1)
        q_out = q * cos + _rotate_half(q) * sin
        k_out = k * cos + _rotate_half(k) * sin
        return q_out, k_out


class DualScaleRoPE(nn.Module):
    """Dual-scale 1-D RoPE for chart tokens.

    The head dimension is split into a beat-scale half and a physical-time half.
    The first half rotates by grid-step positions (musical structure), the second
    half by ms/10 positions (physical hand speed).  Both halves preserve vector
    norm, and the concatenation remains a valid orthogonal transform.

    Shape:
        q/k                   [B, H, T, head_dim]
        beat_positions        [B, T] (grid step or beat index)
        ms_positions          [B, T] (physical ms / 10 recommended)
        returned q/k          [B, H, T, head_dim]
    """

    def __init__(
        self,
        head_dim: int,
        beat_base: float = 10000.0,
        ms_base: float = 10000.0,
    ) -> None:
        super().__init__()
        if head_dim < 4:
            raise ValueError("DualScaleRoPE needs head_dim >= 4")
        half = head_dim // 2
        if half % 2 != 0:
            half -= 1
        ms_dim = head_dim - half
        if ms_dim % 2 != 0:
            half -= 1
            ms_dim = head_dim - half
        if half <= 0 or ms_dim <= 0:
            raise ValueError(f"Invalid DualScaleRoPE split for head_dim={head_dim}")
        self.head_dim = int(head_dim)
        self.beat_dim = int(half)
        self.ms_dim = int(ms_dim)
        self.beat_rope = RotaryEmbedding1D(self.beat_dim, base=beat_base)
        self.ms_rope = RotaryEmbedding1D(self.ms_dim, base=ms_base)

    def apply_rope(
        self,
        q: torch.Tensor,
        k: torch.Tensor,
        beat_positions: torch.Tensor,
        ms_positions: torch.Tensor,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        q_beat, q_ms = q[..., : self.beat_dim], q[..., self.beat_dim :]
        k_beat, k_ms = k[..., : self.beat_dim], k[..., self.beat_dim :]
        q_beat, k_beat = self.beat_rope.apply_rope(q_beat, k_beat, beat_positions)
        q_ms, k_ms = self.ms_rope.apply_rope(q_ms, k_ms, ms_positions)
        return torch.cat((q_beat, q_ms), dim=-1), torch.cat((k_beat, k_ms), dim=-1)


# ---------------------------------------------------------------------------
# Utility gathers / summaries
# ---------------------------------------------------------------------------
def gather_windows(x: torch.Tensor, window_size: int) -> Tuple[torch.Tensor, torch.Tensor]:
    """Gather a sliding window around every sequence position.

    Args:
        x: [B, T, D].
        window_size: radius W (window length L = 2W + 1).
    Returns:
        windows: [B, T, L, D] (out-of-range positions are zero-padded)
        valid:   [T, L] bool, True for in-range source positions.
    """
    if x.dim() != 3:
        raise ValueError(f"gather_windows expects [B,T,D], got {tuple(x.shape)}")
    b, t, d = x.shape
    w = int(window_size)
    if w < 0:
        raise ValueError("window_size must be >= 0")
    if t == 0:
        return x.new_zeros((b, 0, 2 * w + 1, d)), x.new_zeros((0, 2 * w + 1), dtype=torch.bool)
    padded = F.pad(x, (0, 0, w, w), mode="constant", value=0.0)
    offsets = torch.arange(-w, w + 1, device=x.device)
    base = torch.arange(t, device=x.device).unsqueeze(1)
    idx = base + offsets.unsqueeze(0)
    valid = (idx >= 0) & (idx < t)
    safe = idx.clamp(0, t - 1)
    windows = padded[:, safe]  # [B, T, L, D]
    return windows, valid


def segment_summaries(
    x: torch.Tensor,
    segment_ids: torch.Tensor,
    mask: Optional[torch.Tensor],
    num_segments: Optional[int] = None,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """Average-pool tokens into one summary token per segment/bar.

    Args:
        x: [B, T, D] token features.
        segment_ids: [B, T] non-negative segment ids (usually bar index).
        mask: [B, T] bool validity mask.
        num_segments: optional explicit M; defaults to max(segment_ids)+1.
    Returns:
        summaries [B, M, D], segment_mask [B, M] bool.
    """
    if x.dim() != 3 or segment_ids.dim() != 2:
        raise ValueError("segment_summaries expects x [B,T,D] and ids [B,T]")
    b, t, d = x.shape
    if num_segments is None:
        m = 1 if t == 0 else int(segment_ids.max().item()) + 1
    else:
        m = int(num_segments)
    m = max(1, m)
    if mask is None:
        mask = torch.ones((b, t), dtype=torch.bool, device=x.device)
    mask = mask.bool()
    ids = segment_ids.clamp(0, m - 1)
    weights = mask.to(dtype=x.dtype).unsqueeze(-1)  # [B, T, 1]
    # Flatten batch/segment ids so index_add_ works on a single index vector.
    flat_ids = (torch.arange(b, device=x.device).unsqueeze(1) * m + ids).reshape(-1)
    flat_x = (x * weights).reshape(b * t, d)
    flat_mask = mask.reshape(-1).to(dtype=x.dtype)
    sums = x.new_zeros((b * m, d))
    sums.index_add_(0, flat_ids, flat_x)
    counts = x.new_zeros((b * m,))
    counts.index_add_(0, flat_ids, flat_mask)
    sums = sums.reshape(b, m, d)
    counts = counts.reshape(b, m)
    segment_mask = counts > 0
    summaries = sums / counts.clamp_min(1.0).unsqueeze(-1)
    return summaries, segment_mask



class SegmentAttentionPool(nn.Module):
    """Learned single-query attention pooling over time segments.

    Each segment (bar / phrase / section) gets one summary token computed as
    softmax(x q) over all valid tokens in that segment.  This is cheap enough to
    run before every encoder block and retains more information than a plain
    mean pool.

    Shape:
        x [B, T, D], segment_ids [B, T], mask [B, T]
        -> summaries [B, M, D], segment_mask [B, M]
    """

    def __init__(self, d_model: int, dropout: float = 0.0) -> None:
        super().__init__()
        self.query = nn.Parameter(torch.zeros(d_model))
        nn.init.normal_(self.query, mean=0.0, std=0.02)
        self.scale = float(d_model) ** -0.5
        self.dropout = nn.Dropout(float(dropout))

    def forward(
        self,
        x: torch.Tensor,
        segment_ids: torch.Tensor,
        mask: Optional[torch.Tensor] = None,
        num_segments: Optional[int] = None,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        if x.dim() != 3 or segment_ids.dim() != 2:
            raise ValueError("SegmentAttentionPool expects x [B,T,D] and ids [B,T]")
        b, t, d = x.shape
        if mask is None:
            mask = torch.ones((b, t), dtype=torch.bool, device=x.device)
        mask = mask.bool()
        if num_segments is None:
            m = 1 if t == 0 else int(segment_ids.max().item()) + 1
        else:
            m = int(num_segments)
        m = max(1, m)
        ids = segment_ids.clamp(0, m - 1)
        # Do the softmax and accumulation in float32 for bf16/fp16 stability.
        scores = ((x.float() * self.query.float().unsqueeze(0).unsqueeze(0)).sum(dim=-1) * self.scale)
        scores = scores.masked_fill(~mask, -1.0e30)
        flat_ids = (torch.arange(b, device=x.device).unsqueeze(1) * m + ids).reshape(-1)
        seg_max = torch.full((b * m,), -1.0e30, dtype=torch.float32, device=x.device)
        seg_max.scatter_reduce_(0, flat_ids, scores.reshape(-1), reduce="amax", include_self=True)
        weights = torch.exp(
            scores - seg_max.reshape(b, m)[torch.arange(b, device=x.device).unsqueeze(1), ids]
        )
        weights = weights * mask.to(dtype=weights.dtype)
        flat_weights = weights.reshape(-1)
        sums = torch.zeros((b * m, d), dtype=torch.float32, device=x.device)
        sums.index_add_(0, flat_ids, x.float().reshape(b * t, d) * flat_weights.unsqueeze(-1))
        counts = torch.zeros((b * m,), dtype=torch.float32, device=x.device)
        counts.index_add_(0, flat_ids, flat_weights)
        summaries = sums.reshape(b, m, d) / counts.clamp_min(1.0).reshape(b, m, 1)
        segment_mask = counts.reshape(b, m) > 0.0
        return self.dropout(summaries.to(dtype=x.dtype)), segment_mask


class WindowDistanceBias(nn.Module):
    """Per-head learnable bias based on physical milliseconds.

    The bias is only evaluated over the local window.  Each head learns a
    separate bias for physical distance buckets, so the model can distinguish a
    2-beat jump at 150 BPM from the same grid jump at 260 BPM.
    """

    def __init__(
        self,
        n_heads: int,
        window_size: int,
        max_distance_ms: float = 1000.0,
        n_bins: int = 16,
    ) -> None:
        super().__init__()
        self.window_size = int(window_size)
        self.n_heads = int(n_heads)
        self.n_bins = int(n_bins)
        boundaries = torch.linspace(0.0, float(max_distance_ms), steps=max(1, self.n_bins - 1))
        self.register_buffer("boundaries", boundaries, persistent=False)
        self.bias = nn.Parameter(torch.zeros(self.n_heads, self.n_bins))

    def forward(self, physical_ms: torch.Tensor) -> torch.Tensor:
        # physical_ms [B, T] -> [B, H, T, L]
        if physical_ms.dim() == 1:
            physical_ms = physical_ms.unsqueeze(0)
        b, t = physical_ms.shape
        w = self.window_size
        if t == 0:
            return physical_ms.new_zeros((b, self.n_heads, 0, 2 * w + 1))
        offsets = torch.arange(-w, w + 1, device=physical_ms.device)
        idx = torch.arange(t, device=physical_ms.device).unsqueeze(1) + offsets.unsqueeze(0)
        safe = idx.clamp(0, t - 1)
        ms_keys = physical_ms[:, safe]                         # [B,T,L]
        diff = (physical_ms.unsqueeze(-1) - ms_keys).abs()     # [B,T,L]
        buckets = torch.bucketize(diff, self.boundaries)       # [B,T,L]
        # self.bias: [H,Bins] -> gather [B,T,L,H] -> [B,H,T,L]
        bias = self.bias.transpose(0, 1)[buckets].permute(0, 3, 1, 2)
        return bias.to(dtype=physical_ms.dtype)


# ---------------------------------------------------------------------------
# SDPA helpers
# ---------------------------------------------------------------------------
def _expand_attention_bias(
    bias: torch.Tensor,
    batch: int,
    heads: int,
    seq_q: int,
    local_len: int,
    key_len: int,
    dtype: torch.dtype,
) -> torch.Tensor:
    """Normalise a local-window bias to [B, H, T, key_len].

    Accepted inputs for a local window bias: [T, L], [B, T, L],
    [B, 1, T, L], [B, H, T, L].  If an extra summary key is appended,
    the last dimension is zero-padded from L to key_len.
    """
    if bias.dim() == 2:
        bias = bias.unsqueeze(0).unsqueeze(0)  # [1,1,T,L]
    elif bias.dim() == 3:
        bias = bias.unsqueeze(1)  # [B,1,T,L]
    if bias.dim() != 4:
        raise ValueError(f"attn_bias must be 2D-4D, got {tuple(bias.shape)}")
    if bias.shape[-1] < local_len:
        raise ValueError("attn_bias local length is smaller than the window length")
    if bias.shape[-1] > local_len:
        bias = bias[..., :local_len]
    if key_len > local_len:
        bias = F.pad(bias, (0, key_len - local_len), value=0.0)
    if bias.shape[0] == 1 and batch != 1:
        bias = bias.expand(batch, -1, -1, -1)
    if bias.shape[1] == 1 and heads != 1:
        bias = bias.expand(-1, heads, -1, -1)
    if bias.shape[0] != batch or bias.shape[1] != heads or bias.shape[2] != seq_q:
        raise ValueError(
            f"attn_bias shape {tuple(bias.shape)} incompatible with "
            f"[B,H,T,key_len]=[{batch},{heads},{seq_q},{key_len}]"
        )
    return bias.to(dtype=dtype)


def _full_sdpa(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    key_padding_mask: Optional[torch.Tensor],
    dropout_p: float,
) -> torch.Tensor:
    """Exact full attention through SDPA, with safe variable-length masks."""
    b, h, t, _ = q.shape
    if key_padding_mask is not None:
        valid = key_padding_mask.bool()[:, None, None, :]  # [B,1,1,T]
        row_valid = valid.any(dim=-1, keepdim=True)          # [B,1,1,1]
        safe_valid = valid.clone()
        safe_valid[..., :1] = safe_valid[..., :1] | (~row_valid)
        attn_mask = torch.zeros((b, 1, 1, t), dtype=q.dtype, device=q.device)
        attn_mask = attn_mask.masked_fill(~safe_valid, torch.finfo(q.dtype).min)
    else:
        row_valid = torch.ones((b, 1, 1, 1), dtype=torch.bool, device=q.device)
        attn_mask = None
    out = F.scaled_dot_product_attention(
        q, k, v, attn_mask=attn_mask, dropout_p=float(dropout_p), is_causal=False
    )
    if key_padding_mask is not None:
        out = out * row_valid.to(dtype=out.dtype)
    return out


def windowed_sdpa(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    window_size: int,
    key_padding_mask: Optional[torch.Tensor] = None,
    attn_bias: Optional[torch.Tensor] = None,
    extra_k: Optional[torch.Tensor] = None,
    extra_v: Optional[torch.Tensor] = None,
    extra_valid: Optional[torch.Tensor] = None,
    chunk_size: int = 256,
    dropout_p: float = 0.0,
) -> torch.Tensor:
    """Sliding-window multi-head attention implemented with SDPA.

    Every query attends to keys in [t-W, t+W] plus, optionally, one
    query-specific extra key (used for the per-bar global summary token).

    Args:
        q, k, v: [B, H, T, head_dim].
        window_size: radius W; L = 2W+1.
        key_padding_mask: [B, T] bool, True for valid keys/queries.
        attn_bias: optional additive logits broadcastable to a local window,
            e.g. the metrical-prior bias [B, 1, T, L].
        extra_k/extra_v: query-specific extra key/value [B, H, T, head_dim].
        extra_valid: [B, T] bool validity of the extra key.
        chunk_size: number of query positions processed per SDPA call.  This
            caps peak GPU memory for full-song sequences (T ~ 8000).
    Returns:
        [B, H, T, head_dim].
    """
    if q.dim() != 4 or k.dim() != 4 or v.dim() != 4:
        raise ValueError("windowed_sdpa expects q/k/v [B,H,T,D]")
    b, h, t, hd = q.shape
    if k.shape != q.shape or v.shape != q.shape:
        raise ValueError("windowed_sdpa requires equal q/k/v shapes in this model")
    if t == 0:
        return q.new_zeros((b, h, 0, hd))
    w = int(window_size)
    if w < 0:
        raise ValueError("window_size must be >= 0")
    local_len = 2 * w + 1
    device = q.device
    dtype = q.dtype
    offsets = torch.arange(-w, w + 1, device=device)
    base = torch.arange(t, device=device).unsqueeze(1)
    idx = base + offsets.unsqueeze(0)               # [T, L]
    in_bounds = (idx >= 0) & (idx < t)              # [T, L]

    k_pad = F.pad(k, (0, 0, w, w), mode="constant", value=0.0)
    v_pad = F.pad(v, (0, 0, w, w), mode="constant", value=0.0)
    # unfold appends the window dimension; rearrange to [B,H,T,L,D].
    k_win = k_pad.unfold(2, local_len, 1).permute(0, 1, 2, 4, 3)
    v_win = v_pad.unfold(2, local_len, 1).permute(0, 1, 2, 4, 3)

    if key_padding_mask is not None:
        mask = key_padding_mask.to(device=device).bool()
        if mask.shape != (b, t):
            raise ValueError(f"key_padding_mask must be [B,T], got {tuple(mask.shape)}")
        mask_pad = F.pad(mask.to(dtype=torch.float32), (w, w), value=0.0)
        key_valid = mask_pad.unfold(1, local_len, 1).bool()  # [B,T,L]
        key_valid = key_valid & in_bounds.unsqueeze(0)
    else:
        mask = torch.ones((b, t), dtype=torch.bool, device=device)
        key_valid = in_bounds.unsqueeze(0).expand(b, -1, -1).clone()

    has_extra = extra_k is not None or extra_v is not None
    if has_extra:
        if extra_k is None or extra_v is None:
            raise ValueError("extra_k and extra_v must be provided together")
        if extra_k.dim() == 4:
            extra_k = extra_k.unsqueeze(3)          # [B,H,T,1,hd]
            extra_v = extra_v.unsqueeze(3)
        if extra_k.dim() != 5 or extra_k.shape[0] != b or extra_k.shape[1] != h or extra_k.shape[2] != t or extra_k.shape[4] != hd:
            raise ValueError("extra_k/extra_v must have shape [B,H,T,N,head_dim]")
        if extra_v.shape != extra_k.shape:
            raise ValueError("extra_k and extra_v must share shape")
        n_extra = extra_k.shape[3]
        k_win = torch.cat((k_win, extra_k), dim=3)       # [B,H,T,L+N,D]
        v_win = torch.cat((v_win, extra_v), dim=3)
        if extra_valid is None:
            extra_ok = torch.ones((b, t, n_extra), dtype=torch.bool, device=device)
        else:
            extra_ok = extra_valid.to(device=device).bool()
            if extra_ok.dim() == 2:
                extra_ok = extra_ok.unsqueeze(-1).expand(-1, -1, n_extra)
            if extra_ok.shape != (b, t, n_extra):
                raise ValueError("extra_valid must be [B,T] or [B,T,N]")
        extra_ok = extra_ok & mask.unsqueeze(-1)
        key_valid = torch.cat((key_valid, extra_ok), dim=-1)
    key_len = key_valid.shape[-1]

    bias = None
    if attn_bias is not None:
        bias = _expand_attention_bias(attn_bias, b, h, t, local_len, key_len, dtype)

    out = q.new_zeros((b, h, t, hd))
    chunk = max(1, int(chunk_size))
    neg_inf = torch.finfo(dtype).min
    for start in range(0, t, chunk):
        end = min(t, start + chunk)
        q_c = q[:, :, start:end]                    # [B,H,Q,hd]
        k_c = k_win[:, :, start:end]                # [B,H,Q,key_len,hd]
        v_c = v_win[:, :, start:end]
        valid_c = key_valid[:, start:end]            # [B,Q,key_len]
        qn = end - start

        has_any = valid_c.any(dim=-1)                # [B,Q]
        safe_valid = valid_c.clone()
        safe_valid[..., 0] = safe_valid[..., 0] | (~has_any)

        q2 = q_c.permute(0, 2, 1, 3).reshape(b * qn, h, 1, hd)
        k2 = k_c.permute(0, 2, 1, 3, 4).reshape(b * qn, h, key_len, hd)
        v2 = v_c.permute(0, 2, 1, 3, 4).reshape(b * qn, h, key_len, hd)
        mask2 = torch.zeros((b * qn, 1, 1, key_len), dtype=dtype, device=device)
        mask2 = mask2.masked_fill(~safe_valid.reshape(b * qn, 1, 1, key_len), neg_inf)
        if bias is not None:
            bias_c = bias[:, :, start:end]           # [B,H,Q,key_len]
            bias2 = bias_c.permute(0, 2, 1, 3).reshape(b * qn, h, 1, key_len)
            mask2 = mask2 + bias2
        out2 = F.scaled_dot_product_attention(
            q2, k2, v2, attn_mask=mask2, dropout_p=float(dropout_p), is_causal=False
        )  # [B*Q, H, 1, hd]
        out_c = out2.reshape(b, qn, h, hd).permute(0, 2, 1, 3)
        out_c = out_c * has_any.to(dtype=dtype)[:, None, :, None]
        out[:, :, start:end] = out_c
    return out


# ---------------------------------------------------------------------------
# Attention blocks
# ---------------------------------------------------------------------------
class LocalWindowAttention(nn.Module):
    """Multi-head self-attention with local or full SDPA.

    Supports:
      * 1-D RoPE for the audio stream,
      * dual-scale RoPE for the chart stream,
      * one aggregated global summary token per bar (query-specific extra key).
    """

    def __init__(
        self,
        d_model: int,
        n_heads: int,
        window_size: int = 96,
        dropout: float = 0.0,
        use_rope: Optional[str] = "1d",
        rope_base: float = 10000.0,
        max_full_attention: Optional[int] = None,
        max_seq_len: Optional[int] = None,
        attn_dropout: float = 0.0,
        chunk_size: int = 256,
    ) -> None:
        super().__init__()
        if d_model % n_heads != 0:
            raise ValueError(f"d_model={d_model} must be divisible by n_heads={n_heads}")
        self.d_model = int(d_model)
        self.n_heads = int(n_heads)
        self.head_dim = self.d_model // self.n_heads
        self.window_size = int(window_size)
        self.max_full_attention = None if max_full_attention is None else int(max_full_attention)
        self.max_seq_len = max_seq_len
        self.chunk_size = int(chunk_size)
        self.q_proj = nn.Linear(d_model, d_model)
        self.k_proj = nn.Linear(d_model, d_model)
        self.v_proj = nn.Linear(d_model, d_model)
        self.out_proj = nn.Linear(d_model, d_model)
        self.dropout = nn.Dropout(float(dropout))
        self.attn_dropout = float(attn_dropout)

        self.use_rope = use_rope
        if use_rope == "1d":
            self.rope = RotaryEmbedding1D(self.head_dim, base=rope_base)
        elif use_rope == "dual":
            self.rope = DualScaleRoPE(self.head_dim, beat_base=rope_base, ms_base=rope_base)
        elif use_rope in (None, "none"):
            self.rope = None
        else:
            raise ValueError("use_rope must be '1d', 'dual' or None")
        self.distance_bias = WindowDistanceBias(self.n_heads, self.window_size)

    def _append_summaries(
        self,
        sources: list[tuple[torch.Tensor, torch.Tensor, Optional[torch.Tensor]]],
        key_padding_mask: Optional[torch.Tensor],
        k: torch.Tensor,
        v: torch.Tensor,
    ) -> Tuple[Optional[torch.Tensor], Optional[torch.Tensor], Optional[torch.Tensor]]:
        """Project each summary source and gather one key per query."""
        b, h, t, hd = k.shape
        extra_ks: list[torch.Tensor] = []
        extra_vs: list[torch.Tensor] = []
        extra_valids: list[torch.Tensor] = []
        for summary_tokens, ids, valid in sources:
            if summary_tokens is None:
                continue
            if summary_tokens.dim() != 3 or summary_tokens.shape[0] != b:
                raise ValueError("summary tokens must be [B, M, D]")
            m = summary_tokens.shape[1]
            ks = rearrange(self.k_proj(summary_tokens), "b m (h d) -> b h m d", h=h)
            vs = rearrange(self.v_proj(summary_tokens), "b m (h d) -> b h m d", h=h)
            seg = ids.clamp(0, max(0, m - 1))
            gather_idx = repeat(seg, "b t -> b h t d", h=h, d=hd)
            extra_ks.append(torch.gather(ks, 2, gather_idx).unsqueeze(3))
            extra_vs.append(torch.gather(vs, 2, gather_idx).unsqueeze(3))
            if valid is None:
                extra_ok = torch.ones((b, t), dtype=torch.bool, device=k.device)
            else:
                extra_ok = torch.gather(valid.bool(), 1, seg)
            if key_padding_mask is not None:
                extra_ok = extra_ok & key_padding_mask.bool()
            extra_valids.append(extra_ok.unsqueeze(-1))
        if not extra_ks:
            return None, None, None
        return (
            torch.cat(extra_ks, dim=3),
            torch.cat(extra_vs, dim=3),
            torch.cat(extra_valids, dim=-1),
        )

    def _append_summary(
        self,
        summary_tokens: torch.Tensor,
        segment_ids: torch.Tensor,
        segment_valid: Optional[torch.Tensor],
        key_padding_mask: Optional[torch.Tensor],
        k: torch.Tensor,
        v: torch.Tensor,
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Project summaries and gather one summary key for every query."""
        b, h, t, hd = k.shape
        if summary_tokens.dim() != 3 or summary_tokens.shape[0] != b:
            raise ValueError("summary_tokens must be [B, M, D]")
        m = summary_tokens.shape[1]
        ks = self.k_proj(summary_tokens)
        vs = self.v_proj(summary_tokens)
        ks = rearrange(ks, "b m (h d) -> b h m d", h=h)
        vs = rearrange(vs, "b m (h d) -> b h m d", h=h)
        seg = segment_ids.clamp(0, max(0, m - 1))
        gather_idx = repeat(seg, "b t -> b h t d", h=h, d=hd)
        extra_k = torch.gather(ks, 2, gather_idx)       # [B,H,T,hd]
        extra_v = torch.gather(vs, 2, gather_idx)
        if segment_valid is None:
            extra_valid = torch.ones((b, t), dtype=torch.bool, device=k.device)
        else:
            extra_valid = torch.gather(segment_valid.bool(), 1, seg)
        if key_padding_mask is not None:
            extra_valid = extra_valid & key_padding_mask.bool()
        return extra_k, extra_v, extra_valid

    def forward(
        self,
        x: torch.Tensor,
        key_padding_mask: Optional[torch.Tensor] = None,
        positions: Optional[torch.Tensor] = None,
        beat_positions: Optional[torch.Tensor] = None,
        ms_positions: Optional[torch.Tensor] = None,
        attn_bias: Optional[torch.Tensor] = None,
        summary_tokens: Optional[torch.Tensor] = None,
        segment_ids: Optional[torch.Tensor] = None,
        segment_valid: Optional[torch.Tensor] = None,
        physical_ms: Optional[torch.Tensor] = None,
        hierarchical_summaries: Optional[list[tuple[torch.Tensor, torch.Tensor, Optional[torch.Tensor]]]] = None,
        full_attention: bool = False,
    ) -> torch.Tensor:
        # x: [B, T, D]
        if x.dim() != 3 or x.shape[-1] != self.d_model:
            raise ValueError(f"LocalWindowAttention expected [B,T,{self.d_model}], got {tuple(x.shape)}")
        b, t, _ = x.shape
        h = self.n_heads
        hd = self.head_dim
        mask = None if key_padding_mask is None else key_padding_mask.bool()
        q = rearrange(self.q_proj(x), "b t (h d) -> b h t d", h=h)
        k = rearrange(self.k_proj(x), "b t (h d) -> b h t d", h=h)
        v = rearrange(self.v_proj(x), "b t (h d) -> b h t d", h=h)

        if self.rope is not None:
            if self.use_rope == "1d":
                pos = positions
                if pos is None:
                    pos = torch.arange(t, device=x.device).unsqueeze(0).expand(b, -1)
                q, k = self.rope.apply_rope(q, k, pos)
            else:
                bp = beat_positions
                mp = ms_positions
                if bp is None:
                    bp = torch.arange(t, device=x.device).unsqueeze(0).expand(b, -1)
                if mp is None:
                    mp = bp.float()
                q, k = self.rope.apply_rope(q, k, bp, mp)

        extra_k = extra_v = extra_valid = None
        sources: list[tuple[torch.Tensor, torch.Tensor, Optional[torch.Tensor]]] = []
        if summary_tokens is not None:
            if segment_ids is None:
                raise ValueError("segment_ids are required with summary_tokens")
            sources.append((summary_tokens, segment_ids, segment_valid))
        if hierarchical_summaries:
            for tokens, ids, valid in hierarchical_summaries:
                if tokens is not None:
                    if ids is None:
                        raise ValueError("segment ids are required for every hierarchical summary")
                    sources.append((tokens, ids, valid))
        if sources:
            extra_k, extra_v, extra_valid = self._append_summaries(sources, mask, k, v)

        combined_bias = attn_bias
        if physical_ms is not None and self.window_size > 0:
            distance_bias = self.distance_bias(physical_ms.to(device=x.device))
            if combined_bias is None:
                combined_bias = distance_bias
            else:
                local_len = 2 * self.window_size + 1
                expanded = _expand_attention_bias(
                    combined_bias, b, h, t, local_len, local_len, x.dtype
                )
                combined_bias = expanded + distance_bias.to(dtype=expanded.dtype)

        can_be_full = full_attention and not sources
        if can_be_full:
            out = _full_sdpa(q, k, v, mask, self.attn_dropout if self.training else 0.0)
        else:
            out = windowed_sdpa(
                q,
                k,
                v,
                window_size=max(0, self.window_size),
                key_padding_mask=mask,
                attn_bias=combined_bias,
                extra_k=extra_k,
                extra_v=extra_v,
                extra_valid=extra_valid,
                chunk_size=self.chunk_size,
                dropout_p=self.attn_dropout if self.training else 0.0,
            )
        # [B,H,T,hd] -> [B,T,D]
        out = rearrange(out, "b h t d -> b t (h d)")
        return self.dropout(self.out_proj(out))


class SlidingWindowTransformerBlock(nn.Module):
    """Pre-RMSNorm Transformer block with local SDPA and SwiGLU FFN."""

    def __init__(
        self,
        d_model: int,
        n_heads: int,
        d_ff: int,
        window_size: int = 96,
        dropout: float = 0.1,
        use_rope: Optional[str] = "1d",
        rope_base: float = 10000.0,
        attn_dropout: float = 0.0,
        max_full_attention: Optional[int] = None,
        max_seq_len: Optional[int] = None,
        chunk_size: int = 256,
    ) -> None:
        super().__init__()
        self.norm1 = RMSNorm(d_model)
        self.attn = LocalWindowAttention(
            d_model=d_model,
            n_heads=n_heads,
            window_size=window_size,
            dropout=dropout,
            use_rope=use_rope,
            rope_base=rope_base,
            max_full_attention=max_full_attention,
            max_seq_len=max_seq_len,
            attn_dropout=attn_dropout,
            chunk_size=chunk_size,
        )
        self.norm2 = RMSNorm(d_model)
        self.ffn = SwiGLU(d_model, d_ff, dropout=dropout)
        self.dropout = nn.Dropout(float(dropout))
        self.max_full_attention = max_full_attention

    def forward(
        self,
        x: torch.Tensor,
        key_padding_mask: Optional[torch.Tensor] = None,
        positions: Optional[torch.Tensor] = None,
        beat_positions: Optional[torch.Tensor] = None,
        ms_positions: Optional[torch.Tensor] = None,
        attn_bias: Optional[torch.Tensor] = None,
        summary_tokens: Optional[torch.Tensor] = None,
        segment_ids: Optional[torch.Tensor] = None,
        segment_valid: Optional[torch.Tensor] = None,
        physical_ms: Optional[torch.Tensor] = None,
        hierarchical_summaries: Optional[list[tuple[torch.Tensor, torch.Tensor, Optional[torch.Tensor]]]] = None,
        full_attention: bool = False,
    ) -> torch.Tensor:
        # x: [B,T,D] -> [B,T,D]
        h = self.attn(
            self.norm1(x),
            key_padding_mask=key_padding_mask,
            positions=positions,
            beat_positions=beat_positions,
            ms_positions=ms_positions,
            attn_bias=attn_bias,
            summary_tokens=summary_tokens,
            segment_ids=segment_ids,
            segment_valid=segment_valid,
            physical_ms=physical_ms,
            hierarchical_summaries=hierarchical_summaries,
            full_attention=full_attention,
        )
        x = x + self.dropout(h)
        x = x + self.dropout(self.ffn(self.norm2(x)))
        return x

class DilatedSelfAttention(nn.Module):
    """Sparse long-range attention over a few dilated offsets.

    For each query t, keys are taken at t + offsets (for example +/-192 and
    +/-384 grid steps).  This adds phrase-level context at very low cost while
    the main attention remains local.  All attention math is SDPA.
    """

    def __init__(
        self,
        d_model: int,
        n_heads: int,
        offsets: tuple[int, ...] = (-384, -192, 192, 384),
        dropout: float = 0.0,
        attn_dropout: float = 0.0,
        use_rope: str = "dual",
        rope_base: float = 10000.0,
    ) -> None:
        super().__init__()
        if d_model % n_heads != 0:
            raise ValueError("d_model must be divisible by n_heads")
        if not offsets:
            raise ValueError("DilatedSelfAttention needs at least one offset")
        self.d_model = int(d_model)
        self.n_heads = int(n_heads)
        self.head_dim = self.d_model // self.n_heads
        self.offsets = tuple(int(value) for value in offsets)
        self.num_offsets = len(self.offsets)
        self.q_proj = nn.Linear(d_model, d_model)
        self.k_proj = nn.Linear(d_model, d_model)
        self.v_proj = nn.Linear(d_model, d_model)
        self.out_proj = nn.Linear(d_model, d_model)
        self.dropout = nn.Dropout(float(dropout))
        self._attn_dropout = float(attn_dropout)
        self.use_rope = str(use_rope)
        if self.use_rope == "dual":
            self.rope = DualScaleRoPE(self.head_dim, beat_base=rope_base, ms_base=rope_base)
        elif self.use_rope == "1d":
            self.rope = RotaryEmbedding1D(self.head_dim, base=rope_base)
        else:
            self.rope = None

    def forward(
        self,
        x: torch.Tensor,
        key_padding_mask: Optional[torch.Tensor] = None,
        positions: Optional[torch.Tensor] = None,
        beat_positions: Optional[torch.Tensor] = None,
        ms_positions: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        b, t, d = x.shape
        if t == 0:
            return x
        mask = None if key_padding_mask is None else key_padding_mask.bool()
        h = self.n_heads
        hd = self.head_dim
        q = rearrange(self.q_proj(x), "b t (h d) -> b h t d", h=h)
        k = rearrange(self.k_proj(x), "b t (h d) -> b h t d", h=h)
        v = rearrange(self.v_proj(x), "b t (h d) -> b h t d", h=h)
        if self.rope is not None:
            if self.use_rope == "dual":
                bp = beat_positions
                mp = ms_positions
                if bp is None:
                    bp = torch.arange(t, device=x.device).unsqueeze(0).expand(b, -1)
                if mp is None:
                    mp = bp.float()
                q, k = self.rope.apply_rope(q, k, bp, mp)
            else:
                pos = positions
                if pos is None:
                    pos = torch.arange(t, device=x.device).unsqueeze(0).expand(b, -1)
                q, k = self.rope.apply_rope(q, k, pos)

        offsets = torch.tensor(self.offsets, device=x.device, dtype=torch.long)
        base = torch.arange(t, device=x.device).unsqueeze(1)
        idx = base + offsets.unsqueeze(0)               # [T,N]
        valid = (idx >= 0) & (idx < t)                  # [T,N]
        safe = idx.clamp(0, t - 1)
        k_g = k[:, :, safe]                             # [B,H,T,N,hd]
        v_g = v[:, :, safe]
        key_valid = valid.unsqueeze(0).expand(b, -1, -1).clone()
        if mask is not None:
            key_mask = mask.gather(1, safe.reshape(1, -1).expand(b, -1)).reshape(b, t, self.num_offsets)
            key_valid = key_valid & key_mask
        # Flatten (B, T) into the SDPA batch dimension.
        q2 = q.permute(0, 2, 1, 3).reshape(b * t, h, 1, hd)
        k2 = k_g.permute(0, 2, 3, 1, 4).reshape(b * t, h, self.num_offsets, hd)
        v2 = v_g.permute(0, 2, 3, 1, 4).reshape(b * t, h, self.num_offsets, hd)
        has_any = key_valid.any(dim=-1)                 # [B,T]
        safe_valid = key_valid.clone()
        safe_valid[..., 0] = safe_valid[..., 0] | (~has_any)
        additive = torch.zeros((b * t, 1, 1, self.num_offsets), dtype=q.dtype, device=q.device)
        additive = additive.masked_fill(
            ~safe_valid.reshape(b * t, 1, 1, self.num_offsets),
            torch.finfo(q.dtype).min,
        )
        out = F.scaled_dot_product_attention(
            q2, k2, v2, attn_mask=additive,
            dropout_p=self.attn_dropout if self.training else 0.0,
            is_causal=False,
        )  # [B*T,H,1,hd]
        out = out.reshape(b, t, h, hd).permute(0, 2, 1, 3)
        if mask is not None:
            out = out * mask.to(dtype=out.dtype)[:, None, :, None]
        out = rearrange(out, "b h t d -> b t (h d)")
        return self.dropout(self.out_proj(out))

    @property
    def attn_dropout(self) -> float:
        return float(getattr(self, "_attn_dropout", 0.0))
