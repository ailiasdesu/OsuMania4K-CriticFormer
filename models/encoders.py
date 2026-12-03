"""Dual-stream audio encoders and the chart/kinematic transformer encoder."""
from __future__ import annotations

import math
from typing import Optional

import torch
import torch.nn as nn
import torch.nn.functional as F
from einops import rearrange

from models.layers import (
    DilatedSelfAttention,
    RMSNorm,
    SegmentAttentionPool,
    SlidingWindowTransformerBlock,
)


class DepthwiseSeparableConv1d(nn.Module):
    """Residual depthwise-separable 1-D convolution block.

    Shape: [B, C, T] -> [B, C, T].
    """

    def __init__(self, channels: int, kernel_size: int, dropout: float = 0.0) -> None:
        super().__init__()
        padding = int(kernel_size) // 2
        groups = 8
        while groups > 1 and channels % groups != 0:
            groups //= 2
        self.depthwise = nn.Conv1d(
            channels, channels, int(kernel_size), padding=padding,
            groups=channels, bias=False,
        )
        self.norm = nn.GroupNorm(groups, channels)
        self.pointwise = nn.Conv1d(channels, channels, kernel_size=1, bias=True)
        self.dropout = nn.Dropout(float(dropout))

    def forward(self, x: torch.Tensor, mask: Optional[torch.Tensor] = None) -> torch.Tensor:
        # x [B, C, T]
        residual = x
        h = self.depthwise(x)
        h = self.norm(h)
        h = F.gelu(h)
        h = self.pointwise(h)
        h = self.dropout(h)
        if mask is not None:
            h = h * mask.to(dtype=h.dtype).unsqueeze(1)
        return residual + h


class AudioConvConformerEncoder(nn.Module):
    """2 residual conv front-end blocks followed by n transformer blocks.

    Inputs are per-grid-step dual-stream features (80 dims percussion or 84 dims
    harmonic).  The output is a contextualised [B,T,d_model] representation.
    Long sequences use sliding-window SDPA; short sequences (<= max_full_attention)
    use exact full attention for clean gradient flow during tests/fine-tuning.
    """

    def __init__(
        self,
        input_dim: int,
        d_model: int,
        n_heads: int,
        d_ff: int,
        n_layers: int = 4,
        conv_kernels: tuple[int, ...] = (5, 3),
        dropout: float = 0.1,
        local_window: int = 96,
        max_full_attention: int | None = 512,
        rope_base: float = 10000.0,
        grad_checkpointing: bool = True,
        attn_dropout: float = 0.0,
        chunk_size: int = 256,
        loop_count: int = 1,
        downsample_factor: int = 1,
    ) -> None:
        super().__init__()
        self.input_dim = int(input_dim)
        self.d_model = int(d_model)
        self.max_full_attention = max_full_attention
        self.grad_checkpointing = bool(grad_checkpointing)
        self.loop_count = max(1, int(loop_count))
        self.downsample_factor = max(1, int(downsample_factor))
        self.input_proj = nn.Linear(input_dim, d_model)
        self.conv_blocks = nn.ModuleList(
            [
                DepthwiseSeparableConv1d(d_model, kernel_size=int(k), dropout=dropout)
                for k in conv_kernels
            ]
        )
        self.blocks = nn.ModuleList(
            [
                SlidingWindowTransformerBlock(
                    d_model=d_model,
                    n_heads=n_heads,
                    d_ff=d_ff,
                    window_size=local_window,
                    dropout=dropout,
                    use_rope="1d",
                    rope_base=rope_base,
                    attn_dropout=attn_dropout,
                    chunk_size=chunk_size,
                )
                for _ in range(n_layers)
            ]
        )
        self.summary_pool = SegmentAttentionPool(d_model, dropout=dropout)
        self.summary_norm = RMSNorm(d_model)
        if self.downsample_factor > 1:
            self.patch_embed = nn.Linear(d_model * self.downsample_factor, d_model)
            self.fuse_proj = nn.Linear(2 * d_model, d_model)
        else:
            self.patch_embed = None
            self.fuse_proj = None
        self.loop_embeddings = nn.Parameter(torch.zeros(self.loop_count, d_model))
        if self.loop_count > 1:
            with torch.no_grad():
                self.loop_embeddings[1:].normal_(mean=0.0, std=0.02)
        self.final_norm = RMSNorm(d_model)

    def gradient_checkpointing_enable(self) -> None:
        self.grad_checkpointing = True

    def gradient_checkpointing_disable(self) -> None:
        self.grad_checkpointing = False

    def _run_block(
        self,
        block: SlidingWindowTransformerBlock,
        x: torch.Tensor,
        mask: Optional[torch.Tensor],
        positions: torch.Tensor,
        full_attention: bool,
        summary_tokens: Optional[torch.Tensor],
        segment_ids: Optional[torch.Tensor],
        segment_valid: Optional[torch.Tensor],
        physical_ms: Optional[torch.Tensor],
    ) -> torch.Tensor:
        return block(
            x,
            key_padding_mask=mask,
            positions=positions,
            summary_tokens=summary_tokens,
            segment_ids=segment_ids,
            segment_valid=segment_valid,
            physical_ms=physical_ms,
            full_attention=full_attention,
        )

    def forward(
        self,
        x: torch.Tensor,
        attention_mask: Optional[torch.Tensor] = None,
        segment_ids: Optional[torch.Tensor] = None,
        physical_ms: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        # x [B,T,input_dim] -> [B,T,d_model]
        if x.dim() != 3 or x.shape[-1] != self.input_dim:
            raise ValueError(
                f"AudioConvConformerEncoder expected [B,T,{self.input_dim}], got {tuple(x.shape)}"
            )
        mask = None if attention_mask is None else attention_mask.bool()
        if mask is not None:
            x = x * mask.to(dtype=x.dtype).unsqueeze(-1)
        h = self.input_proj(x)                          # [B,T,D]
        # Conv front-end works on [B,C,T].
        h = h.transpose(1, 2).contiguous()              # [B,D,T]
        for block in self.conv_blocks:
            h = block(h, mask)
        h = h.transpose(1, 2)                           # [B,T,D]
        h = h * mask.to(dtype=h.dtype).unsqueeze(-1) if mask is not None else h

        t_hi = h.shape[1]
        h_hi = h
        hand_mask = mask
        work_segment_ids = segment_ids
        work_physical_ms = physical_ms
        factor = self.downsample_factor
        if factor > 1 and t_hi >= factor:
            pad = (-t_hi) % factor
            if pad:
                h_pad = torch.nn.functional.pad(h, (0, 0, 0, pad))
                mask_pad = torch.nn.functional.pad(mask, (0, pad), value=False) if mask is not None else None
                if work_segment_ids is not None:
                    work_segment_ids = torch.nn.functional.pad(
                        work_segment_ids, (0, pad), value=int(work_segment_ids[:, -1].max().item())
                    )
                if work_physical_ms is not None:
                    work_physical_ms = torch.nn.functional.pad(
                        work_physical_ms, (0, pad), value=0.0
                    )
            else:
                h_pad = h
                mask_pad = mask
            t_ds = h_pad.shape[1] // factor
            h = self.patch_embed(h_pad.reshape(h.shape[0], t_ds, factor * self.d_model))
            if mask_pad is not None:
                hand_mask = mask_pad.reshape(h.shape[0], t_ds, factor).any(dim=-1)
            if work_segment_ids is not None:
                work_segment_ids = work_segment_ids[:, ::factor]
            if work_physical_ms is not None:
                work_physical_ms = work_physical_ms[:, ::factor]
            positions = (torch.arange(t_ds, device=h.device) * factor).unsqueeze(0).expand(h.shape[0], -1)
        else:
            positions = torch.arange(t_hi, device=h.device).unsqueeze(0).expand(h.shape[0], -1)
        t = h.shape[1]
        full_attention = bool(
            self.max_full_attention is not None and t <= int(self.max_full_attention)
        )
        for loop_index in range(self.loop_count):
            if loop_index > 0:
                h = h + self.loop_embeddings[loop_index].view(1, 1, -1).to(dtype=h.dtype)
            for block in self.blocks:
                summary_tokens = None
                segment_valid = None
                if work_segment_ids is not None and not full_attention:
                    summaries, segment_valid = self.summary_pool(h, work_segment_ids, hand_mask)
                    summary_tokens = self.summary_norm(summaries)
                if self.grad_checkpointing and self.training and torch.is_grad_enabled():
                    h = torch.utils.checkpoint.checkpoint(
                        self._run_block, block, h, hand_mask, positions, full_attention,
                        summary_tokens, work_segment_ids if not full_attention else None,
                        segment_valid, work_physical_ms,
                        use_reentrant=False,
                    )
                else:
                    h = self._run_block(
                        block, h, hand_mask, positions, full_attention, summary_tokens,
                        work_segment_ids if not full_attention else None, segment_valid,
                        work_physical_ms,
                    )
                if hand_mask is not None:
                    h = h * hand_mask.to(dtype=h.dtype).unsqueeze(-1)
        if factor > 1 and t_hi >= factor:
            h = torch.nn.functional.interpolate(
                h.transpose(1, 2), size=t_hi, mode="linear", align_corners=False
            ).transpose(1, 2)
            h = self.fuse_proj(torch.cat([h_hi, h], dim=-1))
        h = self.final_norm(h)
        if mask is not None:
            h = h * mask.to(dtype=h.dtype).unsqueeze(-1)
        return h


class ChartKinematicTransformerEncoder(nn.Module):
    """Chart state + kinematic transformer with local-global hybrid attention.

    The sequence is represented on the beat-synchronised 1/48 grid.  Each block
    uses sliding-window SDPA (radius W) plus one aggregated global summary token
    per bar, injected as an extra key for every query in that bar.  A dual-scale
    RoPE injects beat-step positions and physical-ms positions simultaneously.
    """

    def __init__(
        self,
        num_states: int = 5,
        num_phases: int = 9,
        kinematic_dim: int = 24,
        beats_per_bar: int = 4,
        subdivision: int = 48,
        d_model: int = 256,
        n_heads: int = 8,
        d_ff: int = 1024,
        n_layers: int = 6,
        local_window: int = 96,
        dropout: float = 0.1,
        grad_checkpointing: bool = True,
        use_dual_rope: bool = True,
        beat_rope_base: float = 10000.0,
        ms_rope_base: float = 10000.0,
        max_bars: int = 256,
        attn_dropout: float = 0.0,
        chunk_size: int = 256,
        loop_count: int = 1,
        downsample_factor: int = 1,
        phrase_bars: int = 4,
        section_bars: int = 16,
        use_hierarchical_summary: bool = True,
        use_dilated: bool = True,
        dilated_offsets: tuple[int, ...] = (-384, -192, 192, 384),
    ) -> None:
        super().__init__()
        self.d_model = int(d_model)
        self.kinematic_dim = int(kinematic_dim)
        self.subdivision = int(subdivision)
        self.beats_per_bar = int(beats_per_bar)
        self.grad_checkpointing = bool(grad_checkpointing)
        self.loop_count = max(1, int(loop_count))
        self.downsample_factor = max(1, int(downsample_factor))
        self.phrase_bars = max(1, int(phrase_bars))
        self.section_bars = max(1, int(section_bars))
        self.use_hierarchical_summary = bool(use_hierarchical_summary)
        self.use_dilated = bool(use_dilated)

        self.state_embedding = nn.Embedding(num_states, d_model)
        self.column_embedding = nn.Embedding(4, d_model)
        self.phase_embedding = nn.Embedding(num_phases, d_model)
        self.kin_proj = nn.Sequential(
            nn.Linear(kinematic_dim, d_model),
            nn.GELU(),
            nn.Linear(d_model, d_model),
        )
        self.phase_trig_proj = nn.Linear(2, d_model)
        self.delta_proj = nn.Linear(1, d_model)
        self.in_norm = RMSNorm(d_model)
        self.summary_norm = RMSNorm(d_model)
        self.bar_embedding = nn.Embedding(int(max_bars), d_model)
        self.bar_pool = SegmentAttentionPool(d_model, dropout=dropout)
        self.phrase_pool = SegmentAttentionPool(d_model, dropout=dropout)
        self.section_pool = SegmentAttentionPool(d_model, dropout=dropout)
        self.phrase_embedding = nn.Embedding(
            max(2, int(max_bars) // self.phrase_bars + 2), d_model
        )
        self.section_embedding = nn.Embedding(
            max(2, int(max_bars) // self.section_bars + 2), d_model
        )
        self.dropout = nn.Dropout(float(dropout))

        self.rope_mode = "dual" if use_dual_rope else "1d"
        rope_base = beat_rope_base if use_dual_rope else beat_rope_base
        self.blocks = nn.ModuleList(
            [
                SlidingWindowTransformerBlock(
                    d_model=d_model,
                    n_heads=n_heads,
                    d_ff=d_ff,
                    window_size=local_window,
                    dropout=dropout,
                    use_rope=self.rope_mode,
                    rope_base=rope_base,
                    attn_dropout=attn_dropout,
                    chunk_size=chunk_size,
                )
                for _ in range(n_layers)
            ]
        )
        self.dilated_layers = nn.ModuleList(
            [
                DilatedSelfAttention(
                    d_model=d_model,
                    n_heads=n_heads,
                    offsets=tuple(int(value) for value in dilated_offsets),
                    dropout=dropout,
                    attn_dropout=attn_dropout,
                    use_rope=self.rope_mode,
                    rope_base=rope_base,
                )
                for _ in range(n_layers)
            ]
        ) if self.use_dilated else nn.ModuleList()
        self.dilated_norms = nn.ModuleList(
            [RMSNorm(d_model) for _ in range(n_layers)]
        ) if self.use_dilated else nn.ModuleList()
        if self.downsample_factor > 1:
            self.highres_conv = DepthwiseSeparableConv1d(d_model, kernel_size=5, dropout=dropout)
            self.highres_norm = RMSNorm(d_model)
            self.patch_embed = nn.Linear(d_model * self.downsample_factor, d_model)
            self.fuse_proj = nn.Linear(2 * d_model, d_model)
        else:
            self.highres_conv = None
            self.highres_norm = None
            self.patch_embed = None
            self.fuse_proj = None
        self.loop_embeddings = nn.Parameter(torch.zeros(self.loop_count, d_model))
        if self.loop_count > 1:
            with torch.no_grad():
                self.loop_embeddings[1:].normal_(mean=0.0, std=0.02)
        self.final_norm = RMSNorm(d_model)

    def gradient_checkpointing_enable(self) -> None:
        self.grad_checkpointing = True

    def gradient_checkpointing_disable(self) -> None:
        self.grad_checkpointing = False

    def _embed(
        self,
        states: torch.Tensor,
        kin: torch.Tensor,
        phase_id: torch.Tensor,
        phase_sin: torch.Tensor,
        phase_cos: torch.Tensor,
        delta_ms: torch.Tensor,
    ) -> torch.Tensor:
        b, t, c = states.shape
        if c != 4:
            raise ValueError(f"expected 4 columns, got {c}")
        state_ids = states.long().clamp(0, self.state_embedding.num_embeddings - 1)
        # [B,T,4,D], plus fixed column identity.
        state_e = self.state_embedding(state_ids)
        col_e = self.column_embedding(
            torch.arange(4, device=states.device).unsqueeze(0).unsqueeze(0)
        )
        chart_state = (state_e + col_e).sum(dim=2)       # [B,T,D]
        phase_e = self.phase_embedding(phase_id.long().clamp(0, self.phase_embedding.num_embeddings - 1))
        kin_e = self.kin_proj(kin.float())               # [B,T,D]
        trig = torch.stack((phase_sin.float(), phase_cos.float()), dim=-1)
        trig_e = self.phase_trig_proj(trig)
        # Physical grid width as a log-normalised scalar: 0 -> 0, ~1 -> 1s.
        delta_feat = torch.log1p(delta_ms.float().clamp_min(0.0)) / math.log(1001.0)
        delta_e = self.delta_proj(delta_feat.unsqueeze(-1))
        emb = chart_state + phase_e + kin_e + trig_e + delta_e
        return self.in_norm(emb)

    def vpc_history_tokens(
        self,
        states: torch.Tensor,
        phase_id: torch.Tensor,
        phase_sin: torch.Tensor,
        phase_cos: torch.Tensor,
        delta_ms: torch.Tensor,
        attention_mask: torch.Tensor,
    ) -> torch.Tensor:
        """Encode each grid step independently; PriorPredictor shifts by one.

        Do not add whole-chart kinematics or any contextualized tokens here.
        Use a column-dependent gain rather than summing additive column
        embeddings, since the latter cannot distinguish lane permutations.
        """
        if states.ndim != 3 or states.shape[-1] != 4:
            raise ValueError("VPC history requires four chart columns")
        state_ids = states.long().clamp(0, self.state_embedding.num_embeddings - 1)
        columns = torch.arange(4, device=states.device)
        gain = 1.0 + torch.tanh(self.column_embedding(columns))
        state = (self.state_embedding(state_ids) * gain).sum(dim=2)
        phase = self.phase_embedding(phase_id.long().clamp(0, self.phase_embedding.num_embeddings - 1))
        trig = self.phase_trig_proj(torch.stack((phase_sin.float(), phase_cos.float()), dim=-1))
        width = torch.log1p(delta_ms.float().clamp_min(0.0)) / math.log(1001.0)
        history = self.in_norm(state + phase + trig + self.delta_proj(width.unsqueeze(-1)))
        return history.masked_fill(~attention_mask.bool().unsqueeze(-1), 0.0)

    def _hierarchical_summaries(
        self,
        x: torch.Tensor,
        bar_index: torch.Tensor,
        mask: Optional[torch.Tensor],
    ) -> list[tuple[torch.Tensor, torch.Tensor, torch.Tensor]]:
        """Build learned bar, phrase and section summary keys."""
        bar_index = bar_index.long()
        bar_summaries, bar_valid = self.bar_pool(x, bar_index, mask)
        bar_count = bar_summaries.shape[1]
        bar_ids = torch.arange(bar_count, device=x.device).clamp(
            0, self.bar_embedding.num_embeddings - 1
        )
        bar_summaries = bar_summaries + self.bar_embedding(bar_ids).unsqueeze(0).to(
            dtype=bar_summaries.dtype
        )
        bar_summaries = self.summary_norm(bar_summaries)

        phrase_ids = torch.div(bar_index, self.phrase_bars, rounding_mode="floor")
        phrase_summaries, phrase_valid = self.phrase_pool(x, phrase_ids, mask)
        phrase_count = phrase_summaries.shape[1]
        phrase_emb_ids = torch.arange(phrase_count, device=x.device).clamp(
            0, self.phrase_embedding.num_embeddings - 1
        )
        phrase_summaries = phrase_summaries + self.phrase_embedding(phrase_emb_ids).unsqueeze(0).to(
            dtype=phrase_summaries.dtype
        )
        phrase_summaries = self.summary_norm(phrase_summaries)

        section_ids = torch.div(bar_index, self.section_bars, rounding_mode="floor")
        section_summaries, section_valid = self.section_pool(x, section_ids, mask)
        section_count = section_summaries.shape[1]
        section_emb_ids = torch.arange(section_count, device=x.device).clamp(
            0, self.section_embedding.num_embeddings - 1
        )
        section_summaries = section_summaries + self.section_embedding(section_emb_ids).unsqueeze(0).to(
            dtype=section_summaries.dtype
        )
        section_summaries = self.summary_norm(section_summaries)
        return [
            (bar_summaries, bar_index, bar_valid),
            (phrase_summaries, phrase_ids, phrase_valid),
            (section_summaries, section_ids, section_valid),
        ]

    def _run_block(
        self,
        block: SlidingWindowTransformerBlock,
        x: torch.Tensor,
        mask: Optional[torch.Tensor],
        beat_pos: torch.Tensor,
        ms_pos: torch.Tensor,
        summaries: list[tuple[torch.Tensor, torch.Tensor, torch.Tensor]],
        physical_ms: torch.Tensor,
    ) -> torch.Tensor:
        return block(
            x,
            key_padding_mask=mask,
            beat_positions=beat_pos,
            ms_positions=ms_pos,
            physical_ms=physical_ms,
            hierarchical_summaries=summaries,
            full_attention=False,
        )

    def forward(
        self,
        states: torch.Tensor,
        kin: torch.Tensor,
        phase_id: torch.Tensor,
        phase_sin: torch.Tensor,
        phase_cos: torch.Tensor,
        delta_ms: torch.Tensor,
        ms: torch.Tensor,
        bar_index: torch.Tensor,
        attention_mask: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        # states [B,T,4] long, kin [B,T,24], phase_* [B,T], ms/delta [B,T]
        if states.dim() != 3 or states.shape[-1] != 4:
            raise ValueError(f"states must be [B,T,4], got {tuple(states.shape)}")
        mask = None if attention_mask is None else attention_mask.bool()
        bar_index = bar_index.long().clamp_min(0)
        x = self._embed(states, kin, phase_id, phase_sin, phase_cos, delta_ms)
        if mask is not None:
            x = x * mask.to(dtype=x.dtype).unsqueeze(-1)

        b, t_full, d = x.shape
        factor = int(self.downsample_factor)
        use_tds = factor > 1 and t_full >= factor
        x_hi = x
        if use_tds:
            h_hi = x.transpose(1, 2).contiguous()
            h_hi = self.highres_conv(h_hi, mask)
            h_hi = self.highres_norm(h_hi.transpose(1, 2))
            if mask is not None:
                h_hi = h_hi * mask.to(dtype=h_hi.dtype).unsqueeze(-1)
            pad = (-t_full) % factor
            if pad:
                x_pad = torch.nn.functional.pad(x, (0, 0, 0, pad))
                mask_pad = torch.nn.functional.pad(mask, (0, pad), value=False) if mask is not None else None
                bar_pad = torch.nn.functional.pad(bar_index, (0, pad), value=0)
                ms_pad = torch.nn.functional.pad(ms, (0, pad), value=0.0)
            else:
                x_pad, mask_pad, bar_pad, ms_pad = x, mask, bar_index, ms
            t_ds = x_pad.shape[1] // factor
            x = self.patch_embed(x_pad.reshape(b, t_ds, factor * d))
            if mask_pad is not None:
                mask_work = mask_pad.reshape(b, t_ds, factor).any(dim=-1)
            else:
                mask_work = None
            bar_work = bar_pad[:, ::factor]
            ms_work = ms_pad[:, ::factor]
            beat_pos = (torch.arange(t_ds, device=x.device, dtype=torch.float32) * factor)
            beat_pos = beat_pos.unsqueeze(0).expand(b, -1)
            origin = ms_work[:, :1].to(device=x.device, dtype=torch.float32)
            ms_pos = (ms_work.to(device=x.device, dtype=torch.float32) - origin) / 10.0
        else:
            mask_work = mask
            bar_work = bar_index
            ms_work = ms
            t_ds = t_full
            beat_pos = torch.arange(t_ds, device=x.device, dtype=torch.float32)
            beat_pos = beat_pos.unsqueeze(0).expand(b, -1)
            if t_ds > 1:
                origin = ms_work[:, :1].to(device=x.device, dtype=torch.float32)
                ms_pos = (ms_work.to(device=x.device, dtype=torch.float32) - origin) / 10.0
            else:
                ms_pos = torch.zeros((b, t_ds), device=x.device, dtype=torch.float32)
        if mask_work is not None:
            ms_pos = ms_pos * mask_work.to(dtype=ms_pos.dtype)
        physical_ms = ms_work.to(device=x.device, dtype=torch.float32)

        for loop_index in range(self.loop_count):
            if loop_index > 0:
                x = x + self.loop_embeddings[loop_index].view(1, 1, -1).to(dtype=x.dtype)
            for layer_index, block in enumerate(self.blocks):
                summaries = self._hierarchical_summaries(x, bar_work, mask_work)
                if self.grad_checkpointing and self.training and torch.is_grad_enabled():
                    x = torch.utils.checkpoint.checkpoint(
                        self._run_block,
                        block,
                        x,
                        mask_work,
                        beat_pos,
                        ms_pos,
                        summaries,
                        physical_ms,
                        use_reentrant=False,
                    )
                else:
                    x = self._run_block(
                        block, x, mask_work, beat_pos, ms_pos, summaries, physical_ms
                    )
                if self.use_dilated and len(self.dilated_layers) > 0:
                    dilated_input = self.dilated_norms[layer_index](x)
                    dilation = self.dilated_layers[layer_index](
                        dilated_input,
                        key_padding_mask=mask_work,
                        beat_positions=beat_pos,
                        ms_positions=ms_pos,
                    )
                    x = x + self.dropout(dilation)
                if mask_work is not None:
                    x = x * mask_work.to(dtype=x.dtype).unsqueeze(-1)
        if use_tds:
            x = torch.nn.functional.interpolate(
                x.transpose(1, 2), size=t_full, mode="linear", align_corners=False
            ).transpose(1, 2)
            x = self.fuse_proj(torch.cat([h_hi, x], dim=-1))
        x = self.final_norm(x)
        if mask is not None:
            x = x * mask.to(dtype=x.dtype).unsqueeze(-1)
        return x
