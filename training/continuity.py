"""Cross-modal continuity regularisation.

If two frames have similar audio tokens, their chart tokens should also be
similar.  This is a self-supervised signal: no continuity labels are required.
Only local frame pairs inside the same bar are sampled, so the loss is cheap
even for T=4096 and does not force unrelated sections to collapse together.
"""

from __future__ import annotations

from typing import Optional

import torch
import torch.nn as nn
import torch.nn.functional as F


class CrossModalContinuityLoss(nn.Module):
    """One-sided audio -> chart similarity consistency.

    Let a_i, c_i be L2-normalised audio/chart tokens.  For local pairs (i,j):

        w_ij = relu(cos(a_i, a_j) - margin)
        L = sum(w_ij * (1 - cos(c_i, c_j))) / sum(w_ij)

    The loss only asks: audio-similar frames must have similar chart tokens.
    Audio-dissimilar pairs are not penalised.
    """

    def __init__(
        self,
        window: int = 96,
        pairs_per_token: int = 8,
        min_offset: int = 2,
        audio_margin: float = 0.35,
        variance_weight: float = 0.05,
        negative_weight: float = 0.5,
        same_bar: bool = True,
        eps: float = 1.0e-6,
        d_model: int = 0,
        projection_dim: int = 256,
        projection_dropout: float = 0.1,
        frame_contrastive_weight: float = 0.0,
        frame_samples: int = 256,
        frame_temperature: float = 0.07,
        covariance_weight: float = 0.0,
    ) -> None:
        super().__init__()
        self.window = max(1, int(window))
        self.pairs_per_token = max(1, int(pairs_per_token))
        self.min_offset = max(1, int(min_offset))
        self.audio_margin = float(audio_margin)
        self.variance_weight = float(variance_weight)
        self.negative_weight = max(0.0, float(negative_weight))
        self.same_bar = bool(same_bar)
        self.eps = float(eps)
        self.frame_contrastive_weight = max(0.0, float(frame_contrastive_weight))
        self.frame_samples = max(8, int(frame_samples))
        self.frame_temperature = max(1.0e-3, float(frame_temperature))
        self.covariance_weight = max(0.0, float(covariance_weight))
        self.audio_proj: nn.Module | None = None
        self.chart_proj: nn.Module | None = None
        if int(d_model) > 0:
            proj_dim = max(32, int(projection_dim))
            def make_proj() -> nn.Module:
                return nn.Sequential(
                    nn.LayerNorm(int(d_model)),
                    nn.Linear(int(d_model), proj_dim),
                    nn.GELU(),
                    nn.Dropout(float(projection_dropout)),
                    nn.Linear(proj_dim, proj_dim),
                )
            self.audio_proj = make_proj()
            self.chart_proj = make_proj()

    @staticmethod
    def _gather_tokens(tokens: torch.Tensor, index: torch.Tensor) -> torch.Tensor:
        # tokens [B,T,D], index [B,T,K] -> [B,T,K,D]
        b, t, d = tokens.shape
        k = index.shape[-1]
        gather = index.unsqueeze(-1).expand(-1, -1, -1, d)
        return torch.gather(tokens, 1, gather.reshape(b, t * k, d)).reshape(b, t, k, d)

    def _sample_pairs(
        self,
        mask: torch.Tensor,
        bar_index: Optional[torch.Tensor],
    ) -> tuple[torch.Tensor, torch.Tensor]:
        b, t = mask.shape
        device = mask.device
        max_offset = min(self.window, max(1, t - 1))
        low = min(self.min_offset, max_offset)
        offsets = torch.randint(low, max_offset + 1, (b, t, self.pairs_per_token), device=device)
        signs = torch.where(
            torch.rand((b, t, self.pairs_per_token), device=device) < 0.5,
            -1,
            1,
        )
        base = torch.arange(t, device=device).unsqueeze(0).unsqueeze(-1)
        index = base + signs * offsets
        valid = (index >= 0) & (index < t)
        safe = index.clamp(0, t - 1)
        mask_j = torch.gather(mask.unsqueeze(1).expand(-1, t, -1), 2, safe)
        valid = valid & mask.unsqueeze(-1) & mask_j
        if self.same_bar and bar_index is not None:
            bar_j = torch.gather(bar_index, 1, safe.reshape(b, t * self.pairs_per_token)).reshape(
                b, t, self.pairs_per_token
            )
            valid = valid & (bar_index.unsqueeze(-1) == bar_j)
        return safe, valid

    def forward(
        self,
        audio_tokens: torch.Tensor,
        chart_tokens: torch.Tensor,
        mask: Optional[torch.Tensor] = None,
        bar_index: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        if audio_tokens.dim() != 3 or chart_tokens.dim() != 3:
            raise ValueError("continuity expects audio/chart tokens [B,T,D]")
        if audio_tokens.shape[:2] != chart_tokens.shape[:2]:
            raise ValueError("audio and chart tokens must share [B,T]")
        b, t, _ = audio_tokens.shape
        if mask is None:
            mask = torch.ones((b, t), dtype=torch.bool, device=audio_tokens.device)
        mask = mask.bool()
        zero = audio_tokens.float().sum() * 0.0
        if t <= 1 or int(mask.sum().item()) < 2:
            return zero

        if self.audio_proj is not None:
            audio_tokens = self.audio_proj(audio_tokens)
        if self.chart_proj is not None:
            chart_tokens = self.chart_proj(chart_tokens)
        a = F.normalize(audio_tokens.float(), dim=-1, eps=self.eps)
        c = F.normalize(chart_tokens.float(), dim=-1, eps=self.eps)
        safe, valid = self._sample_pairs(mask, bar_index)
        a_j = self._gather_tokens(a, safe)
        c_j = self._gather_tokens(c, safe)
        a_i = a.unsqueeze(2)
        c_i = c.unsqueeze(2)
        a_sim = (a_i * a_j).sum(dim=-1)
        c_sim = (c_i * c_j).sum(dim=-1)
        valid_f = valid.to(dtype=a_sim.dtype)
        weight = (a_sim - self.audio_margin).clamp_min(0.0) * valid_f
        denom = weight.sum()
        if float(denom.detach().item()) <= self.eps:
            return zero
        loss = (weight * (1.0 - c_sim)).sum() / denom
        if self.negative_weight > 0.0:
            # Audio-dissimilar local pairs should NOT have similar chart tokens.
            negative = (self.audio_margin - a_sim).clamp_min(0.0) * valid_f
            negative_denom = negative.sum()
            if float(negative_denom.detach().item()) > self.eps:
                loss = loss + self.negative_weight * (
                    negative * c_sim.clamp_min(0.0)
                ).sum() / negative_denom
        selected = c[mask]
        if self.variance_weight > 0.0 and selected.shape[0] > 1:
            std = selected.std(dim=0, unbiased=False).mean()
            loss = loss + self.variance_weight * F.relu(1.0 - std)
        if self.covariance_weight > 0.0 and selected.shape[0] > 2:
            centered = selected - selected.mean(dim=0, keepdim=True)
            cov = centered.t() @ centered / max(1, selected.shape[0] - 1)
            off_diag = cov - torch.diag_embed(torch.diagonal(cov))
            loss = loss + self.covariance_weight * off_diag.pow(2).sum() / max(1, off_diag.shape[0])
        if self.frame_contrastive_weight > 0.0:
            flat_a = a.reshape(-1, a.shape[-1])
            flat_c = c.reshape(-1, c.shape[-1])
            flat_mask = mask.reshape(-1).bool()
            valid_idx = flat_mask.nonzero(as_tuple=False).squeeze(-1)
            if valid_idx.numel() > 8:
                count = min(self.frame_samples, int(valid_idx.numel()))
                chosen = valid_idx[torch.randperm(valid_idx.numel(), device=valid_idx.device)[:count]]
                fa = flat_a[chosen]
                fc = flat_c[chosen]
                logits = (fa @ fc.t()) / self.frame_temperature
                labels = torch.arange(count, device=logits.device)
                frame_loss = 0.5 * (F.cross_entropy(logits, labels) +
                                    F.cross_entropy(logits.t(), labels))
                loss = loss + self.frame_contrastive_weight * frame_loss
        return loss

    @torch.no_grad()
    def score(
        self,
        audio_tokens: torch.Tensor,
        chart_tokens: torch.Tensor,
        mask: Optional[torch.Tensor] = None,
        bar_index: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        """Deterministic per-sample continuity score in [0, 1]."""
        b, t, _ = audio_tokens.shape
        if mask is None:
            mask = torch.ones((b, t), dtype=torch.bool, device=audio_tokens.device)
        mask = mask.bool()
        if self.audio_proj is not None:
            audio_tokens = self.audio_proj(audio_tokens)
        if self.chart_proj is not None:
            chart_tokens = self.chart_proj(chart_tokens)
        a = F.normalize(audio_tokens.float(), dim=-1, eps=self.eps)
        c = F.normalize(chart_tokens.float(), dim=-1, eps=self.eps)
        sums = torch.zeros((b,), device=audio_tokens.device, dtype=torch.float32)
        counts = torch.zeros((b,), device=audio_tokens.device, dtype=torch.float32)
        offsets = (1, 2, 4, 8, 16, 24, 32, 48, 64, 96)
        for offset in offsets:
            if offset >= t:
                break
            for sign in (-1, 1):
                index = torch.arange(t, device=audio_tokens.device).unsqueeze(0) + sign * offset
                valid = (index >= 0) & (index < t)
                safe = index.clamp(0, t - 1).expand(b, -1)
                mask_j = torch.gather(mask, 1, safe)
                valid = valid.expand(b, -1) & mask & mask_j
                if self.same_bar and bar_index is not None:
                    bar_j = torch.gather(bar_index, 1, safe)
                    valid = valid & (bar_index == bar_j)
                a_j = self._gather_tokens(a, safe.unsqueeze(-1)).squeeze(2)
                c_j = self._gather_tokens(c, safe.unsqueeze(-1)).squeeze(2)
                a_sim = (a * a_j).sum(dim=-1)
                c_sim = (c * c_j).sum(dim=-1)
                # Soft weighting makes the diagnostic defined even when no
                # pair exceeds the hard training margin.
                weight = torch.sigmoid((a_sim - self.audio_margin) * 4.0) * valid.to(dtype=a_sim.dtype)
                sums = sums + (weight * c_sim).sum(dim=1)
                counts = counts + weight.sum(dim=1)
        return (sums / counts.clamp_min(self.eps)).clamp(0.0, 1.0)
