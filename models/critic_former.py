"""Top-level OsuMania4K-CriticFormer model.

The model wires together:
  dual-stream audio encoders -> chart encoder -> dump-aware gated fusion ->
  novelty/VPC estimation -> multi-task scoring / anomaly / critique heads.
Supervised losses are deliberately kept outside this module; the trainer in
training/trainer.py composes them from the returned tensors.
"""
from __future__ import annotations

from typing import Dict, Mapping, Optional

import torch
import torch.nn as nn
import torch.nn.functional as F

from models.encoders import AudioConvConformerEncoder, ChartKinematicTransformerEncoder
from models.gated_cross_attn import GatedCrossAttentionFusion, NoveltyVPC
from models.heads import (
    AccentWeightHead,
    AnomalyHead,
    CritiqueDecoder,
    PerceiverResampler,
    ScoreHead,
    StateReconstructionHead,
)
from models.layers import RMSNorm, segment_summaries


class OsuMania4KCriticFormer(nn.Module):
    """Full multimodal critic model for osu!mania 4K charts."""

    def __init__(self, config: dict) -> None:
        super().__init__()
        self.config = config
        data_cfg = config["data"]
        model_cfg = config["model"]
        audio_cfg = model_cfg["audio_encoder"]
        chart_cfg = model_cfg["chart_encoder"]
        fusion_cfg = model_cfg["fusion"]
        vpc_cfg = model_cfg["vpc"]
        heads_cfg = model_cfg["heads"]
        self.d_model = int(model_cfg["d_model"])
        self.n_heads = int(model_cfg["n_heads"])
        self.num_columns = int(data_cfg.get("num_columns", 4))
        self.num_states = int(data_cfg.get("state_categories", 5))
        self.perc_dim = int(data_cfg.get("perc_dim", 80))
        self.harm_dim = int(data_cfg.get("harm_dim", 84))
        self.audio_dim = int(data_cfg.get("audio_dim", 164))
        self.score_dim = int(heads_cfg.get("score_dim", 5))
        self.score_names = list(heads_cfg.get("score_names", []))
        self.top_k = int(heads_cfg.get("top_k_windows", 8))
        self.window_radius_bars = int(heads_cfg.get("window_radius_bars", 1))
        self.gradient_checkpointing = bool(model_cfg.get("gradient_checkpointing", True))

        common_audio_kwargs = dict(
            d_model=self.d_model,
            n_heads=self.n_heads,
            d_ff=int(audio_cfg.get("d_ff", model_cfg.get("d_ff", 1024))),
            n_layers=int(audio_cfg.get("n_layers", 4)),
            conv_kernels=tuple(audio_cfg.get("conv_kernels", [5, 3])),
            dropout=float(model_cfg.get("dropout", 0.1)),
            local_window=int(audio_cfg.get("local_window", 96)),
            max_full_attention=audio_cfg.get("max_full_attention", 512),
            rope_base=float(audio_cfg.get("rope_base", 10000.0)),
            grad_checkpointing=bool(audio_cfg.get("grad_checkpointing", True)),
            attn_dropout=float(model_cfg.get("attn_dropout", 0.0)),
            loop_count=int(audio_cfg.get("loop_count", 1)),
        )
        perc_kwargs = dict(common_audio_kwargs)
        harm_kwargs = dict(common_audio_kwargs)
        perc_kwargs["downsample_factor"] = int(audio_cfg.get("perc_downsample_factor", 1))
        harm_kwargs["downsample_factor"] = int(audio_cfg.get("harmonic_downsample_factor", 2))
        self.audio_encoder_perc = AudioConvConformerEncoder(input_dim=self.perc_dim, **perc_kwargs)
        self.audio_encoder_harm = AudioConvConformerEncoder(input_dim=self.harm_dim, **harm_kwargs)
        self.chart_encoder = ChartKinematicTransformerEncoder(
            num_states=self.num_states,
            num_phases=int(data_cfg.get("phase_categories", 9)),
            kinematic_dim=int(data_cfg.get("kinematic_dim", 24)),
            beats_per_bar=int(data_cfg.get("beats_per_bar", 4)),
            subdivision=int(data_cfg.get("grid_subdivision", 48)),
            d_model=self.d_model,
            n_heads=self.n_heads,
            d_ff=int(chart_cfg.get("d_ff", model_cfg.get("d_ff", 1024))),
            n_layers=int(chart_cfg.get("n_layers", 6)),
            local_window=int(chart_cfg.get("local_window", 96)),
            dropout=float(model_cfg.get("dropout", 0.1)),
            grad_checkpointing=bool(chart_cfg.get("grad_checkpointing", True)),
            use_dual_rope=bool(chart_cfg.get("dual_rope", True)),
            beat_rope_base=float(chart_cfg.get("beat_rope_base", 10000.0)),
            ms_rope_base=float(chart_cfg.get("ms_rope_base", 10000.0)),
            max_bars=int(data_cfg.get("max_bar_count", 256)),
            attn_dropout=float(model_cfg.get("attn_dropout", 0.0)),
            loop_count=int(chart_cfg.get("loop_count", 1)),
            downsample_factor=int(chart_cfg.get("downsample_factor", 2)),
            phrase_bars=int(chart_cfg.get("phrase_bars", 4)),
            section_bars=int(chart_cfg.get("section_bars", 16)),
            use_hierarchical_summary=bool(chart_cfg.get("use_hierarchical_summary", True)),
            use_dilated=bool(chart_cfg.get("use_dilated", True)),
            dilated_offsets=tuple(chart_cfg.get("dilated_offsets", [-384, -192, 192, 384])),
        )
        self.fusion = GatedCrossAttentionFusion(
            d_model=self.d_model,
            n_heads=self.n_heads,
            window_size=int(fusion_cfg.get("local_window", 96)),
            dropout=float(fusion_cfg.get("dropout", model_cfg.get("dropout", 0.1))),
            metrical_bias_scale=float(fusion_cfg.get("metrical_bias_scale", 1.0)),
            gate_hidden=int(fusion_cfg.get("gate_hidden", 256)),
            num_phases=int(data_cfg.get("phase_categories", 9)),
            perc_dim=self.perc_dim,
            attn_dropout=float(model_cfg.get("attn_dropout", 0.0)),
            chunk_size=int(fusion_cfg.get("chunk_size", 256)),
        )
        self.vpc = NoveltyVPC(
            d_model=self.d_model,
            hidden_dim=int(vpc_cfg.get("hidden_dim", 256)),
            kernel_size=int(vpc_cfg.get("kernel_size", 5)),
            kl_weight=float(vpc_cfg.get("kl_weight", 0.1)),
            prior_dropout=float(vpc_cfg.get("prior_dropout", 0.0)),
            num_columns=self.num_columns,
            num_states=self.num_states,
            dropout=float(model_cfg.get("dropout", 0.1)),
            temperature=float(vpc_cfg.get("temperature", 1.0)),
        )
        self.novelty_proj = nn.Sequential(
            RMSNorm(2),
            nn.Linear(2, self.d_model),
            nn.GELU(),
            nn.Linear(self.d_model, self.d_model),
        )
        nn.init.zeros_(self.novelty_proj[-1].weight)
        nn.init.zeros_(self.novelty_proj[-1].bias)
        self.scored_norm = RMSNorm(self.d_model)
        self.bar_norm = RMSNorm(self.d_model)
        self.audio_bar_proj = nn.Linear(self.d_model, self.d_model)
        self.chart_bar_proj = nn.Linear(self.d_model, self.d_model)

        critique_cfg = heads_cfg.get("critique", {})
        self.score_head = ScoreHead(
            d_model=self.d_model,
            score_dim=self.score_dim,
            n_queries=int(heads_cfg.get("pooling_queries", 8)),
            n_heads=int(heads_cfg.get("pooling_heads", 4)),
            dropout=float(model_cfg.get("dropout", 0.1)),
            logvar_min=float(heads_cfg.get("score_logvar_min", -6.0)),
            logvar_max=float(heads_cfg.get("score_logvar_max", 3.0)),
        )
        self.anomaly_head = AnomalyHead(
            d_model=self.d_model,
            hidden_dim=int(heads_cfg.get("anomaly_hidden", 256)),
            dropout=float(model_cfg.get("dropout", 0.1)),
        )
        self.state_reconstruction_head = StateReconstructionHead(
            d_model=self.d_model, num_states=self.num_states
        )
        self.accent_head = AccentWeightHead(self.d_model, hidden_dim=128)
        self.perceiver = PerceiverResampler(
            d_model=self.d_model,
            n_latents=int(heads_cfg.get("perceiver_latents", 64)),
            n_layers=int(heads_cfg.get("perceiver_layers", 2)),
            n_heads=int(heads_cfg.get("perceiver_heads", self.n_heads)),
            d_ff=int(heads_cfg.get("perceiver_ff", 1024)),
            dropout=float(model_cfg.get("dropout", 0.1)),
        )
        self.critique_decoder = CritiqueDecoder(config, d_model=self.d_model)
        self.n_latents = int(heads_cfg.get("perceiver_latents", 64))

    # ------------------------------------------------------------------ utils
    def gradient_checkpointing_enable(self) -> None:
        self.gradient_checkpointing = True
        self.audio_encoder_perc.gradient_checkpointing_enable()
        self.audio_encoder_harm.gradient_checkpointing_enable()
        self.chart_encoder.gradient_checkpointing_enable()

    def gradient_checkpointing_disable(self) -> None:
        self.gradient_checkpointing = False
        self.audio_encoder_perc.gradient_checkpointing_disable()
        self.audio_encoder_harm.gradient_checkpointing_disable()
        self.chart_encoder.gradient_checkpointing_disable()

    def decode_critique(
        self,
        prefix: torch.Tensor,
        input_ids: torch.Tensor,
        attention_mask: Optional[torch.Tensor] = None,
        labels: Optional[torch.Tensor] = None,
    ) -> Dict[str, torch.Tensor]:
        return self.critique_decoder(
            prefix, input_ids, target_ids=labels, attention_mask=attention_mask
        )

    def prepare_critique_backend(self) -> list[nn.Parameter]:
        """Load the optional Qwen backend before optimizer construction.

        Local mode is a normal nn.Module and needs no action.  In Qwen/LoRA mode
        the frozen 1.5B base deliberately stays outside the module tree (to keep
        checkpoints small), so the trainer must collect the LoRA trainables from
        the backend explicitly.  Calling this method in local mode is a no-op.
        """
        backend = getattr(self.critique_decoder, "backend", None)
        if backend is None:
            return []
        load = getattr(backend, "load", None)
        if callable(load):
            load()
        params = getattr(backend, "trainable_parameters", None)
        if callable(params):
            return [parameter for parameter in params() if parameter.requires_grad]
        return []

    @staticmethod
    def _get(batch: Mapping[str, torch.Tensor], key: str, default: Optional[torch.Tensor] = None):
        if key in batch and batch[key] is not None:
            return batch[key]
        return default

    # ----------------------------------------------------------------- forward
    def forward(
        self,
        batch: Mapping[str, torch.Tensor],
        stage: int = 1,
        span_mask: Optional[torch.Tensor] = None,
        vpc_targets: Optional[torch.Tensor] = None,
        decode_critique: bool = False,
    ) -> Dict[str, torch.Tensor]:
        audio = batch["audio_features"].float()
        states = batch["states"].long()
        kin = batch["kin"].float()
        if stage == 1 and span_mask is not None:
            # These features were generated from the intact chart; IOI and LN
            # lookahead can expose masked notes even at unmasked positions.
            kin = kin.masked_fill(span_mask.bool().any(dim=1)[:, None, None], 0.0)
        phase_id = batch["phase_id"].long()
        phase_sin = batch["phase_sin"].float()
        phase_cos = batch["phase_cos"].float()
        delta_ms = batch["delta_ms"].float()
        ms = batch["ms"].float()
        bar_index = batch["bar_index"].long()
        attention_mask = self._get(batch, "attention_mask")
        if attention_mask is None:
            attention_mask = torch.ones(states.shape[:2], dtype=torch.bool, device=states.device)
        attention_mask = attention_mask.bool()
        b, t, _ = audio.shape
        if attention_mask.shape != (b, t):
            raise ValueError(f"attention_mask must be [B,T], got {tuple(attention_mask.shape)}")

        perc_audio = audio[..., : self.perc_dim]
        harm_audio = audio[..., self.perc_dim : self.perc_dim + self.harm_dim]

        # [B,T,D] representations
        perc_features = self.audio_encoder_perc(
            perc_audio,
            attention_mask,
            segment_ids=bar_index,
            physical_ms=ms,
        )
        harm_features = self.audio_encoder_harm(
            harm_audio,
            attention_mask,
            segment_ids=bar_index,
            physical_ms=ms,
        )
        chart_features = self.chart_encoder(
            states,
            kin,
            phase_id,
            phase_sin,
            phase_cos,
            delta_ms,
            ms,
            bar_index,
            attention_mask,
        )

        fusion_out = self.fusion(
            chart_features,
            perc_features,
            harm_features,
            perc_audio,
            phase_id,
            attention_mask,
        )
        fused = fusion_out["fused"]

        vpc_target = vpc_targets if vpc_targets is not None else states
        # The scoring encoder is bidirectional. Even a shifted contextual
        # embedding can contain the current target or future chart notes.
        vpc_history = self.chart_encoder.vpc_history_tokens(
            states, phase_id, phase_sin, phase_cos, delta_ms, attention_mask
        )
        vpc_out = self.vpc(
            vpc_history,
            perc_features,
            harm_features,
            targets=vpc_target,
            attention_mask=attention_mask,
        )
        # Novelty context is zero-initialised, so scoring starts from the fused
        # representation and learns how much to trust surprisal / information gain.
        scored = fused + self.novelty_proj(vpc_out["novelty_context"])
        scored = self.scored_norm(scored)
        scored = scored * attention_mask.to(dtype=scored.dtype).unsqueeze(-1)

        # VPC novelty is computed with the true states during masked training.
        # Keep it available to VPC/scoring, but never feed it to reconstruction.
        reconstruction = self.scored_norm(fused) if stage == 1 and span_mask is not None else scored
        states_logits = self.state_reconstruction_head(reconstruction)          # [B,T,4,5]
        accent_weight = self.accent_head(scored, attention_mask)         # [B,T]
        score_out = self.score_head(scored, attention_mask)
        scores = score_out["scores"]                                     # [B,5] in [0,10]
        log_var = score_out["log_var"]

        # ------------------------- bar-level anomaly localisation ----------
        if attention_mask.any():
            num_bars = int(bar_index[attention_mask].max().item()) + 1
        else:
            num_bars = 1
        num_bars = max(1, num_bars)
        bar_summaries, bar_mask = segment_summaries(
            scored, bar_index, attention_mask, num_segments=num_bars
        )
        bar_summaries = self.bar_norm(bar_summaries)
        bar_anomaly_logits = self.anomaly_head(bar_summaries, bar_mask)  # [B,M]
        bar_anomaly_scores = torch.sigmoid(bar_anomaly_logits)

        # Per-bar timing for timestamped critiques.
        bar_times, _ = segment_summaries(
            ms.unsqueeze(-1), bar_index, attention_mask, num_segments=num_bars
        )
        bar_times = bar_times.squeeze(-1)                                # [B,M]

        # Bar-level contrastive representations for L_InfoNCE.
        audio_context = 0.5 * (perc_features + harm_features)
        bar_audio_emb = self.audio_bar_proj(
            segment_summaries(audio_context, bar_index, attention_mask, num_segments=num_bars)[0]
        )
        bar_chart_emb = self.chart_bar_proj(
            segment_summaries(chart_features, bar_index, attention_mask, num_segments=num_bars)[0]
        )

        # ------------------------- top-k window prefix ---------------------
        k = max(1, min(self.top_k, num_bars))
        neg_inf = torch.finfo(bar_anomaly_scores.dtype).min
        masked_scores = bar_anomaly_scores.masked_fill(~bar_mask, neg_inf)
        topk_indices = torch.topk(masked_scores, k=k, dim=1).indices     # [B,K]
        topk_times = torch.gather(bar_times, 1, topk_indices)            # [B,K]
        diff = bar_index.unsqueeze(1) - topk_indices.unsqueeze(-1)        # [B,K,T]
        prefix_mask = (
            (diff.abs() <= self.window_radius_bars).any(dim=1) & attention_mask
        )
        # Ensure every batch row has at least one token for the resampler.
        has_prefix = prefix_mask.any(dim=1, keepdim=True)
        fallback = attention_mask & (~has_prefix)
        prefix_mask = prefix_mask | fallback
        critique_prefix = self.perceiver(scored, prefix_mask)            # [B,Latents,D]

        # decode_critique is a convenience flag for inference code that has a
        # tokenizer available; the forward signature intentionally returns the
        # prefix so the trainer can always decide whether to run the LM head.
        _ = decode_critique
        return {
            "chart_features": chart_features,
            "perc_features": perc_features,
            "harm_features": harm_features,
            "fused_features": fused,
            "scored_features": scored,
            "gate": fusion_out["gate"],
            "gate_scalar": fusion_out["gate_scalar"],
            "accent_weight": accent_weight,
            "states_logits": states_logits,
            "prior_logits": vpc_out["prior_logits"],
            "posterior_logits": vpc_out["posterior_logits"],
            "audio_only_logits": vpc_out["audio_only_logits"],
            "surprisal": vpc_out["surprisal"],
            "info_gain": vpc_out["info_gain"],
            "novelty_context": vpc_out["novelty_context"],
            "vpc_loss": vpc_out["loss"],
            "vpc_prior_ce": vpc_out["prior_ce"],
            "vpc_posterior_ce": vpc_out["posterior_ce"],
            "vpc_kl": vpc_out["kl"],
            "scores": scores,
            "log_var": log_var,
            "overall_score": scores.mean(dim=-1),
            "pooled": score_out["pooled"],
            "bar_summaries": bar_summaries,
            "bar_mask": bar_mask,
            "bar_times_ms": bar_times,
            "bar_anomaly_logits": bar_anomaly_logits,
            "bar_anomaly_scores": bar_anomaly_scores,
            "bar_audio_emb": bar_audio_emb,
            "bar_chart_emb": bar_chart_emb,
            "critique_prefix": critique_prefix,
            "critique_prefix_mask": prefix_mask,
            "critique_topk_bar_indices": topk_indices,
            "critique_times_ms": topk_times,
        }


def build_model(config: dict) -> OsuMania4KCriticFormer:
    """Factory used by the trainer and tests."""
    return OsuMania4KCriticFormer(config)
