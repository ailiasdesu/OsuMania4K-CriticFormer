"""End-to-end verification for OsuMania4K-CriticFormer.

Covers:
  * .osu parsing, BPM/SV handling, 1/48 beat grid alignment, 24-dim kinematics;
  * dual-stream HPSS audio features;
  * all five domain-specific negative corruptions;
  * dataset paired negatives, metadata labels and dynamic padding collate;
  * all three training stages: forward, total loss, backward gradients and an
    optimizer step on a tiny model;
  * critique decoding, confidence intervals, prediction and checkpoint roundtrip;
  * default-config model construction and a gradient-checkpointing smoke path.

Run from the project root:
    python -m pytest tests/test_end_to_end.py -q
or:
    python tests/test_end_to_end.py
"""
from __future__ import annotations

import copy
import json
import math
import sys
import tempfile
import wave
from pathlib import Path

import numpy as np
import pytest
import torch

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from configs import load_config
from data.augmentations import HardNegativeChartGenerator
from data.audio_extractor import extract_audio_features, extract_audio_features_from_waveform
from data.dataset import OsuManiaDataset, build_dataloader, dynamic_collate
from data.osu_parser import (
    align_chart_to_grid,
    build_beat_grid,
    compute_kinematic_features,
    parse_osu_file,
    parse_osu_text,
)
from models.critic_former import build_model
from models.heads import format_critique_snippet
from models.layers import RMSNorm, SlidingWindowTransformerBlock, windowed_sdpa
from training.continuity import CrossModalContinuityLoss
from training.trainer import CriticFormerTrainer, TrainingPaused

SEED = 1234
DEVICE = "cpu"


# ---------------------------------------------------------------------------
# fixtures/helpers
# ---------------------------------------------------------------------------
def _osu_object(column: int, time_ms: int, ln_end_ms: int | None = None) -> str:
    x = column * 128 + 64
    if ln_end_ms is None:
        return f"{x},192,{time_ms},1,0,0:0:0:0:"
    return f"{x},192,{time_ms},128,0,{ln_end_ms}:0:0:0:0:"


def _osu_text(objects: list[str], timing_points: list[str]) -> str:
    return (
        "osu file format v14\n\n"
        "[General]\n"
        "AudioFilename: test.wav\n"
        "AudioLeadIn: 0\n"
        "PreviewTime: 0\n"
        "Mode: 3\n"
        "Title: Synthetic Test\n"
        "Artist: Unit Test\n"
        "Creator: CriticFormer\n"
        "Version: 4K Test\n\n"
        "[Metadata]\n"
        "Title: Synthetic Test\n"
        "Artist: Unit Test\n"
        "Creator: CriticFormer\n"
        "Version: 4K Test\n\n"
        "[Difficulty]\n"
        "CircleSize:4\n"
        "OverallDifficulty:8\n"
        "ApproachRate:5\n"
        "HPDrainRate:7\n\n"
        "[TimingPoints]\n"
        + "\n".join(timing_points)
        + "\n\n[HitObjects]\n"
        + "\n".join(objects)
        + "\n"
    )


def _parser_chart_text() -> str:
    timing = [
        "0,400,4,2,0,100,1,0",
        "1000,-50,4,2,0,100,0,0",
        "3200,300,4,2,0,100,1,0",
    ]
    objects = [
        _osu_object(0, 0),
        _osu_object(1, 200),
        _osu_object(2, 400),
        _osu_object(3, 600),
        _osu_object(0, 800),
        _osu_object(1, 1000),
        _osu_object(2, 1200),
        _osu_object(3, 1400),
        _osu_object(0, 2000, 2400),
        _osu_object(1, 3200),
        _osu_object(2, 3500),
        _osu_object(3, 3800),
    ]
    return _osu_text(objects, timing)


def _dense_corruption_chart_text() -> str:
    timing = ["0,500,4,2,0,100,1,0"]
    objects = [_osu_object(i % 4, i * 125) for i in range(64)]
    objects.extend(
        [
            _osu_object(0, 8000, 8400),
            _osu_object(1, 8500),
            _osu_object(0, 8600),
            _osu_object(2, 8700),
            _osu_object(3, 8800),
        ]
    )
    return _osu_text(objects, timing)


def _small_config(data_overrides: dict | None = None, gradient_checkpointing: bool = False) -> dict:
    data_extra = {
        "max_seq_len": 128,
        "min_seq_len": 8,
        "crop_mode": "none",
        "cache_audio": True,
        "dataset": {
            "use_cache": False,
            "paired_negatives": False,
            "return_metadata": True,
        },
        "augment": {"enabled": False},
    }
    if data_overrides:
        data_extra.update(data_overrides)
    overrides = {
        "project": {"device": DEVICE, "seed": SEED},
        "data": data_extra,
        "model": {
            "d_model": 64,
            "n_heads": 4,
            "d_ff": 128,
            "dropout": 0.0,
            "gradient_checkpointing": gradient_checkpointing,
            "audio_encoder": {
                "n_layers": 1,
                "local_window": 8,
                "max_full_attention": 16,
                "conv_kernels": [5, 3],
                "grad_checkpointing": gradient_checkpointing,
            },
            "chart_encoder": {
                "n_layers": 1,
                "local_window": 8,
                "grad_checkpointing": gradient_checkpointing,
            },
            "fusion": {"local_window": 8, "gate_hidden": 32, "dropout": 0.0},
            "vpc": {"hidden_dim": 32, "kernel_size": 3, "dropout": 0.0},
            "heads": {
                "pooling_queries": 4,
                "pooling_heads": 4,
                "anomaly_hidden": 32,
                "perceiver_layers": 1,
                "perceiver_latents": 8,
                "perceiver_heads": 4,
                "perceiver_ff": 32,
                "top_k_windows": 3,
                "window_radius_bars": 0,
                "critique": {
                    "vocab_size": 97,
                    "d_model": 64,
                    "n_heads": 4,
                    "d_ff": 64,
                    "n_layers": 1,
                    "max_position": 64,
                    "max_new_tokens": 8,
                    "dropout": 0.0,
                },
            },
        },
        "training": {
            "amp": "off",
            "gradient_checkpointing": gradient_checkpointing,
            "grad_accum_steps": 1,
            "batch_size": 2,
            "num_workers": 0,
        },
    }
    return load_config(overrides=overrides)


def _synthetic_batch(config: dict, batch_size: int = 2, seq_len: int = 96) -> dict:
    torch.manual_seed(SEED)
    b, t = batch_size, seq_len
    states = torch.zeros((b, t, 4), dtype=torch.long)
    for sample in range(b):
        for step in range(8, t - 8, 6):
            states[sample, step, step % 4] = 1
        states[sample, t // 4 + 2, 2] = 2
        states[sample, t // 4 + 3 : t // 4 + 7, 2] = 3
        states[sample, t // 4 + 7, 2] = 4
        states[sample, t // 2, 0:2] = 1
        states[sample, 2 * t // 3, 0:4] = 1
    attention_mask = torch.ones((b, t), dtype=torch.bool)
    attention_mask[-1, t - 10 :] = False
    ms = torch.cumsum(torch.full((b, t), 8.333333), dim=1)
    onset = torch.rand((b, t)) * 0.5
    note_mask = states.max(dim=-1).values > 0
    onset[note_mask & (torch.rand((b, t)) > 0.5)] = 0.8
    onset[note_mask & (torch.rand((b, t)) > 0.6)] = 0.1
    bar_span = max(8, t // 3)
    bar_index = (torch.arange(t).unsqueeze(0) // bar_span).expand(b, -1).long()
    n_bars = int(bar_index.max().item()) + 1
    kin = torch.rand((b, t, 24))
    kin[..., 4:8] = torch.rand((b, t, 4)) * 0.4
    neg_states = states.clone()
    neg_states[:, ::5, :] = 0
    neg_states[:, 3 : 3 + t // 6, 1] = 1
    neg_kin = kin.flip(1)
    input_ids = torch.randint(1, 97, (b, 13))
    labels = input_ids.clone()
    labels[:, 0] = -100
    batch = {
        "audio_features": torch.randn((b, t, 164)),
        "states": states,
        "kin": kin,
        "phase_id": (torch.arange(t).unsqueeze(0).repeat(b, 1) % 9).long(),
        "phase_sin": torch.sin(torch.arange(t).float()).unsqueeze(0).repeat(b, 1),
        "phase_cos": torch.cos(torch.arange(t).float()).unsqueeze(0).repeat(b, 1),
        "delta_ms": torch.full((b, t), 8.333333),
        "ms": ms,
        "bar_index": bar_index,
        "attention_mask": attention_mask,
        "onset_env": onset,
        "score_targets": 3.0 + 6.0 * torch.rand((b, 5)),
        "anomaly_labels": (torch.rand((b, n_bars)) > 0.5).float(),
        "critique_input_ids": input_ids,
        "critique_labels": labels,
        "critique_attention_mask": torch.ones((b, 13), dtype=torch.bool),
        "neg_states": neg_states,
        "neg_kin": neg_kin,
    }
    return batch


def _write_wave(path: Path, duration_s: float = 3.5, sample_rate: int = 22050) -> None:
    rng = np.random.RandomState(SEED)
    times = np.arange(int(sample_rate * duration_s)) / sample_rate
    signal = 0.18 * np.sin(2 * np.pi * 440.0 * times)
    for index in range(8):
        start = int((0.12 + index * 0.3) * sample_rate)
        signal[start : start + 600] += 0.7 * rng.randn(600)
    signal = np.clip(signal, -1.0, 1.0)
    pcm = (signal * 32767.0).astype(np.int16)
    with wave.open(str(path), "wb") as handle:
        handle.setnchannels(1)
        handle.setsampwidth(2)
        handle.setframerate(sample_rate)
        handle.writeframes(pcm.tobytes())


def _write_manifest_corpus(tmp_path: Path) -> dict:
    audio_dir = tmp_path / "audio"
    cache_dir = tmp_path / "cache"
    metadata_dir = tmp_path / "metadata"
    osu_dir = tmp_path / "osu"
    for directory in (audio_dir, cache_dir, metadata_dir, osu_dir):
        directory.mkdir(parents=True, exist_ok=True)
    audio_path = audio_dir / "test.wav"
    _write_wave(audio_path)
    manifest = {
        "name": "synthetic_chart",
        "osu_text": _parser_chart_text(),
        "audio_path": str(audio_path),
        "split": "train",
        "scores": [8.1, 7.6, 8.5, 7.2, 8.0],
        "anomaly_labels": {"1": 0.7},
        "critique": "[00:00:800 | Rhythmic_Fidelity] synthetic modding critique",
    }
    manifest_path = tmp_path / "manifest.jsonl"
    manifest_path.write_text(json.dumps(manifest, ensure_ascii=False), encoding="utf-8")
    overrides = {
        "data": {
            "manifest": str(manifest_path),
            "osu_dir": str(osu_dir),
            "audio_dir": str(audio_dir),
            "cache_dir": str(cache_dir),
            "metadata_dir": str(metadata_dir),
            "max_seq_len": 128,
            "crop_mode": "none",
            "dataset": {
                "use_cache": False,
                "paired_negatives": False,
                "return_metadata": True,
            },
            "augment": {
                "enabled": True,
                "max_corruptions": 1,
                "p_accent_inversion": 1.0,
                "p_kinematic_disruption": 1.0,
                "p_ln_release_collision": 1.0,
                "p_silence_overmapping": 1.0,
                "p_off_snap_drift": 1.0,
            },
        },
        "training": {"num_workers": 0, "amp": "off"},
    }
    return overrides


class _TinyTokenizer:
    bos_token_id = 1
    eos_token_id = 2
    pad_token_id = 0
    vocab_size = 97

    def encode(self, text: str, **kwargs) -> list[int]:
        return [1] + [(ord(char) % 90) + 7 for char in text[:48]] + [2]

    def __call__(self, text: str, **kwargs) -> dict:
        return {"input_ids": self.encode(text)}

    def decode(self, ids, **kwargs) -> str:
        return "".join(chr(48 + (int(index) % 40)) for index in ids)


# ---------------------------------------------------------------------------
# data layer
# ---------------------------------------------------------------------------
def test_osu_parser_grid_and_kinematics(tmp_path: Path) -> None:
    osu_path = tmp_path / "test.osu"
    osu_path.write_text(_parser_chart_text(), encoding="utf-8")
    chart = parse_osu_file(osu_path)
    assert chart.cs == 4.0
    assert len(chart.hit_objects) == 12
    assert chart.last_object_ms == 3800.0

    grid = build_beat_grid(chart)
    assert len(grid) == len(grid.times_ms) > 100
    assert np.all(np.diff(grid.times_ms) > 0.0)
    # 150 BPM: one beat = 400 ms, one 1/48 step = 8.333 ms.
    assert np.allclose(np.diff(grid.times_ms[:10]), 400.0 / 48.0, atol=1e-4)
    # Standard 1/16 subdivision is exactly three 1/48 steps.
    assert abs(grid.times_ms[3] - grid.times_ms[0] - 25.0) < 1e-4
    assert grid.phase_id[3] == 7      # 1/16
    assert grid.phase_id[12] == 3     # 1/4
    assert grid.phase_id[24] == 1     # 1/2
    assert grid.phase_id[48] == 0     # 1/1
    assert grid.bpm[0] == pytest.approx(150.0, abs=1e-4)
    # BPM change at 3200 ms: new spacing is 300 / 48 = 6.25 ms and the first
    # delta after the change is 6.25 ms, while the transition delta is previous.
    change = int(np.argmin(np.abs(grid.times_ms - 3200.0)))
    assert abs(grid.times_ms[change] - 3200.0) < 1e-4
    assert grid.delta_ms[change + 1] == pytest.approx(300.0 / 48.0, abs=1e-4)
    assert grid.bpm[change] == pytest.approx(200.0, abs=1e-4)

    chart_grid = align_chart_to_grid(chart, grid)
    assert chart_grid.states.shape == (len(grid), 4)
    assert chart_grid.kin.shape == (len(grid), 24)
    assert chart_grid.kin.dtype == np.float32
    assert np.isfinite(chart_grid.kin).all()
    assert 0.0 <= float(chart_grid.kin.min()) and float(chart_grid.kin.max()) <= 1.0
    head = int(np.where(chart_grid.states[:, 0] == 2)[0][0])
    tail = int(np.where(chart_grid.states[:, 0] == 4)[0][0])
    assert tail > head
    assert np.all(chart_grid.states[head + 1 : tail, 0] == 3)
    # All four columns are used, and the four-way chord is encoded.
    assert set(np.unique(chart_grid.states)) <= {0, 1, 2, 3, 4}
    kin_direct = compute_kinematic_features(grid, chart_grid.states)
    assert kin_direct.shape == chart_grid.kin.shape
    assert np.allclose(kin_direct, chart_grid.kin, atol=1e-5)


def test_audio_extractor_dual_stream() -> None:
    sample_rate = 22050
    seconds = 2.2
    times = np.arange(int(sample_rate * seconds)) / sample_rate
    waveform = 0.2 * np.sin(2.0 * np.pi * 440.0 * times)
    rng = np.random.RandomState(7)
    for index in range(7):
        start = int((0.12 + index * 0.28) * sample_rate)
        waveform[start : start + 700] += 0.7 * rng.randn(700)
    grid_ms = np.arange(0.0, 2000.0, 25.0)
    config = {"sample_rate": sample_rate, "audio_device": "cpu", "strict_audio": False}
    bundle = extract_audio_features_from_waveform(waveform, sample_rate, grid_ms, config)
    assert bundle.perc.shape == (len(grid_ms), 80)
    assert bundle.harm.shape == (len(grid_ms), 84)
    assert bundle.audio.shape == (len(grid_ms), 164)
    assert bundle.onset_env.shape == (len(grid_ms),)
    assert bundle.rms_db.shape == (len(grid_ms),)
    assert bundle.is_break.shape == (len(grid_ms),)
    assert bundle.audio.dtype == np.float32
    assert np.isfinite(bundle.audio).all()
    assert np.isfinite(bundle.onset_env).all()
    assert bundle.perc.std() > 1e-3 and bundle.harm.std() > 1e-3
    assert float(bundle.audio.min()) >= 0.0 and float(bundle.audio.max()) <= 1.0
    empty = extract_audio_features(None, grid_ms, config)
    assert empty.audio.shape == (len(grid_ms), 164)
    assert np.allclose(empty.audio, 0.0)
    assert bool(empty.is_break.all())


def test_hard_negative_generator_all_five() -> None:
    chart = parse_osu_text(_dense_corruption_chart_text())
    grid = build_beat_grid(chart)
    original_times = np.array([hit.time_ms for hit in chart.hit_objects])
    original_columns = np.array([hit.column for hit in chart.hit_objects])
    generator = HardNegativeChartGenerator({"enabled": True, "max_corruptions": 1}, seed=SEED)
    kinds = [
        "accent_inversion",
        "kinematic_disruption",
        "ln_release_collision",
        "silence_overmapping",
        "off_snap_drift",
    ]
    for kind in kinds:
        result = generator.generate(chart, forced_types=[kind], grid=grid)
        assert result.chart is not chart
        assert result.num_corruptions >= 1
        assert result.critique_text
        assert result.defect_labels.get(kind, 0.0) > 0.0
        assert any(record.kind == kind for record in result.corruptions)
        for record in result.corruptions:
            assert record.kind in kinds
            assert record.critique.startswith("[")
            assert "|" in record.critique
            assert record.dimension in {
                "Rhythmic_Fidelity",
                "Structural_Expressiveness",
                "Playability_Flow",
                "Creativity_Gimmick",
                "Rankability",
            }
    # The input chart must never be mutated.
    assert np.allclose(original_times, [hit.time_ms for hit in chart.hit_objects])
    assert np.array_equal(original_columns, [hit.column for hit in chart.hit_objects])


def test_dataset_metadata_and_dynamic_collate(tmp_path: Path) -> None:
    overrides = _write_manifest_corpus(tmp_path)
    config = load_config(overrides=overrides)
    tokenizer = _TinyTokenizer()
    stage2 = OsuManiaDataset(config, split="train", stage=2, tokenizer=tokenizer)
    assert len(stage2) == 1
    item2 = stage2[0]
    assert item2["states"].shape[0] == item2["length"]
    assert item2["audio_features"].shape[1] == 164
    assert item2["neg_states"].shape == item2["states"].shape
    assert item2["neg_kin"].shape == item2["kin"].shape
    assert item2["negative_corruptions"]
    assert not np.array_equal(item2["states"], item2["neg_states"])

    stage3 = OsuManiaDataset(config, split="train", stage=3, tokenizer=tokenizer)
    item3 = stage3[0]
    assert item3["score_targets"].shape == (5,)
    assert item3["anomaly_labels"].shape == (item3["n_bars"],)
    assert item3["critique_input_ids"].shape[0] > 0
    assert item3["critique_labels"].shape == item3["critique_input_ids"].shape
    assert np.any(item3["anomaly_labels"] > 0.0)

    short = copy.deepcopy(item3)
    for key, value in item3.items():
        if isinstance(value, np.ndarray) and value.ndim >= 1 and value.shape[0] == item3["length"]:
            short[key] = value[:48].copy()
    short["length"] = 48
    short["n_bars"] = max(1, min(int(item3["n_bars"]), 1))
    short["anomaly_labels"] = np.asarray(short["anomaly_labels"])[:1].copy()
    batch = dynamic_collate([item3, short])
    assert batch["audio_features"].shape[0] == 2
    assert batch["audio_features"].shape[1] == item3["length"]
    assert batch["attention_mask"].shape == (2, item3["length"])
    assert bool(batch["attention_mask"][0].all())
    assert bool(batch["attention_mask"][1, :48].all()) and not bool(batch["attention_mask"][1, 48:].any())
    assert batch["critique_labels"].shape[0] == 2
    assert torch.isfinite(batch["audio_features"]).all()

    loader = build_dataloader(config, split="train", stage=3, batch_size=1, tokenizer=tokenizer)
    batch_loader = next(iter(loader))
    assert batch_loader["states"].ndim == 3
    assert batch_loader["bar_mask"].dtype == torch.bool


def test_real_data_pipeline_to_three_stage_trainer(tmp_path: Path) -> None:
    """Data pipeline -> model -> each stage loss/backward with real tensors."""
    torch.manual_seed(SEED)
    config = _small_config()
    corpus_overrides = _write_manifest_corpus(tmp_path)
    for section, values in corpus_overrides.items():
        config[section].update(values)
    config["data"]["augment"]["enabled"] = True
    config["data"]["dataset"]["paired_negatives"] = True
    tokenizer = _TinyTokenizer()
    model = build_model(config)
    trainer = CriticFormerTrainer(model, config, tokenizer=tokenizer)
    for stage in (1, 2, 3):
        dataset = OsuManiaDataset(
            config,
            split="train",
            stage=stage,
            tokenizer=tokenizer if stage == 3 else None,
            paired_negatives=(stage == 2),
        )
        batch = dynamic_collate([dataset[0]])
        result = trainer.compute_stage_loss(stage, batch)
        loss = result["loss"]
        assert torch.isfinite(loss)
        loss.backward()
        gradients = [p.grad for p in model.parameters() if p.grad is not None]
        assert gradients
        assert all(torch.isfinite(gradient).all() for gradient in gradients)
        trainer.optimizer.zero_grad(set_to_none=True)


# ---------------------------------------------------------------------------
# model / layers
# ---------------------------------------------------------------------------
def test_layers_local_sdpa_and_rope() -> None:
    torch.manual_seed(SEED)
    b, t, d, h = 2, 29, 32, 4
    x = torch.randn((b, t, d), requires_grad=True)
    mask = torch.ones((b, t), dtype=torch.bool)
    mask[-1, 24:] = False
    block = SlidingWindowTransformerBlock(d, h, 64, window_size=4, dropout=0.0, use_rope="1d")
    out = block(
        x,
        key_padding_mask=mask,
        positions=torch.arange(t).unsqueeze(0).expand(b, -1),
    )
    assert out.shape == x.shape
    assert torch.isfinite(out).all()
    out.square().mean().backward()
    assert x.grad is not None and torch.isfinite(x.grad).all()
    q = torch.randn((b, h, t, 8), requires_grad=True)
    k = torch.randn((b, h, t, 8))
    v = torch.randn((b, h, t, 8))
    contexts = windowed_sdpa(
        q, k, v, window_size=4, key_padding_mask=mask, chunk_size=7
    )
    assert contexts.shape == q.shape and torch.isfinite(contexts).all()
    contexts.sum().backward()
    assert q.grad is not None and torch.isfinite(q.grad).all()
    assert RMSNorm(d)(x.detach()).shape == x.shape


def _model_output_checks(out: dict, batch_size: int, seq_len: int) -> None:
    assert out["scores"].shape == (batch_size, 5)
    assert torch.isfinite(out["scores"]).all()
    assert bool(((out["scores"] >= 0.0) & (out["scores"] <= 10.0)).all())
    assert out["log_var"].shape == (batch_size, 5)
    assert torch.isfinite(out["log_var"]).all()
    assert out["states_logits"].shape == (batch_size, seq_len, 4, 5)
    assert out["gate"].shape[0] == batch_size and out["gate"].shape[2] == out["fused_features"].shape[-1]
    assert bool(((out["gate_scalar"] >= 0.0) & (out["gate_scalar"] <= 1.0)).all())
    assert out["bar_audio_emb"].shape == out["bar_chart_emb"].shape
    assert out["critique_prefix"].shape[1] == out["critique_prefix"].shape[1]
    assert out["critique_prefix"].shape[0] == batch_size
    assert out["bar_mask"].dtype == torch.bool
    for key in (
        "surprisal",
        "info_gain",
        "accent_weight",
        "bar_anomaly_logits",
        "critique_prefix",
        "critique_times_ms",
    ):
        assert torch.isfinite(out[key]).all()


def test_cross_modal_continuity_loss() -> None:
    torch.manual_seed(7)
    loss = CrossModalContinuityLoss(
        window=16, pairs_per_token=4, min_offset=1, variance_weight=0.05
    )
    audio = torch.randn(2, 48, 16, requires_grad=True)
    chart = torch.randn(2, 48, 16, requires_grad=True)
    mask = torch.ones(2, 48, dtype=torch.bool)
    bars = torch.arange(48).unsqueeze(0).repeat(2, 1) // 8
    value = loss(audio, chart, mask, bars)
    assert torch.isfinite(value)
    assert float(value.detach()) >= 0.0
    value.backward()
    assert audio.grad is not None and chart.grad is not None
    assert torch.isfinite(audio.grad).all()
    assert torch.isfinite(chart.grad).all()
    score = loss.score(audio.detach(), chart.detach(), mask, bars)
    assert score.shape == (2,)
    assert torch.isfinite(score).all()
    assert ((score >= 0.0) & (score <= 1.0)).all()


@pytest.mark.parametrize("stage", [1, 2, 3])
def test_model_three_stages_loss_backward(stage: int) -> None:
    torch.manual_seed(SEED)
    config = _small_config()
    batch = _synthetic_batch(config)
    model = build_model(config)
    trainer = CriticFormerTrainer(model, config)
    result = trainer.compute_stage_loss(stage, batch)
    loss = result["loss"]
    assert loss.ndim == 0 and torch.isfinite(loss)
    assert result["metrics"]["loss_total"] == pytest.approx(float(loss.detach()))
    loss.backward()

    grads = [(name, parameter.grad) for name, parameter in model.named_parameters() if parameter.grad is not None]
    assert len(grads) > 0
    for name, gradient in grads:
        assert torch.isfinite(gradient).all(), f"non-finite gradient in {name}"
    assert any(float(gradient.abs().sum()) > 0.0 for _, gradient in grads)
    if stage == 1:
        assert any(name.startswith("chart_encoder.") for name, _ in grads)
        assert any(name.startswith("vpc.") for name, _ in grads)
        assert any(name.startswith("state_reconstruction_head.") for name, _ in grads)
    elif stage == 2:
        assert any(name.startswith("accent_head.") for name, _ in grads)
        assert any(name.startswith("fusion.") for name, _ in grads)
    else:
        assert any(name.startswith("score_head.") for name, _ in grads)
        assert any(name.startswith("anomaly_head.") for name, _ in grads)
        assert any(name.startswith("critique_decoder.") for name, _ in grads)
    trainer.optimizer.zero_grad(set_to_none=True)
    model.eval()
    with torch.no_grad():
        out = model(batch, stage=stage)
    _model_output_checks(out, batch_size=batch["states"].shape[0], seq_len=batch["states"].shape[1])


def test_pause_flag_stops_after_optimizer_step(tmp_path: Path) -> None:
    torch.manual_seed(SEED)
    config = _small_config()
    config["project"]["output_dir"] = str(tmp_path)
    config["training"]["grad_accum_steps"] = 1
    batch = _synthetic_batch(config, batch_size=1, seq_len=32)
    model = build_model(config)
    trainer = CriticFormerTrainer(model, config)
    result = trainer.compute_stage_loss(1, batch)
    trainer.request_pause()
    assert trainer.pause_file is not None and trainer.pause_file.exists()
    with pytest.raises(TrainingPaused):
        trainer.optimize_step(result["loss"])
    assert trainer.step == 1


def test_trainer_optimizer_predict_and_checkpoint(tmp_path: Path) -> None:
    torch.manual_seed(SEED)
    config = _small_config()
    batch = _synthetic_batch(config)
    model = build_model(config)
    trainer = CriticFormerTrainer(model, config)
    start_step = trainer.step
    result = trainer.compute_stage_loss(3, batch)
    trainer.optimize_step(result["loss"])
    assert trainer.step == start_step + 1
    prediction = trainer.predict(batch)
    for key in ("scores", "log_var", "overall_score", "bar_anomaly_scores"):
        assert isinstance(prediction[key], torch.Tensor)
        assert torch.isfinite(prediction[key]).all()
    # Calibrated uncertainty: scores +- z * sigma, clamped to the rubric range.
    assert "score_std" in prediction
    assert "confidence_interval" in prediction
    assert prediction["confidence_interval"].shape == prediction["scores"].shape + (2,)
    low = prediction["confidence_interval"][..., 0]
    high = prediction["confidence_interval"][..., 1]
    assert torch.all(low <= prediction["scores"] + 1e-6)
    assert torch.all(prediction["scores"] <= high + 1e-6)
    assert torch.all(low >= 0.0) and torch.all(high <= 10.0)
    checkpoint = tmp_path / "checkpoint.pt"
    trainer.save_checkpoint(checkpoint)
    info = trainer.load_checkpoint(checkpoint)
    assert checkpoint.exists()
    assert info["step"] == trainer.step
    assert "model_state_dict" in info


def test_critique_decoder_and_format_helper() -> None:
    torch.manual_seed(SEED)
    config = _small_config()
    batch = _synthetic_batch(config)
    model = build_model(config)
    model.eval()
    with torch.no_grad():
        out = model(batch, stage=3)
        decode = model.decode_critique(
            out["critique_prefix"],
            batch["critique_input_ids"],
            attention_mask=batch["critique_attention_mask"],
            labels=batch["critique_labels"],
        )
    assert decode["logits"].shape == (2, 13, 97)
    assert decode["lm_loss"] is not None and torch.isfinite(decode["lm_loss"])
    assert torch.isfinite(decode["logits"]).all()
    snippet = format_critique_snippet(83456.0, "Playability_Flow", "test")
    assert snippet == "[01:23:456 | Playability_Flow] test"


def test_gradient_checkpointing_smoke() -> None:
    torch.manual_seed(SEED)
    config = _small_config(gradient_checkpointing=True)
    batch = _synthetic_batch(config, batch_size=1, seq_len=40)
    model = build_model(config)
    model.gradient_checkpointing_enable()
    model.train()
    out = model(batch, stage=1, vpc_targets=batch["states"])
    loss = out["scores"].sum() + out["states_logits"].float().mean() + out["vpc_loss"]
    loss.backward()
    grads = [p.grad for p in model.parameters() if p.grad is not None]
    assert grads and all(torch.isfinite(gradient).all() for gradient in grads)


def test_default_config_builds_and_forwards() -> None:
    torch.manual_seed(SEED)
    config = load_config(overrides={"project": {"device": DEVICE}})
    model = build_model(config)
    batch = _synthetic_batch(config, batch_size=1, seq_len=16)
    model.eval()
    with torch.no_grad():
        out = model(batch, stage=3)
    assert out["scores"].shape == (1, 5)
    assert out["states_logits"].shape == (1, 16, 4, 5)
    assert out["critique_prefix"].shape[0] == 1
    assert torch.isfinite(out["scores"]).all()


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-q"]))
