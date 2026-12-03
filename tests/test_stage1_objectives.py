"""Regression tests for supervision isolation and audio availability."""
import torch

from models.critic_former import build_model
from tests.test_end_to_end import _small_config, _synthetic_batch
from training.trainer import CriticFormerTrainer


def test_masked_reconstruction_cannot_use_vpc_targets_or_clean_kinematics():
    torch.manual_seed(73)
    cfg = _small_config()
    model = build_model(cfg).eval()
    batch = _synthetic_batch(cfg, seq_len=48)
    original = batch["states"]
    mask = torch.zeros_like(original[..., 0], dtype=torch.bool)
    mask[:, 8:16] = True
    inputs = dict(batch, states=original.masked_fill(mask[..., None], 0))
    alt = original.clone()
    alt[mask] = (alt[mask] + 1) % 5
    # Zero-initialized in a fresh model; exercise the trained-model path.
    with torch.no_grad():
        model.novelty_proj[-1].weight.normal_(std=0.5)
        a = model(inputs, stage=1, span_mask=mask, vpc_targets=original)
        b = model(dict(inputs, kin=inputs["kin"] + 10), stage=1,
                  span_mask=mask, vpc_targets=alt)
    torch.testing.assert_close(a["states_logits"], b["states_logits"], rtol=0, atol=0)


def test_missing_audio_is_not_an_infonce_pair_or_queue_entry():
    cfg = _small_config()
    trainer = CriticFormerTrainer(build_model(cfg), cfg)
    trainer.infonce_queue_size = 8
    d = trainer.model.audio_bar_proj.out_features
    audio = torch.randn(2, 3, d, requires_grad=True)
    chart = torch.randn_like(audio, requires_grad=True)
    out = {"bar_audio_emb": audio, "bar_chart_emb": chart}
    loss = trainer._infonce_loss(out, {"audio_missing": torch.tensor([False, True])})
    loss.backward()
    assert audio.grad[1].abs().sum() == 0
    assert chart.grad[1].abs().sum() == 0
    assert trainer._queue_audio.shape[0] == 1
    assert trainer._queue_chart.shape[0] == 1


def test_evaluation_cannot_initialize_contrastive_queue():
    cfg = _small_config()
    trainer = CriticFormerTrainer(build_model(cfg), cfg)
    trainer.infonce_queue_size = 8
    d = trainer.model.audio_bar_proj.out_features
    out = {"bar_audio_emb": torch.randn(2, 3, d),
           "bar_chart_emb": torch.randn(2, 3, d)}
    trainer.model.eval()
    with torch.no_grad():
        assert torch.isfinite(trainer._infonce_loss(out))
    assert trainer._queue_audio is None
    assert trainer._queue_chart is None


def test_vpc_margin_rewards_posterior_without_weakening_prior():
    from unittest.mock import patch
    cfg = _small_config()
    trainer = CriticFormerTrainer(build_model(cfg), cfg)
    trainer.vpc_margin = 0.25
    trainer.vpc_margin_weight = 1.0
    prior_ce = torch.tensor(0.9, requires_grad=True)
    posterior_ce = torch.tensor(1.0, requires_grad=True)
    logits = torch.zeros(1, 2, 4, 5)
    targets = torch.zeros(1, 2, 4, dtype=torch.long)
    valid = torch.ones(1, 2, dtype=torch.bool)
    with patch.object(trainer.vpc_recon, "forward", return_value={
        "prior_ce": prior_ce, "posterior_ce": posterior_ce, "kl": torch.tensor(0.0),
        "loss": prior_ce + posterior_ce,
    }):
        loss, _ = trainer._vpc_loss({"prior_logits": logits, "posterior_logits": logits},
                                    targets, valid)
    loss.backward()
    assert prior_ce.grad.item() == 1.0
    assert posterior_ce.grad.item() == 2.0
