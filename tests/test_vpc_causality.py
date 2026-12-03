import torch

from models.critic_former import build_model
from tests.test_end_to_end import _small_config, _synthetic_batch


def test_vpc_does_not_see_current_or_future_chart_states():
    cfg = _small_config()
    batch = _synthetic_batch(cfg, seq_len=48)
    model = build_model(cfg).eval()
    cut = 19
    # The posterior may use contextual audio. Keep that input fixed.
    alternate = dict(batch, states=batch["states"].clone(), kin=batch["kin"].clone())
    alternate["states"][:, cut:] = (alternate["states"][:, cut:] + 1) % 5
    # Recomputed whole-chart kinematics can leak into the prefix.
    alternate["kin"][:, :cut] += 3
    with torch.no_grad():
        a = model(batch, stage=3)
        b = model(alternate, stage=3)
    for key in ("prior_logits", "posterior_logits"):
        torch.testing.assert_close(a[key][:, :cut + 1], b[key][:, :cut + 1],
                                   rtol=0, atol=1e-6)
        assert not torch.allclose(a[key][:, cut + 1:cut + 5],
                                  b[key][:, cut + 1:cut + 5])


def test_vpc_history_distinguishes_lane_swaps_and_is_shifted():
    cfg = _small_config()
    batch = _synthetic_batch(cfg, seq_len=48)
    model = build_model(cfg).eval()
    t = 16
    batch["states"][:, t] = torch.tensor([1, 0, 0, 0])
    alt = dict(batch, states=batch["states"].clone())
    alt["states"][:, t] = torch.tensor([0, 1, 0, 0])
    with torch.no_grad():
        a = model(batch)["prior_logits"]
        b = model(alt)["prior_logits"]
    torch.testing.assert_close(a[:, :t + 1], b[:, :t + 1], rtol=0, atol=1e-6)
    assert (a[:, t + 1] - b[:, t + 1]).abs().max().item() > 1e-5


def test_chart_prior_ignores_audio():
    cfg = _small_config()
    batch = _synthetic_batch(cfg, seq_len=48)
    model = build_model(cfg).eval()
    with torch.no_grad():
        a = model(batch)
        b = model(dict(batch, audio_features=torch.zeros_like(batch["audio_features"])))
    torch.testing.assert_close(a["prior_logits"], b["prior_logits"], rtol=0, atol=0)
    assert not torch.allclose(a["posterior_logits"], b["posterior_logits"])
