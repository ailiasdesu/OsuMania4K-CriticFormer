import torch

from models.critic_former import build_model
from tests.test_end_to_end import _small_config
from tools.migrate_warm1 import STEM, migrate


def test_warm1_migration_preserves_old_tensors_and_seeds_audio_head():
    torch.manual_seed(315)
    model = build_model(_small_config()).eval()
    old = {k: v.clone() for k, v in model.state_dict().items() if not k.startswith(STEM)}
    weights, initialized = migrate({"model_state_dict": old}, model)
    assert initialized == set(weights) - set(old)
    assert len(initialized) == 5
    assert all(torch.equal(weights[k], v) for k, v in old.items())
    x = torch.randn(32, model.vpc.audio_only[0].weight.numel())
    h = model.vpc.posterior.net[0].weight.numel() - x.shape[-1]
    with torch.no_grad():
        torch.testing.assert_close(
            model.vpc.audio_only(x),
            model.vpc.posterior.net(torch.cat((x.new_zeros(x.shape[0], h), x), dim=-1)),
            atol=2e-4, rtol=2e-4)
