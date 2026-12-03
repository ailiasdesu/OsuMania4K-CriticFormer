"""Run from CriticFormer main. Create a weight-only warm start; never overwrite."""
import argparse
import hashlib
import math
from pathlib import Path
import sys

import torch

WARM1_SHA256 = "527336fbc8edb892b76cb943a195869cf24a60380a05463d979be52abad4faa0"
STEM = "vpc.audio_only."
TEACHER = "vpc.posterior.net."
AUDIO_KEYS = {"0.weight", "1.weight", "1.bias", "4.weight", "4.bias"}


def migrate(checkpoint, model):
    old = checkpoint["model_state_dict"]
    expected = model.state_dict()
    extra = old.keys() - expected.keys()
    bad = [k for k in old.keys() & expected.keys() if old[k].shape != expected[k].shape]
    missing = expected.keys() - old.keys()
    supported = {STEM + k for k in AUDIO_KEYS}
    if extra or bad or missing not in (set(), supported):
        raise ValueError(f"Unexpected layout: missing={sorted(missing)}, extra={sorted(extra)}, shape={bad}")
    weights = dict(old)
    if missing:
        d = expected[STEM + "0.weight"].numel()
        total = old[TEACHER + "0.weight"].numel()
        if not 0 < d < total:
            raise ValueError("Unexpected posterior input layout")
        # With history zeroed the posterior's RMS denominator averages over
        # H+D, not D. Fold the compensating scale into the copied linear weights.
        weights[STEM + "0.weight"] = old[TEACHER + "0.weight"][-d:].clone()
        weights[STEM + "1.weight"] = (
            old[TEACHER + "1.weight"][:, -d:].clone() * math.sqrt(total / d)
        )
        for suffix in ("1.bias", "4.weight", "4.bias"):
            weights[STEM + suffix] = old[TEACHER + suffix].clone()
    model.load_state_dict(weights, strict=True)
    return weights, missing


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("source", type=Path)
    p.add_argument("output", type=Path)
    p.add_argument("--repo", type=Path, default=Path.cwd())
    a = p.parse_args()
    if a.source.resolve() == a.output.resolve() or a.output.exists():
        p.error("Use a new output file; source and existing outputs are never overwritten.")
    with a.source.open("rb") as f:
        if hashlib.file_digest(f, "sha256").hexdigest() != WARM1_SHA256:
            p.error("Source hash differs from the official stage1_best_warm1.pt release.")
    sys.path.insert(0, str(a.repo.resolve()))
    from models.critic_former import build_model
    ckpt = torch.load(a.source, map_location="cpu", weights_only=True, mmap=True)
    torch.manual_seed(42)
    model = build_model(ckpt["config"]).eval()
    weights, filled = migrate(ckpt, model)
    vpc = model.vpc
    torch.manual_seed(315)
    x = torch.randn(32, vpc.audio_only[0].weight.numel())
    h = vpc.posterior.net[0].weight.numel() - x.shape[-1]
    with torch.no_grad():
        approx = vpc.audio_only(x)
        old_audio = vpc.posterior.net(torch.cat((x.new_zeros(x.shape[0], h), x), dim=-1))
        if filled:
            torch.testing.assert_close(approx, old_audio, rtol=2e-4, atol=2e-4)
    with a.output.open("xb") as f:
        torch.save({"model_state_dict": weights, "config": ckpt["config"],
                    "stage": 1, "step": 0, "epoch": 0}, f)
    print(f"Strict load OK: {len(weights)-len(filled)} tensors preserved, {len(filled)} initialized.")
    if filled:
        print(f"Zero-history audio logit max error: {(approx-old_audio).abs().max().item():.8g}")
    print(f"Wrote {a.output} without optimizer/scheduler/scaler or stale loss state.")


if __name__ == "__main__":
    main()
