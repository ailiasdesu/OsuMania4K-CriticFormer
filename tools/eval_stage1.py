#!/usr/bin/env python3
"""Validate a Stage-1 checkpoint on the held-out validation split."""
from __future__ import annotations

import argparse
import json
import math
import time
from pathlib import Path
from typing import Any

import torch
import torch.nn.functional as F

from configs import load_config
from data.dataset import build_dataloader
from models.critic_former import build_model
from training.losses import generate_span_mask
from training.trainer import CriticFormerTrainer

PROJECT = Path(__file__).resolve().parents[1]
CACHE = Path("/root/autodl-tmp/osu_critic_cache_all")
MANIFEST = PROJECT / "data" / "manifests" / "local_4k_ranked_loved_all_unique_cacheonly.jsonl"


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--checkpoint", type=Path, default=PROJECT / "runs" / "full_training" / "stage1_final.pt")
    parser.add_argument("--out", type=Path, default=PROJECT / "runs" / "full_training" / "stage1_eval.json")
    parser.add_argument("--batch-size", type=int, default=2)
    parser.add_argument("--max-batches", type=int, default=120)
    parser.add_argument("--device", default="cuda")
    args = parser.parse_args()

    config = load_config(overrides={
        "project": {"device": args.device},
        "data": {
            "manifest": str(MANIFEST),
            "cache_dir": str(CACHE),
            "cache_only": True,
            "split": "val",
        },
        "training": {
            "batch_size": args.batch_size,
            "eval_batch_size": args.batch_size,
            "num_workers": 0,
        },
    })
    model = build_model(config)
    trainer = CriticFormerTrainer(model, config, tokenizer=None, device=args.device)
    trainer.load_checkpoint(args.checkpoint)
    trainer.model.eval()
    loader = build_dataloader(
        config, split="val", stage=1, batch_size=args.batch_size,
        num_workers=0, shuffle=False, paired_negatives=False, tokenizer=None,
    )
    stage_cfg = trainer.stage_cfgs[1]
    weights = {
        "infonce": float(stage_cfg.get("weight_infonce", 1.0)),
        "span": float(stage_cfg.get("weight_span_mcm", 1.0)),
        "vpc": float(stage_cfg.get("weight_vpc", 0.1)),
        "continuity": float(stage_cfg.get("weight_continuity", 0.05)),
    }
    sums = {"loss_total": 0.0, "loss_infonce": 0.0, "loss_span_mcm": 0.0,
            "loss_vpc": 0.0, "loss_continuity": 0.0,
            "vpc_prior_ce": 0.0, "vpc_posterior_ce": 0.0, "vpc_kl": 0.0,
            "continuity_matched": 0.0, "continuity_shuffled": 0.0}
    counts = {key: 0 for key in sums}
    confusion = torch.zeros((5, 5), dtype=torch.float64)
    audio_bars: list[torch.Tensor] = []
    chart_bars: list[torch.Tensor] = []
    audio_charts: list[torch.Tensor] = []
    chart_charts: list[torch.Tensor] = []
    processed = 0
    start = time.time()
    generator = torch.Generator(device=args.device if args.device == "cuda" else "cpu")
    generator.manual_seed(20261103)

    with torch.inference_mode():
        for batch_index, batch in enumerate(loader):
            if batch_index >= args.max_batches:
                break
            batch = trainer._to_device(batch)
            states = batch.get("states")
            if not isinstance(states, torch.Tensor):
                raise KeyError("missing states")
            attention = trainer._attention_mask(batch, states)
            span_mask = generate_span_mask(
                states, attention,
                ratio=float(stage_cfg.get("span_mask_ratio", 0.15)),
                poisson_lambda=float(stage_cfg.get("poisson_lambda", 6.0)),
                generator=generator,
            )
            corrupted = dict(batch)
            corrupted["states"] = states.masked_fill(span_mask.unsqueeze(-1), 0)
            out = trainer._forward(corrupted, stage=1, span_mask=span_mask, vpc_targets=states)
            infonce = trainer._infonce_loss(out)
            states_logits = out.get("states_logits")
            if not isinstance(states_logits, torch.Tensor):
                raise RuntimeError("model did not return states_logits")
            span_mcm = trainer.span_mcm(states_logits, states, span_mask & attention)
            vpc_loss, vpc_metrics = trainer._vpc_loss(out, states, attention)
            continuity_loss = trainer._continuity_loss(out, batch)
            total = (weights["infonce"] * infonce + weights["span"] * span_mcm +
                     weights["vpc"] * vpc_loss + weights["continuity"] * continuity_loss)
            values = {
                "loss_total": float(total),
                "loss_infonce": float(infonce),
                "loss_span_mcm": float(span_mcm),
                "loss_vpc": float(vpc_loss),
                "loss_continuity": float(continuity_loss),
                "vpc_prior_ce": float(vpc_metrics.get("vpc_prior_ce", 0.0)),
                "vpc_posterior_ce": float(vpc_metrics.get("vpc_posterior_ce", 0.0)),
                "vpc_kl": float(vpc_metrics.get("vpc_kl", 0.0)),
                }
            for key, value in values.items():
                sums[key] += value
                counts[key] += 1

            # MCM confusion at masked states/columns.
            pred = states_logits.argmax(dim=-1)
            mask2 = (span_mask & attention).unsqueeze(-1).expand_as(states)
            true_flat = states[mask2].detach().cpu().long().flatten()
            pred_flat = pred[mask2].detach().cpu().long().flatten()
            valid_class = (true_flat >= 0) & (true_flat < 5)
            if valid_class.any():
                idx = true_flat[valid_class] * 5 + pred_flat[valid_class]
                confusion += torch.bincount(idx, minlength=25).reshape(5, 5).double()

            # bar-level retrieval embeddings
            audio_emb = out.get("bar_audio_emb")
            chart_emb = out.get("bar_chart_emb")
            bar_mask = out.get("bar_mask")
            if isinstance(audio_emb, torch.Tensor) and isinstance(chart_emb, torch.Tensor) and \
                    isinstance(bar_mask, torch.Tensor):
                valid_bars = bar_mask.bool()
                for sample in range(audio_emb.shape[0]):
                    valid = valid_bars[sample]
                    if valid.any():
                        audio_bars.append(audio_emb[sample][valid].detach().cpu().float())
                        chart_bars.append(chart_emb[sample][valid].detach().cpu().float())
                        audio_charts.append(audio_emb[sample][valid].mean(dim=0, keepdim=True).detach().cpu().float())
                        chart_charts.append(chart_emb[sample][valid].mean(dim=0, keepdim=True).detach().cpu().float())

            # continuity matched vs shuffled chart tokens
            chart = out.get("chart_features")
            perc = out.get("perc_features")
            harm = out.get("harm_features")
            bar_index = batch.get("bar_index")
            if isinstance(chart, torch.Tensor) and isinstance(perc, torch.Tensor) and \
                    isinstance(harm, torch.Tensor) and isinstance(bar_index, torch.Tensor):
                audio = 0.5 * (perc + harm)
                matched = trainer.continuity.score(
                    audio.float(), chart.float(), attention, bar_index
                ).mean()
                shuffled = trainer.continuity.score(
                    audio.float(), torch.roll(chart, shifts=1, dims=1).float(), attention, bar_index
                ).mean()
                sums["continuity_matched"] += float(matched)
                sums["continuity_shuffled"] += float(shuffled)
                counts["continuity_matched"] += 1
                counts["continuity_shuffled"] += 1
            processed += 1

    averages = {
        key: (sums[key] / counts[key]) if counts[key] else None
        for key in sums
    }
    processed = max(1, processed)
    for key in ("loss_total", "loss_infonce", "loss_span_mcm", "loss_vpc", "loss_continuity",
                "vpc_prior_ce", "vpc_posterior_ce", "vpc_kl"):
        averages[key] = sums[key] / processed if counts[key] == 0 else sums[key] / counts[key]

    # MCM macro/weighted F1
    tp = torch.diag(confusion)
    fp = confusion.sum(dim=0) - tp
    fn = confusion.sum(dim=1) - tp
    precision = tp / (tp + fp).clamp_min(1e-9)
    recall = tp / (tp + fn).clamp_min(1e-9)
    f1 = 2 * precision * recall / (precision + recall).clamp_min(1e-9)
    support = confusion.sum(dim=1)
    total_support = support.sum().clamp_min(1e-9)
    mcm_metrics = {
        "accuracy": float(tp.sum() / total_support),
        "macro_f1": float(f1.mean()),
        "weighted_f1": float((f1 * support).sum() / total_support),
        "per_class_f1": [float(value) for value in f1],
        "support": [int(value) for value in support],
        "confusion": [[int(value) for value in row] for row in confusion],
    }

    def retrieval_metrics(audio: torch.Tensor, chart: torch.Tensor) -> dict[str, Any]:
        audio = F.normalize(audio.float(), dim=-1)
        chart = F.normalize(chart.float(), dim=-1)
        n = min(audio.shape[0], chart.shape[0])
        audio, chart = audio[:n], chart[:n]
        similarity = audio @ chart.T
        top_k = min(5, n)
        top = similarity.topk(k=top_k, dim=1).indices
        labels = torch.arange(n).unsqueeze(1)
        matched = (top == labels).any(dim=1)
        top1 = (top[:, :1] == labels).any(dim=1).float().mean().item()
        top5 = matched.float().mean().item()
        ranks = (top == labels).float().argmax(dim=1).float() + 1.0
        ranks[~matched] = float(n + 1)
        mrr = (1.0 / ranks).mean().item()
        return {
            "pairs": int(n),
            "top1": float(top1),
            "top5": float(top5),
            "mrr": float(mrr),
            "random_top1": float(1.0 / max(1, n)),
            "random_top5": float(min(5, n) / max(1, n)),
        }

    # retrieval over all collected bars and chart-level pooled embeddings
    retrieval: dict[str, Any] = {"pairs": 0}
    chart_retrieval: dict[str, Any] = {"pairs": 0}
    if audio_bars and chart_bars:
        retrieval = retrieval_metrics(torch.cat(audio_bars, dim=0), torch.cat(chart_bars, dim=0))
    if audio_charts and chart_charts:
        chart_retrieval = retrieval_metrics(
            torch.cat(audio_charts, dim=0), torch.cat(chart_charts, dim=0)
        )

    report = {
        "checkpoint": str(args.checkpoint),
        "batches": processed,
        "elapsed_sec": round(time.time() - start, 2),
        "loss": averages,
        "weights": weights,
        "span_mcm": mcm_metrics,
        "retrieval": retrieval,
        "chart_retrieval": chart_retrieval,
        "continuity": {
            "matched": averages.get("continuity_matched"),
            "shuffled": averages.get("continuity_shuffled"),
        },
    }
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(report, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
