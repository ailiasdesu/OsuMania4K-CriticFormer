"""Generate weak Stage-3 warm-start labels for local Ranked/Loved charts.

This is NOT human ground truth.  Labels are derived from:
  * official community rating / favourites / playcount (carefully used only for
    Rankability);
  * chart kinematics (jack tension, LN release risk, density, phase variety);
  * rule-based anomaly detection per bar;
  * template-generated Chinese critiques.

The output manifest keeps the original osu_path/audio_path/split fields and adds
inline scores [5], anomaly_labels {bar: severity}, critique, and
label_source="weak_heuristic_v1".  A small critique tokenizer is also trained so
Stage 3 can run with the local hand-written decoder.

Example:
    python tools/build_weak_stage3_labels.py --limit 20   # smoke
    python tools/build_weak_stage3_labels.py              # all 2,551 charts
"""
from __future__ import annotations

import argparse
import json
import math
import sys
from collections import Counter
from pathlib import Path
from typing import Any, Optional

import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from data.osu_parser import build_chart_representation, parse_osu_file

DEFAULT_MANIFEST = PROJECT_ROOT / "data" / "manifests" / "local_4k_ranked_loved_core.jsonl"
DEFAULT_OUTPUT = PROJECT_ROOT / "data" / "manifests" / "local_4k_ranked_loved_core_weak_labels.jsonl"
DEFAULT_REPORT = PROJECT_ROOT / "data" / "manifests" / "local_4k_weak_labels_report.json"
DEFAULT_TOKENIZER_DIR = PROJECT_ROOT / "data" / "tokenizer_critic_weak"
SCORE_NAMES = (
    "Rhythmic_Fidelity",
    "Structural_Expressiveness",
    "Playability_Flow",
    "Creativity_Gimmick",
    "Rankability",
)


def _clamp(value: float, low: float = 0.0, high: float = 10.0) -> float:
    return float(min(high, max(low, value)))


def _entropy(counts: np.ndarray) -> float:
    values = np.asarray(counts, dtype=np.float64).reshape(-1)
    total = float(values.sum())
    if total <= 0.0:
        return 0.0
    probs = values[values > 0.0] / total
    entropy = float(-(probs * np.log(probs)).sum())
    max_entropy = math.log(max(2.0, float(len(values))))
    return entropy / max_entropy if max_entropy > 0.0 else 0.0


def _format_time(time_ms: float) -> str:
    ms = int(round(max(0.0, float(time_ms))))
    minutes, remainder = divmod(ms, 60_000)
    seconds, millis = divmod(remainder, 1_000)
    return f"{minutes:02d}:{seconds:02d}:{millis:03d}"


def _chart_metrics(chart: Any) -> Optional[dict[str, Any]]:
    try:
        grid, chart_grid = build_chart_representation(chart)
    except Exception:
        return None
    states = np.asarray(chart_grid.states)
    onset_mask = np.asarray(chart_grid.onset_mask).astype(bool)
    release_mask = np.asarray(chart_grid.release_mask).astype(bool)
    kin = np.asarray(chart_grid.kin, dtype=np.float64)
    if states.shape[0] == 0:
        return None
    phase_id = np.asarray(grid.phase_id)
    bar_index = np.asarray(grid.bar_index).astype(np.int64)
    times = np.asarray(grid.times_ms, dtype=np.float64)
    sv = np.asarray(grid.sv, dtype=np.float64)

    onset_steps = np.flatnonzero(onset_mask.any(axis=1))
    total_onsets = int(onset_mask.sum())
    if total_onsets == 0:
        return None
    off_phase = float((phase_id[onset_steps] == 8).mean()) if onset_steps.size else 0.0
    snap_abs = np.abs(np.asarray(chart_grid.snap_error_ms, dtype=np.float64))
    mean_snap_ms = float(snap_abs[onset_mask].mean()) if onset_mask.any() else 0.0

    # Global kinematic risk aggregates.
    jack_active = kin[:, 4:8].max(axis=1)
    ln_risk = kin[:, 8:12].max(axis=1)
    fast_jack_frac = float((jack_active > 0.55).mean())
    jack_mean = float(jack_active.mean())
    ln_risk_mean = float(ln_risk.mean())
    topology = kin[:, 17:21]
    topology_frac = float((topology > 0.5).any(axis=1).mean())

    # Diversity measures.
    column_counts = np.asarray(onset_mask.sum(axis=0), dtype=np.float64)
    column_entropy = _entropy(column_counts)
    chord_sizes = np.asarray(onset_mask.sum(axis=1), dtype=np.int64)
    chord_entropy = _entropy(np.bincount(chord_sizes, minlength=5)[1:])
    phase_counts = np.bincount(phase_id[onset_steps], minlength=9)
    phase_entropy = _entropy(phase_counts)

    unique_bars = np.unique(bar_index)
    bar_note_counts = []
    bar_anomalies: dict[str, float] = {}
    bar_components: list[tuple[float, str, float]] = []
    median_notes = 1.0
    for bar in unique_bars:
        mask = bar_index == bar
        if not mask.any():
            continue
        notes = int(onset_mask[mask].sum())
        bar_note_counts.append(notes)
        if not notes:
            continue
        jack = float(kin[mask, 4:8].max())
        ln = float(kin[mask, 8:12].max())
        bar_onset_steps = np.flatnonzero(onset_mask[mask].any(axis=1))
        phase_off = (
            float((phase_id[mask][bar_onset_steps] == 8).mean())
            if bar_onset_steps.size else 0.0
        )
        # Density is compared with the chart median after this loop.
        bar_components.append((float(bar), "jack", jack))
        bar_components.append((float(bar), "ln", ln))
        bar_components.append((float(bar), "phase", phase_off))
        bar_components.append((float(bar), "notes", float(notes)))
    if bar_note_counts:
        median_notes = max(1.0, float(np.median(np.asarray(bar_note_counts, dtype=np.float64))))
    # Build anomaly evidence and severities.
    severity_by_bar: dict[float, float] = {}
    reason_by_bar: dict[float, tuple[str, float]] = {}
    for bar, kind, value in bar_components:
        if kind == "jack":
            score = _clamp((value - 0.35) / 0.55) if value > 0.35 else 0.0
        elif kind == "ln":
            score = _clamp((value - 0.40) / 0.50) if value > 0.40 else 0.0
        elif kind == "phase":
            score = _clamp((value - 0.12) / 0.35) if value > 0.12 else 0.0
        else:
            ratio = value / median_notes
            score = _clamp((ratio - 1.8) / 1.8) if ratio > 1.8 else 0.0
        if score > severity_by_bar.get(bar, 0.0):
            severity_by_bar[bar] = score
            reason_by_bar[bar] = (kind, value)
    # Keep only meaningful anomalies and convert bars to int keys.
    for bar, severity in sorted(severity_by_bar.items()):
        if severity > 0.12:
            bar_anomalies[str(int(bar))] = round(float(severity), 4)
    density_ratio = 1.0
    if bar_note_counts:
        density_ratio = float(max(bar_note_counts) / median_notes)
    density_penalty = _clamp((density_ratio - 1.8) / 2.5) if density_ratio > 1.8 else 0.0
    sv_values = sv[np.isfinite(sv)]
    sv_std = float(np.std(sv_values)) if sv_values.size else 0.0
    sv_unique = int(np.unique(np.round(sv_values, 2)).size) if sv_values.size else 1
    sv_variability = min(1.0, sv_std / 1.5 + max(0, sv_unique - 1) / 20.0)
    return {
        "times": times,
        "bar_index": bar_index,
        "bar_anomalies": bar_anomalies,
        "bar_components": reason_by_bar,
        "off_phase": off_phase,
        "mean_snap_ms": mean_snap_ms,
        "fast_jack_frac": fast_jack_frac,
        "jack_mean": jack_mean,
        "ln_risk_mean": ln_risk_mean,
        "topology_frac": topology_frac,
        "column_entropy": column_entropy,
        "chord_entropy": chord_entropy,
        "phase_entropy": phase_entropy,
        "density_ratio": density_ratio,
        "density_penalty": density_penalty,
        "sv_variability": sv_variability,
        "total_onsets": total_onsets,
        "bars": int(unique_bars.size),
        "duration_ms": float(times[-1] - times[0]) if times.size > 1 else 0.0,
    }


def _weak_scores(record: dict[str, Any], metrics: dict[str, Any]) -> list[float]:
    rating = record.get("community_rating")
    try:
        rating = float(rating) if rating is not None else 7.5
    except (TypeError, ValueError):
        rating = 7.5
    rating = _clamp(rating)
    # Rhythmic fidelity: off-grid and snap errors are small on Ranked/Loved maps.
    rhythmic = _clamp(
        9.8
        - 3.2 * metrics["off_phase"]
        - min(2.0, metrics["mean_snap_ms"] / 3.0)
        - 0.5 * metrics["density_penalty"]
    )
    # Playability: penalise fast jacks, LN release collisions and density spikes.
    playability = _clamp(
        10.0
        - 4.2 * metrics["fast_jack_frac"]
        - 3.2 * metrics["ln_risk_mean"]
        - 1.4 * metrics["density_penalty"]
        - 0.6 * metrics["jack_mean"]
    )
    # Structural expressiveness: column/chord/phase variety.
    structural = _clamp(
        3.8
        + 2.7 * metrics["column_entropy"]
        + 1.7 * metrics["chord_entropy"]
        + 1.2 * metrics["phase_entropy"]
        + 0.8 * metrics["topology_frac"]
    )
    # Creativity: SV variation plus pattern/phase variety; community rating only
    # adds a small prior so all five axes are not independent noise.
    creativity = _clamp(
        3.6
        + 2.4 * metrics["sv_variability"]
        + 1.6 * metrics["topology_frac"]
        + 1.4 * metrics["phase_entropy"]
        + 0.8 * metrics["chord_entropy"]
        + 0.6 * (rating - 7.0)
    )
    # Rankability: the one axis with a real community signal.
    ranked_bonus = 0.25 if record.get("official_status") == "ranked" else 0.15
    loved_bonus = 0.10 if record.get("official_status") == "loved" else 0.0
    rankability = _clamp(0.85 * rating + 0.15 * 8.0 + ranked_bonus + loved_bonus)
    return [round(rhythmic, 4), round(structural, 4), round(playability, 4),
            round(creativity, 4), round(rankability, 4)]


def _weak_critique(record: dict[str, Any], metrics: dict[str, Any], scores: list[float]) -> str:
    lines: list[str] = []
    bar_anomalies = metrics["bar_anomalies"]
    components = metrics["bar_components"]
    if bar_anomalies:
        # strongest anomaly first
        bar_key = max(bar_anomalies, key=lambda key: bar_anomalies[key])
        bar = int(bar_key)
        mask = metrics["bar_index"] == bar
        bar_times = metrics["times"][mask]
        time_ms = float(bar_times[0]) if bar_times.size else 0.0
        kind, value = components.get(float(bar), ("jack", 0.0))
        dimension = "Playability_Flow" if kind in ("jack", "ln") else (
            "Rhythmic_Fidelity" if kind == "phase" else "Structural_Expressiveness"
        )
        if kind == "jack":
            text = "该小节存在较密集的同轨微纵/高张力切换，建议检查手序与音头是否一一对应。"
        elif kind == "ln":
            text = "该小节 LN 尾判或释放衔接偏紧，建议拉开尾判与下一音头的间隔。"
        elif kind == "phase":
            text = "该小节部分物件落在非标准切分相位，建议复核采音与网格对齐。"
        else:
            text = "该小节局部密度明显高于全曲中位数，建议检查是否存在无音过映射。"
        lines.append(f"[{_format_time(time_ms)} | {dimension}] {text}")
    # Add score-derived observations using stable timestamps.
    start_time = float(metrics["times"][0]) if metrics["times"].size else 0.0
    if scores[0] >= 8.8:
        lines.append(f"[{_format_time(start_time)} | Rhythmic_Fidelity] 采音与节拍网格整体稳定，重音落位清晰。")
    else:
        lines.append(f"[{_format_time(start_time)} | Rhythmic_Fidelity] 局部采音与网格存在偏差，建议提升音画对齐精度。")
    if scores[2] >= 8.5:
        lines.append(f"[{_format_time(start_time)} | Playability_Flow] 键型密度与手序负荷整体可控。")
    else:
        lines.append(f"[{_format_time(start_time)} | Playability_Flow] 局部手序负荷偏高，建议优化微纵与跨轨衔接。")
    if scores[3] >= 8.0:
        lines.append(f"[{_format_time(start_time)} | Creativity_Gimmick] 键型与 SV 变化具有辨识度，可保留其节奏创意。")
    if not lines:
        lines.append(f"[{_format_time(start_time)} | Structural_Expressiveness] 结构完整，建议结合试玩反馈继续打磨细节。")
    return "\n".join(lines[:4])


def _train_tokenizer(texts: list[str], out_dir: Path, vocab_size: int) -> Optional[Path]:
    if not texts:
        return None
    try:
        from tokenizers import Tokenizer
        from tokenizers.models import BPE
        from tokenizers.pre_tokenizers import ByteLevel
        from tokenizers.trainers import BpeTrainer
        from transformers import PreTrainedTokenizerFast
    except Exception as exc:
        print(f"[tokenizer] skipped: {exc!r}")
        return None
    tokenizer = Tokenizer(BPE(unk_token="<unk>"))
    tokenizer.pre_tokenizer = ByteLevel(add_prefix_space=False)
    trainer = BpeTrainer(
        vocab_size=int(vocab_size),
        min_frequency=1,
        special_tokens=["<pad>", "<s>", "</s>", "<unk>"],
    )
    tokenizer.train_from_iterator(texts, trainer=trainer)
    fast = PreTrainedTokenizerFast(
        tokenizer_object=tokenizer,
        bos_token="<s>",
        eos_token="</s>",
        pad_token="<pad>",
        unk_token="<unk>",
    )
    out_dir.mkdir(parents=True, exist_ok=True)
    fast.save_pretrained(str(out_dir))
    print(f"[tokenizer] vocab={fast.vocab_size} -> {out_dir}")
    return out_dir


def main(argv: Optional[list[str]] = None) -> int:
    parser = argparse.ArgumentParser(description="Generate weak Stage-3 labels from local Ranked/Loved charts")
    parser.add_argument("--manifest", default=str(DEFAULT_MANIFEST))
    parser.add_argument("--output", default=str(DEFAULT_OUTPUT))
    parser.add_argument("--report", default=str(DEFAULT_REPORT))
    parser.add_argument("--tokenizer-dir", default=str(DEFAULT_TOKENIZER_DIR))
    parser.add_argument("--vocab-size", type=int, default=2048)
    parser.add_argument("--limit", type=int, default=0, help="process only the first N charts for smoke tests")
    args = parser.parse_args(argv)
    manifest_path = Path(args.manifest)
    if not manifest_path.is_file():
        raise FileNotFoundError(f"manifest not found: {manifest_path}")
    records = [json.loads(line) for line in manifest_path.read_text(encoding="utf-8").splitlines() if line.strip()]
    if args.limit > 0:
        records = records[: int(args.limit)]
    if not records:
        raise RuntimeError("no charts in manifest")
    output_records: list[dict[str, Any]] = []
    critiques: list[str] = []
    status_counts: Counter = Counter()
    skipped = 0
    for index, record in enumerate(records, start=1):
        if index % 200 == 0:
            print(f"[labels] {index}/{len(records)}", flush=True)
        try:
            chart = parse_osu_file(record["osu_path"])
        except Exception:
            skipped += 1
            continue
        metrics = _chart_metrics(chart)
        if metrics is None:
            skipped += 1
            continue
        scores = _weak_scores(record, metrics)
        critique = _weak_critique(record, metrics, scores)
        out = dict(record)
        out["scores"] = scores
        out["anomaly_labels"] = metrics["bar_anomalies"]
        out["critique"] = critique
        out["label_source"] = "weak_heuristic_v1"
        out["weak_label_version"] = 1
        out["weak_metrics"] = {
            "off_phase": round(metrics["off_phase"], 4),
            "fast_jack_frac": round(metrics["fast_jack_frac"], 4),
            "ln_risk_mean": round(metrics["ln_risk_mean"], 4),
            "density_ratio": round(metrics["density_ratio"], 4),
            "sv_variability": round(metrics["sv_variability"], 4),
            "bars": metrics["bars"],
        }
        output_records.append(out)
        critiques.append(critique)
        status_counts[str(record.get("official_status"))] += 1
    if not output_records:
        raise RuntimeError("no labels generated")
    output_path = Path(args.output)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    with output_path.open("w", encoding="utf-8") as handle:
        for record in output_records:
            handle.write(json.dumps(record, ensure_ascii=False) + "\n")
    tokenizer_dir = _train_tokenizer(critiques, Path(args.tokenizer_dir), args.vocab_size)
    score_matrix = np.asarray([record["scores"] for record in output_records], dtype=np.float64)
    report = {
        "manifest": str(manifest_path),
        "output": str(output_path),
        "charts": len(output_records),
        "skipped": skipped,
        "status_counts": dict(status_counts),
        "label_source": "weak_heuristic_v1",
        "score_means": {name: round(float(score_matrix[:, idx].mean()), 4) for idx, name in enumerate(SCORE_NAMES)},
        "score_stds": {name: round(float(score_matrix[:, idx].std()), 4) for idx, name in enumerate(SCORE_NAMES)},
        "tokenizer_dir": str(tokenizer_dir) if tokenizer_dir is not None else None,
        "warning": "Weak heuristic labels are not human ground truth; do not report them as expert annotations.",
    }
    report_path = Path(args.report)
    report_path.parent.mkdir(parents=True, exist_ok=True)
    report_path.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(report, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
