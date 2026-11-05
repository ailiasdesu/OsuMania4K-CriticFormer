#!/usr/bin/env python3
"""Build a stratified and active-learning annotation queue."""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import math
import random
import statistics
from collections import defaultdict
from pathlib import Path
from typing import Any, Iterable, Mapping


DEFAULT_MANIFEST = Path("data/manifests/local_4k_ranked_loved_all_unique_weak_labels.jsonl")
DEFAULT_OUT_DIR = Path("annotation")


def load_jsonl(path: Path) -> list[dict[str, Any]]:
    records: list[dict[str, Any]] = []
    for line in path.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if line:
            records.append(json.loads(line))
    return records


def stable_hash(value: str) -> str:
    return hashlib.sha1(value.encode("utf-8")).hexdigest()


def chart_id(record: Mapping[str, Any]) -> str:
    beatmap_id = record.get("beatmap_id")
    if beatmap_id not in (None, ""):
        return f"osu_{beatmap_id}"
    name = str(record.get("name") or record.get("id") or "")
    return f"osu_{stable_hash(name)[:16]}"


def uncertainty(record: Mapping[str, Any]) -> float:
    scores = record.get("scores") or []
    spread = statistics.pstdev([float(x) for x in scores]) if len(scores) > 1 else 0.0
    anomaly = record.get("anomaly_labels") or {}
    anomaly_count = len(anomaly) if isinstance(anomaly, Mapping) else 0
    metrics = record.get("weak_metrics") or {}
    off_phase = float(metrics.get("off_phase", 0.0) or 0.0)
    fast_jack = float(metrics.get("fast_jack_frac", 0.0) or 0.0)
    ln_risk = float(metrics.get("ln_risk_mean", 0.0) or 0.0)
    density = float(metrics.get("density_ratio", 1.0) or 1.0)
    density_penalty = abs(math.log(max(density, 1e-6)))
    return (
        2.2 * spread
        + min(anomaly_count, 40) / 20.0
        + 1.2 * off_phase
        + 1.0 * fast_jack
        + 0.8 * ln_risk
        + 0.4 * density_penalty
    )


def stratum(record: Mapping[str, Any]) -> tuple[str, str, str]:
    official = str(record.get("official_status") or "unknown")
    loved = "loved" if bool(record.get("ranked_loved")) else "not_loved"
    rating = record.get("community_rating")
    try:
        rating_bin = str(int(float(rating) // 2)) if rating is not None else "na"
    except (TypeError, ValueError):
        rating_bin = "na"
    return official, loved, rating_bin


def allocate(total: int, sizes: list[int]) -> list[int]:
    if total <= 0 or not sizes:
        return [0 for _ in sizes]
    population = sum(sizes)
    raw = [total * size / max(population, 1) for size in sizes]
    quotas = [max(0, int(math.floor(value))) for value in raw]
    remainder = total - sum(quotas)
    order = sorted(range(len(sizes)), key=lambda i: (raw[i] - quotas[i], sizes[i]), reverse=True)
    while remainder > 0:
        for index in order:
            if remainder <= 0:
                break
            if quotas[index] < sizes[index]:
                quotas[index] += 1
                remainder -= 1
    return quotas


def select_split(
    records: list[dict[str, Any]],
    split: str,
    quota: int,
    seed: int,
    predictions: Mapping[str, float] | None,
    active: bool,
) -> list[dict[str, Any]]:
    candidates = [record for record in records if str(record.get("split")) == split]
    if not candidates:
        return []
    groups: dict[tuple[str, str, str], list[dict[str, Any]]] = defaultdict(list)
    for record in candidates:
        groups[stratum(record)].append(record)
    keys = sorted(groups)
    sizes = [len(groups[key]) for key in keys]
    quotas = allocate(min(quota, len(candidates)), sizes)
    selected: list[dict[str, Any]] = []
    for key, group_quota in zip(keys, quotas):
        group = groups[key]
        if active:
            group = sorted(
                group,
                key=lambda record: (-dict_uncertainty(record, predictions), stable_hash(str(record.get("name")))),
            )
        else:
            group = sorted(group, key=lambda record: stable_hash(str(record.get("name"))))
        for record in group[:group_quota]:
            selected.append(record)
    if len(selected) < quota:
        chosen_ids = {chart_id(record) for record in selected}
        leftovers = [record for record in candidates if chart_id(record) not in chosen_ids]
        leftovers.sort(key=lambda record: stable_hash(str(record.get("name"))))
        selected.extend(leftovers[: quota - len(selected)])
    return selected


def dict_uncertainty(record: Mapping[str, Any], predictions: Mapping[str, float] | None) -> float:
    if predictions:
        value = predictions.get(chart_id(record))
        if value is not None:
            return float(value)
    return uncertainty(record)


def main() -> int:
    parser = argparse.ArgumentParser(description="Build human annotation queue")
    parser.add_argument("--manifest", type=Path, default=DEFAULT_MANIFEST)
    parser.add_argument("--predictions", type=Path, default=None)
    parser.add_argument("--existing", type=Path, default=None)
    parser.add_argument("--out-dir", type=Path, default=DEFAULT_OUT_DIR)
    parser.add_argument("--train", type=int, default=2000)
    parser.add_argument("--val", type=int, default=200)
    parser.add_argument("--test", type=int, default=200)
    parser.add_argument("--pilot", type=int, default=50)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    records = load_jsonl(args.manifest)
    predictions: dict[str, float] = {}
    if args.predictions:
        for record in load_jsonl(args.predictions):
            if record.get("chart_id"):
                predictions[str(record["chart_id"])] = float(record.get("uncertainty", 0.0))
    existing_ids: set[str] = set()
    if args.existing:
        suffix = args.existing.suffix.lower()
        if suffix == ".jsonl":
            existing_ids = {str(record.get("chart_id")) for record in load_jsonl(args.existing)}
        elif suffix in (".csv", ".tsv"):
            with args.existing.open("r", encoding="utf-8-sig", newline="") as handle:
                for row in csv.DictReader(handle):
                    if row.get("chart_id"):
                        existing_ids.add(str(row["chart_id"]).strip())
    records = [record for record in records if chart_id(record) not in existing_ids]
    random.Random(args.seed).shuffle(records)

    train = select_split(records, "train", args.train, args.seed, predictions, active=True)
    val = select_split(records, "val", args.val, args.seed + 1, predictions, active=False)
    test = select_split(records, "test", args.test, args.seed + 2, predictions, active=False)

    train.sort(key=lambda record: -dict_uncertainty(record, predictions))
    pilot_ids = {chart_id(record) for record in train[: args.pilot]} if args.pilot > 0 else set()

    selected = train + val + test
    seen: set[str] = set()
    unique: list[dict[str, Any]] = []
    for record in selected:
        cid = chart_id(record)
        if cid in seen:
            continue
        seen.add(cid)
        unique.append(record)

    args.out_dir.mkdir(parents=True, exist_ok=True)
    queue_path = args.out_dir / "queue.jsonl"
    csv_path = args.out_dir / "queue.csv"
    summary_path = args.out_dir / "queue_summary.json"
    score_columns = [
        "Rhythmic_Fidelity",
        "Structural_Expressiveness",
        "Playability_Flow",
        "Creativity_Gimmick",
        "Rankability",
        "Consistency",
    ]
    csv_fields = [
        "chart_id",
        "name",
        "title",
        "artist",
        "creator",
        "version",
        "official_status",
        "ranked_loved",
        "community_rating",
        "split",
        "priority",
        "selection_reason",
        "osu_path",
        "audio_path",
    ] + score_columns + [
        "annotator_id",
        "anomaly_bars",
        "critique",
        "confidence",
        "notes",
        "flags",
        "started_at",
        "finished_at",
        "duration_sec",
    ]

    queue: list[dict[str, Any]] = []
    with csv_path.open("w", encoding="utf-8-sig", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=csv_fields)
        writer.writeheader()
        for record in unique:
            cid = chart_id(record)
            priority = "pilot" if cid in pilot_ids else "main"
            reason = "stratified"
            if priority == "pilot":
                reason = "pilot_active_learning"
            elif record in train:
                reason = "active_learning_train"
            item = {
                "schema_version": "1.0",
                "chart_id": cid,
                "name": str(record.get("name") or ""),
                "title": str(record.get("title") or ""),
                "artist": str(record.get("artist") or ""),
                "creator": str(record.get("creator") or ""),
                "version": str(record.get("version") or ""),
                "official_status": str(record.get("official_status") or ""),
                "ranked_loved": bool(record.get("ranked_loved")),
                "community_rating": record.get("community_rating"),
                "split": str(record.get("split") or ""),
                "priority": priority,
                "selection_reason": reason,
                "osu_path": str(record.get("osu_path") or ""),
                "audio_path": str(record.get("audio_path") or ""),
                "annotation_status": "pending",
            }
            queue.append(item)
            row = {key: item.get(key, "") for key in csv_fields}
            for key in score_columns:
                row[key] = ""
            writer.writerow(row)

    with queue_path.open("w", encoding="utf-8") as handle:
        for item in queue:
            handle.write(json.dumps(item, ensure_ascii=False) + "\n")

    summary = {
        "manifest": str(args.manifest),
        "queue_jsonl": str(queue_path),
        "queue_csv": str(csv_path),
        "total": len(queue),
        "splits": {
            "train": sum(1 for item in queue if item["split"] == "train"),
            "val": sum(1 for item in queue if item["split"] == "val"),
            "test": sum(1 for item in queue if item["split"] == "test"),
        },
        "pilot": sum(1 for item in queue if item["priority"] == "pilot"),
        "predictions_used": bool(predictions),
        "seed": args.seed,
    }
    summary_path.write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(summary, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
