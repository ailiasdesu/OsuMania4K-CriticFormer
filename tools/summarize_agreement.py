#!/usr/bin/env python3
"""Summarize inter-annotator agreement from validated JSONL annotations."""
from __future__ import annotations

import argparse
import itertools
import json
import statistics
from collections import defaultdict
from pathlib import Path
from typing import Any


def read_jsonl(path: Path) -> list[dict[str, Any]]:
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]


def main() -> int:
    parser = argparse.ArgumentParser(description="Summarize annotation agreement")
    parser.add_argument("--annotations", type=Path, nargs="+", required=True)
    parser.add_argument("--out", type=Path, default=Path("annotation/agreement_report.json"))
    args = parser.parse_args()

    rows: list[dict[str, Any]] = []
    for path in args.annotations:
        rows.extend(read_jsonl(path))
    grouped: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for row in rows:
        grouped[str(row.get("chart_id"))].append(row)

    dimensions = [
        "Rhythmic_Fidelity",
        "Structural_Expressiveness",
        "Playability_Flow",
        "Creativity_Gimmick",
        "Rankability",
        "Consistency",
    ]
    per_dimension: dict[str, Any] = {}
    anomaly_jaccard: list[float] = []
    pair_count = 0
    for chart_id, group in grouped.items():
        if len(group) < 2:
            continue
        for left, right in itertools.combinations(group, 2):
            pair_count += 1
            for name in dimensions:
                a = left.get("scores", {}).get(name)
                b = right.get("scores", {}).get(name)
                if isinstance(a, (int, float)) and isinstance(b, (int, float)):
                    per_dimension.setdefault(name, []).append(abs(float(a) - float(b)))
            bars_a = {int(item.get("bar_index")) for item in left.get("anomaly_bars", [])}
            bars_b = {int(item.get("bar_index")) for item in right.get("anomaly_bars", [])}
            union = bars_a | bars_b
            if union:
                anomaly_jaccard.append(len(bars_a & bars_b) / len(union))

    report: dict[str, Any] = {
        "annotations": len(rows),
        "charts": len(grouped),
        "double_annotated_charts": sum(1 for group in grouped.values() if len(group) >= 2),
        "pairs": pair_count,
        "dimensions": {},
        "anomaly_bar_jaccard": None,
    }
    for name, differences in per_dimension.items():
        if not differences:
            continue
        report["dimensions"][name] = {
            "pairs": len(differences),
            "mean_abs_diff": round(statistics.mean(differences), 4),
            "median_abs_diff": round(statistics.median(differences), 4),
            "within_1_point": round(sum(1 for value in differences if value <= 1.0) / len(differences), 4),
            "within_2_points": round(sum(1 for value in differences if value <= 2.0) / len(differences), 4),
        }
    if anomaly_jaccard:
        report["anomaly_bar_jaccard"] = {
            "pairs": len(anomaly_jaccard),
            "mean": round(statistics.mean(anomaly_jaccard), 4),
            "median": round(statistics.median(anomaly_jaccard), 4),
        }
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(report, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
