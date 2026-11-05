#!/usr/bin/env python3
"""Validate human annotation CSV/JSONL and optionally export canonical JSONL."""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import math
import statistics
import sys
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any, Iterable, Mapping

SCORE_NAMES = [
    "Rhythmic_Fidelity",
    "Structural_Expressiveness",
    "Playability_Flow",
    "Creativity_Gimmick",
    "Rankability",
    "Consistency",
]
TAGS = {
    "off_phase",
    "missing_accent",
    "overmapped",
    "undermapped",
    "ln_issue",
    "jack_issue",
    "density_spike",
    "unsupported_gimmick",
    "audio_mismatch",
    "other",
}
REQUIRED = ["schema_version", "chart_id", "annotator_id", "split", "round", "scores", "anomaly_bars", "critique", "confidence"]


def read_jsonl(path: Path) -> list[dict[str, Any]]:
    rows = []
    for line_number, line in enumerate(path.read_text(encoding="utf-8").splitlines(), 1):
        line = line.strip()
        if not line:
            continue
        try:
            row = json.loads(line)
        except json.JSONDecodeError as exc:
            raise ValueError(f"{path}:{line_number}: invalid JSON: {exc}") from exc
        if not isinstance(row, dict):
            raise ValueError(f"{path}:{line_number}: JSONL row must be an object")
        rows.append(row)
    return rows


def parse_anomaly_field(value: str) -> list[dict[str, Any]]:
    result = []
    for chunk in str(value or "").split(";"):
        chunk = chunk.strip()
        if not chunk:
            continue
        parts = chunk.split(":", 3)
        if len(parts) < 3:
            raise ValueError(f"anomaly_bars item needs bar:severity:tag[:note], got {chunk!r}")
        bar_text, severity_text, tag = parts[0], parts[1], parts[2]
        note = parts[3].strip() if len(parts) > 3 else ""
        result.append({
            "bar_index": int(bar_text),
            "severity": int(severity_text),
            "tag": tag.strip(),
            "note": note,
        })
    return result


def read_csv(path: Path) -> list[dict[str, Any]]:
    rows = []
    with path.open("r", encoding="utf-8-sig", newline="") as handle:
        reader = csv.DictReader(handle)
        for row in reader:
            if not any((value or "").strip() for value in row.values()):
                continue
            scores = {}
            for name in SCORE_NAMES:
                value = (row.get(name) or "").strip()
                if value == "":
                    raise ValueError(f"{path}: missing score column {name} for chart {row.get('chart_id')!r}")
                scores[name] = float(value)
            anomaly_raw = (row.get("anomaly_bars") or "").strip()
            anomaly = parse_anomaly_field(anomaly_raw) if anomaly_raw else []
            flags_raw = (row.get("flags") or "").strip()
            flags = [part.strip() for part in flags_raw.replace(";", ",").split(",") if part.strip()]
            item = {
                "schema_version": "1.0",
                "chart_id": (row.get("chart_id") or "").strip(),
                "annotator_id": (row.get("annotator_id") or "").strip(),
                "split": (row.get("split") or "").strip(),
                "round": (row.get("round") or "main").strip(),
                "scores": scores,
                "anomaly_bars": anomaly,
                "critique": (row.get("critique") or "").strip(),
                "confidence": float((row.get("confidence") or "0").strip() or 0),
                "notes": (row.get("notes") or "").strip(),
                "flags": flags,
                "started_at": (row.get("started_at") or "").strip() or None,
                "finished_at": (row.get("finished_at") or "").strip() or None,
            }
            for optional in ("duration_sec", "bar_count", "label_source"):
                raw = (row.get(optional) or "").strip()
                if raw:
                    item[optional] = float(raw) if optional == "duration_sec" else raw
            rows.append(item)
    return rows


def annotation_id(row: Mapping[str, Any]) -> str:
    if row.get("annotation_id"):
        return str(row["annotation_id"])
    material = f"{row.get('chart_id')}|{row.get('annotator_id')}|{row.get('round')}"
    return "ann_" + hashlib.sha1(material.encode("utf-8")).hexdigest()[:16]


def validate_row(row: Mapping[str, Any], queue: Mapping[str, Mapping[str, Any]] | None) -> list[str]:
    errors: list[str] = []
    chart = str(row.get("chart_id") or "")
    for key in REQUIRED:
        if key not in row or row[key] in (None, ""):
            errors.append(f"missing required field {key}")
    if row.get("schema_version") != "1.0":
        errors.append("schema_version must be 1.0")
    scores = row.get("scores")
    if not isinstance(scores, Mapping):
        errors.append("scores must be an object")
    else:
        for name in SCORE_NAMES:
            value = scores.get(name)
            if not isinstance(value, (int, float)) or isinstance(value, bool):
                errors.append(f"scores.{name} must be numeric")
                continue
            if not math.isfinite(float(value)) or not 0.0 <= float(value) <= 10.0:
                errors.append(f"scores.{name} out of range: {value}")
            if abs(float(value) * 2 - round(float(value) * 2)) > 1e-6:
                errors.append(f"scores.{name} must use 0.5 step: {value}")
    anomaly = row.get("anomaly_bars", [])
    if not isinstance(anomaly, list):
        errors.append("anomaly_bars must be a list")
    else:
        for item in anomaly:
            if not isinstance(item, Mapping):
                errors.append("anomaly item must be an object")
                continue
            if not isinstance(item.get("bar_index"), int) or item["bar_index"] < 1:
                errors.append("anomaly bar_index must be integer >= 1 (1-based)")
            if item.get("severity") not in (1, 2, 3):
                errors.append("anomaly severity must be 1, 2 or 3")
            if item.get("tag") not in TAGS:
                errors.append(f"unknown anomaly tag: {item.get('tag')!r}")
    critique = row.get("critique")
    if not isinstance(critique, str) or not 10 <= len(critique.strip()) <= 500:
        errors.append("critique length must be 10-500 characters")
    confidence = row.get("confidence")
    if not isinstance(confidence, (int, float)) or isinstance(confidence, bool) or not 0.0 <= float(confidence) <= 1.0:
        errors.append("confidence must be 0.0-1.0")
    if not str(row.get("annotator_id") or "").strip():
        errors.append("annotator_id is empty")
    if queue is not None:
        if chart not in queue:
            errors.append(f"chart_id not in queue: {chart}")
        else:
            queue_split = queue[chart].get("split")
            if row.get("split") != queue_split:
                errors.append(f"split mismatch: {row.get('split')} vs queue {queue_split}")
    return errors


def main() -> int:
    parser = argparse.ArgumentParser(description="Validate annotation CSV/JSONL")
    parser.add_argument("--annotations", type=Path, nargs="+", required=True)
    parser.add_argument("--queue", type=Path, default=None)
    parser.add_argument("--export-jsonl", type=Path, default=None)
    parser.add_argument("--report", type=Path, default=Path("annotation/validation_report.json"))
    args = parser.parse_args()

    queue: dict[str, dict[str, Any]] | None = None
    if args.queue:
        queue = {}
        for item in read_jsonl(args.queue):
            queue[str(item.get("chart_id"))] = item

    rows: list[dict[str, Any]] = []
    for path in args.annotations:
        suffix = path.suffix.lower()
        if suffix == ".jsonl":
            rows.extend(read_jsonl(path))
        elif suffix in (".csv", ".tsv"):
            rows.extend(read_csv(path))
        else:
            print(f"unsupported annotation file: {path}", file=sys.stderr)
            return 2

    seen: set[tuple[str, str, str]] = set()
    all_errors: list[dict[str, Any]] = []
    valid: list[dict[str, Any]] = []
    for row in rows:
        row["annotation_id"] = annotation_id(row)
        key = (str(row.get("chart_id")), str(row.get("annotator_id")), str(row.get("round")))
        errors = validate_row(row, queue)
        if key in seen:
            errors.append("duplicate chart_id + annotator_id + round")
        seen.add(key)
        if errors:
            all_errors.append({"annotation_id": row.get("annotation_id"), "chart_id": row.get("chart_id"), "errors": errors})
        else:
            valid.append(row)

    per_annotator = Counter(str(row.get("annotator_id")) for row in valid)
    per_split = Counter(str(row.get("split")) for row in valid)
    per_dimension: dict[str, Any] = {}
    for name in SCORE_NAMES:
        values = [float(row["scores"][name]) for row in valid if isinstance(row.get("scores"), Mapping)]
        if values:
            per_dimension[name] = {
                "count": len(values),
                "mean": round(statistics.mean(values), 4),
                "std": round(statistics.pstdev(values), 4) if len(values) > 1 else 0.0,
                "min": min(values),
                "max": max(values),
            }

    report = {
        "files": [str(path) for path in args.annotations],
        "rows": len(rows),
        "valid": len(valid),
        "errors": all_errors,
        "per_annotator": dict(per_annotator),
        "per_split": dict(per_split),
        "per_dimension": per_dimension,
    }
    args.report.parent.mkdir(parents=True, exist_ok=True)
    args.report.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")

    if args.export_jsonl:
        args.export_jsonl.parent.mkdir(parents=True, exist_ok=True)
        with args.export_jsonl.open("w", encoding="utf-8") as handle:
            for row in valid:
                handle.write(json.dumps(row, ensure_ascii=False) + "\n")

    print(json.dumps({
        "rows": len(rows),
        "valid": len(valid),
        "invalid": len(all_errors),
        "report": str(args.report),
        "export_jsonl": str(args.export_jsonl) if args.export_jsonl else None,
    }, ensure_ascii=False, indent=2))
    return 0 if not all_errors else 1


if __name__ == "__main__":
    raise SystemExit(main())
