"""Match local charts to the official Ranked/Loved index and emit filtered manifests.

Inputs:
  data/manifests/local_4k_core.jsonl
  data/manifests/official_mania_ranked_loved_index.json

Outputs:
  data/manifests/local_4k_core_enriched.jsonl     (all local core charts + match fields)
  data/manifests/local_4k_ranked_loved_core.jsonl (only official Ranked/Loved charts)
  data/manifests/local_4k_ranked_loved_report.json
"""
from __future__ import annotations

import argparse
import json
import sys
from collections import Counter
from pathlib import Path
from typing import Any, Optional

PROJECT_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_CORE = PROJECT_ROOT / "data" / "manifests" / "local_4k_core.jsonl"
DEFAULT_INDEX = PROJECT_ROOT / "data" / "manifests" / "official_mania_ranked_loved_index.json"
DEFAULT_OUT_DIR = PROJECT_ROOT / "data" / "manifests"


def _read_jsonl(path: Path) -> list[dict[str, Any]]:
    records: list[dict[str, Any]] = []
    with path.open("r", encoding="utf-8") as handle:
        for line in handle:
            line = line.strip()
            if line:
                records.append(json.loads(line))
    return records


def _write_jsonl(path: Path, records: list[dict[str, Any]]) -> None:
    with path.open("w", encoding="utf-8") as handle:
        for record in records:
            handle.write(json.dumps(record, ensure_ascii=False) + "\n")


def main(argv: Optional[list[str]] = None) -> int:
    parser = argparse.ArgumentParser(description="Enrich/filter local manifests with official Ranked/Loved status")
    parser.add_argument("--core", default=str(DEFAULT_CORE))
    parser.add_argument("--index", default=str(DEFAULT_INDEX))
    parser.add_argument("--out-dir", default=str(DEFAULT_OUT_DIR))
    parser.add_argument("--enriched-name", default="local_4k_core_enriched.jsonl")
    parser.add_argument("--filtered-name", default="local_4k_ranked_loved_core.jsonl")
    parser.add_argument("--report-name", default="local_4k_ranked_loved_report.json")
    args = parser.parse_args(argv)
    core_path = Path(args.core)
    index_path = Path(args.index)
    if not core_path.is_file():
        raise FileNotFoundError(f"core manifest not found: {core_path}")
    if not index_path.is_file():
        raise FileNotFoundError(f"official index not found: {index_path}")
    core = _read_jsonl(core_path)
    official = json.loads(index_path.read_text(encoding="utf-8"))
    sets = official.get("sets") or {}
    beatmaps = official.get("beatmaps") or {}
    accepted_status = {"ranked", "approved", "loved", "qualified"}
    enriched: list[dict[str, Any]] = []
    matched: list[dict[str, Any]] = []
    status_counts: Counter = Counter()
    match_source: Counter = Counter()
    for record in core:
        out = dict(record)
        bid = str(record.get("beatmap_id", ""))
        sid = str(record.get("beatmapset_id", ""))
        beat = beatmaps.get(bid)
        beatmapset = sets.get(sid)
        official_status = None
        rating = None
        favorites = None
        play_count = None
        if beat is not None:
            official_status = beat.get("status") or (beatmapset or {}).get("status")
            match_source["beatmap"] += 1
        elif beatmapset is not None:
            official_status = beatmapset.get("status")
            match_source["beatmapset"] += 1
        if beatmapset is not None:
            rating = beatmapset.get("rating")
            favorites = beatmapset.get("favourite_count")
            play_count = beatmapset.get("play_count")
        out["official_status"] = official_status
        out["community_rating"] = rating
        out["favourite_count"] = favorites
        out["play_count"] = play_count
        out["ranked_loved"] = bool(official_status in accepted_status)
        enriched.append(out)
        status_counts[str(official_status)] += 1
        if out["ranked_loved"]:
            matched.append(out)
    out_dir = Path(args.out_dir)
    if not out_dir.is_absolute():
        out_dir = PROJECT_ROOT / out_dir
    out_dir.mkdir(parents=True, exist_ok=True)
    enriched_path = out_dir / str(args.enriched_name)
    filtered_path = out_dir / str(args.filtered_name)
    report_path = out_dir / str(args.report_name)
    _write_jsonl(enriched_path, enriched)
    _write_jsonl(filtered_path, matched)
    split_counts = Counter(record.get("split") for record in matched)
    report = {
        "core_charts": len(core),
        "ranked_loved_charts": len(matched),
        "excluded_not_ranked_loved": len(core) - len(matched),
        "match_source": dict(match_source),
        "official_status_counts": dict(status_counts),
        "split_counts": dict(split_counts),
        "outputs": {
            "enriched": str(enriched_path),
            "filtered": str(filtered_path),
        },
    }
    report_path.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(report, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
