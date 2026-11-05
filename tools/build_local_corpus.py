"""Build CriticFormer manifests from a local osu! Songs library.

This tool never copies or redistributes copyrighted audio.  It scans the user's
locally installed osu! library, filters native 4K mania charts, resolves their
audio files, and emits JSONL manifests that point at the original files.

The full index contains every usable local 4K chart.  The core manifest is a
deterministically selected, disk-bounded training subset (default 3000 charts,
<=2 difficulties per beatmapset), split by audio file so the same song cannot
leak across train/val/test.

Example:
    python tools/build_local_corpus.py --songs-root "E:\\osu!\\Songs" \
        --max-charts 3000 --max-per-set 2
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import re
import sys
import time
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any, Iterable, Optional

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

_HEADER_PATTERNS = {
    "audio_filename": re.compile(r"^AudioFilename\s*:\s*(.+?)\s*$", re.MULTILINE),
    "mode": re.compile(r"^Mode\s*:\s*(\d+)\s*$", re.MULTILINE),
    "circle_size": re.compile(r"^CircleSize\s*:\s*([0-9.]+)\s*$", re.MULTILINE),
    "beatmap_id": re.compile(r"^BeatmapID\s*:\s*(-?\d+)\s*$", re.MULTILINE),
    "beatmapset_id": re.compile(r"^BeatmapSetID\s*:\s*(-?\d+)\s*$", re.MULTILINE),
    "title": re.compile(r"^Title\s*:\s*(.*?)\s*$", re.MULTILINE),
    "artist": re.compile(r"^Artist\s*:\s*(.*?)\s*$", re.MULTILINE),
    "creator": re.compile(r"^Creator\s*:\s*(.*?)\s*$", re.MULTILINE),
    "version": re.compile(r"^Version\s*:\s*(.*?)\s*$", re.MULTILINE),
}


def _stable_hash(text: str) -> int:
    return int(hashlib.sha1(text.encode("utf-8", errors="replace")).hexdigest()[:16], 16)


def _read_osu_header(path: Path) -> str:
    with path.open("r", encoding="utf-8-sig", errors="replace") as handle:
        return handle.read(16384)


def _header_value(text: str, key: str) -> str:
    match = _HEADER_PATTERNS[key].search(text)
    return match.group(1).strip() if match else ""


def _find_audio(osu_path: Path, audio_name: str) -> Optional[Path]:
    if not audio_name:
        return None
    candidate = osu_path.parent / audio_name
    if candidate.is_file():
        return candidate.resolve()
    wanted = Path(audio_name).name.lower()
    try:
        for child in osu_path.parent.iterdir():
            if child.is_file() and child.name.lower() == wanted:
                return child.resolve()
    except OSError:
        return None
    return None


def _scan_songs(root: Path, progress_every: int = 2000) -> tuple[list[dict[str, Any]], Counter]:
    if not root.is_dir():
        raise FileNotFoundError(f"osu! Songs directory not found: {root}")
    osu_files = sorted(root.rglob("*.osu"))
    stats: Counter = Counter(total_osu=len(osu_files))
    print(f"[scan] {len(osu_files)} .osu files under {root}")
    records: list[dict[str, Any]] = []
    seen_paths: set[str] = set()
    started = time.perf_counter()
    for index, path in enumerate(osu_files, start=1):
        if index % progress_every == 0:
            elapsed = time.perf_counter() - started
            print(f"[scan] {index}/{len(osu_files)} files ({elapsed:.1f}s)")
        try:
            text = _read_osu_header(path)
        except OSError:
            stats["unreadable"] += 1
            continue
        mode = _header_value(text, "mode")
        if mode != "3":
            stats["not_mania"] += 1
            continue
        try:
            circle_size = float(_header_value(text, "circle_size") or "nan")
        except ValueError:
            stats["bad_circle_size"] += 1
            continue
        if abs(circle_size - 4.0) > 1e-6:
            stats["not_4k"] += 1
            continue
        audio_name = _header_value(text, "audio_filename").strip().strip('"')
        audio_path = _find_audio(path, audio_name)
        if audio_path is None:
            stats["missing_audio"] += 1
            continue
        try:
            beatmap_id = int(_header_value(text, "beatmap_id") or "-1")
            beatmapset_id = int(_header_value(text, "beatmapset_id") or "-1")
        except ValueError:
            stats["bad_id"] += 1
            continue
        if beatmap_id <= 0 or beatmapset_id <= 0:
            stats["invalid_id"] += 1
            continue
        resolved = str(path.resolve())
        if resolved in seen_paths:
            stats["duplicate_path"] += 1
            continue
        seen_paths.add(resolved)
        record = {
            "name": f"local_b{beatmapset_id}_{beatmap_id}",
            "osu_path": resolved,
            "audio_path": str(audio_path),
            "beatmap_id": beatmap_id,
            "beatmapset_id": beatmapset_id,
            "artist": _header_value(text, "artist"),
            "title": _header_value(text, "title"),
            "creator": _header_value(text, "creator"),
            "version": _header_value(text, "version"),
            "source": "local_osu_songs",
            "status": "unknown_local",
        }
        records.append(record)
    elapsed = time.perf_counter() - started
    print(f"[scan] done in {elapsed:.1f}s: usable 4K charts={len(records)}")
    return records, stats


def _group_by_audio(records: Iterable[dict[str, Any]]) -> dict[str, list[dict[str, Any]]]:
    grouped: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for record in records:
        grouped[record["audio_path"]].append(record)
    return grouped


def _assign_splits(groups: dict[str, list[dict[str, Any]]], val_ratio: float,
                   test_ratio: float) -> None:
    ordered_keys = sorted(groups, key=_stable_hash)
    group_count = len(ordered_keys)
    if group_count == 0:
        raise RuntimeError("no usable charts found")
    val_groups = max(1, int(round(group_count * val_ratio))) if group_count >= 3 else 0
    test_groups = max(1, int(round(group_count * test_ratio))) if group_count >= 3 else 0
    if val_groups + test_groups >= group_count:
        val_groups = max(1, (group_count - 1) // 3) if group_count >= 3 else 0
        test_groups = max(1, (group_count - val_groups - 1)) if group_count >= 3 else 0
    for index, key in enumerate(ordered_keys):
        if index < val_groups:
            split = "val"
        elif index < val_groups + test_groups:
            split = "test"
        else:
            split = "train"
        for record in groups[key]:
            record["split"] = split


def _select_core(records: list[dict[str, Any]], max_charts: int, max_per_set: int) -> list[dict[str, Any]]:
    ordered = sorted(records, key=lambda record: _stable_hash(record["osu_path"]))
    per_set: Counter = Counter()
    selected: list[dict[str, Any]] = []
    for record in ordered:
        set_id = int(record["beatmapset_id"])
        if max_per_set > 0 and per_set[set_id] >= max_per_set:
            continue
        per_set[set_id] += 1
        selected.append(record)
        if max_charts > 0 and len(selected) >= max_charts:
            break
    return selected


def _write_jsonl(path: Path, records: Iterable[dict[str, Any]]) -> int:
    path.parent.mkdir(parents=True, exist_ok=True)
    count = 0
    with path.open("w", encoding="utf-8") as handle:
        for record in records:
            handle.write(json.dumps(record, ensure_ascii=False) + "\n")
            count += 1
    return count


def _summarize(records: list[dict[str, Any]]) -> dict[str, Any]:
    groups = _group_by_audio(records)
    audio_bytes = sum(Path(key).stat().st_size for key in groups)
    split_counts = Counter(record["split"] for record in records)
    split_groups = Counter(record["split"] for record in records)
    return {
        "charts": len(records),
        "beatmapsets": len({record["beatmapset_id"] for record in records}),
        "unique_audio": len(groups),
        "audio_gb": round(audio_bytes / (1024 ** 3), 2),
        "split_charts": dict(split_counts),
        "split_audio_groups": dict(split_groups),
    }


def main(argv: Optional[list[str]] = None) -> int:
    parser = argparse.ArgumentParser(
        description="Build local osu!mania 4K manifests without copying copyrighted audio."
    )
    parser.add_argument("--songs-root", default=r"E:\osu!\Songs")
    parser.add_argument("--out-dir", default=str(PROJECT_ROOT / "data" / "manifests"))
    parser.add_argument("--max-charts", type=int, default=3000,
                        help="core manifest size; <=0 means all usable charts")
    parser.add_argument("--max-per-set", type=int, default=2,
                        help="maximum difficulties per beatmapset in the core manifest")
    parser.add_argument("--val-ratio", type=float, default=0.05)
    parser.add_argument("--test-ratio", type=float, default=0.05)
    parser.add_argument("--no-full-index", action="store_true")
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args(argv)

    del args.seed  # deterministic SHA-1 ordering needs no RNG
    songs_root = Path(args.songs_root).expanduser().resolve()
    out_dir = Path(args.out_dir)
    if not out_dir.is_absolute():
        out_dir = (PROJECT_ROOT / out_dir).resolve()
    print(f"[config] songs_root={songs_root}")
    print(f"[config] out_dir={out_dir}")

    records, stats = _scan_songs(songs_root)
    if not records:
        raise RuntimeError("No usable native 4K mania charts were found.")

    # Full index: every usable local 4K chart, grouped audio-safe splits.
    full = [dict(record) for record in records]
    _assign_splits(_group_by_audio(full), args.val_ratio, args.test_ratio)
    full = sorted(full, key=lambda record: _stable_hash(record["osu_path"]))
    if not args.no_full_index:
        full_path = out_dir / "local_4k_full_index.jsonl"
        full_count = _write_jsonl(full_path, full)
        print(f"[write] full index {full_count} -> {full_path}")

    core = _select_core(records, args.max_charts, args.max_per_set)
    _assign_splits(_group_by_audio(core), args.val_ratio, args.test_ratio)
    core = sorted(core, key=lambda record: (_stable_hash(record["audio_path"]), _stable_hash(record["osu_path"])))
    core_path = out_dir / "local_4k_core.jsonl"
    core_count = _write_jsonl(core_path, core)
    print(f"[write] core manifest {core_count} -> {core_path}")

    report = {
        "songs_root": str(songs_root),
        "scan": dict(stats),
        "full_index": _summarize(full),
        "core": _summarize(core),
        "notes": [
            "Ranked/Loved status is not stored in local .osu files; status=unknown_local.",
            "Manifests reference original audio files and do not copy copyrighted media.",
            "Use the official osu! API with user authorization if status filtering is required.",
        ],
    }
    report_path = out_dir / "local_4k_build_report.json"
    report_path.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"[write] report -> {report_path}")
    print(json.dumps({"core": report["core"], "full_index": report["full_index"]}, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
