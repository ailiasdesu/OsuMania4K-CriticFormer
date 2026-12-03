"""PyTorch dataset, dynamic padding collate and DataLoader factory.

CONTRACTS.md section 4.

Expected corpus layout (paths in configs/default_config.yaml are relative to the
project root, i.e. the directory that contains the configs / data / models
packages):

    data/
      osu_files/          .osu charts, scanned recursively (data.osu_dir)
      audio/              audio files referenced by the .osu AudioFilename field
      cache/              per-chart feature cache (data.cache_dir, *.npz)
      metadata/           optional per-chart JSON label sidecars (data.metadata_dir)

Instead of scanning data.osu_dir a manifest may be given (data.manifest).  Both
JSON, JSONL and CSV manifests are accepted.  Each record may contain:
    osu_path or path or file   -> path to a .osu file
    osu_text or text           -> inline .osu chart text (useful for smoke tests)
    audio_path or audio        -> explicit audio file override
    metadata_path or metadata  -> explicit JSON metadata sidecar override
    split                      -> train / val / test override
    scores / anomaly_labels / anomalies / critique / modding_critique
                               -> inline labels instead of a sidecar file
    name or id                 -> stable display identifier
Relative manifest paths are resolved against the manifest directory first and
against the project root second.

Per-chart metadata sidecar format (JSON object, all keys optional):

    {
      "scores": [8.1, 7.4, 8.8, 6.9, 7.7],       # 5 numbers in [0, 10]
      "scores": {"Rhythmic_Fidelity": 8.1, ...}, # or a dict keyed by score name
      "anomaly_labels": [0.0, 0.2, ...],         # per-bar severity (0..1)
      "anomalies": {"12": 0.4, "17": 0.9},       # alternative: bar -> severity
      "critique": "[00:12:340 | Rhythmic_Fidelity] ..."  # Chinese mod critique
    }

Aliases accepted: score_targets / modding_scores for scores, anomaly_bars /
bars for anomalies, modding_critique / critique_text / comments / review for
the critique text.  Missing labels never crash training: the dataset falls back
to default scores (5.0), zero anomaly labels and no LM sample.  With
data.dataset.strict_metadata = true a missing/invalid sidecar raises instead.

The feature cache is an npz per chart that stores the full (uncropped) 1/48 beat
grid, chart states, [T,24] kinematics and (optionally) the [T,164] dual-stream
audio features.  Cropping to data.max_seq_len happens per item so that random
cropping is meaningful.  Delete data.cache_dir (or call
OsuManiaDataset.clear_cache) whenever the audio files themselves change; chart
edits are detected automatically from mtime/size.
"""

from __future__ import annotations

import csv
import hashlib
import json
import math
import os
import warnings
from collections import OrderedDict
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Mapping, Sequence

import numpy as np
import torch
from torch.utils.data import DataLoader, Dataset

from data.audio_extractor import extract_audio_features
from data.augmentations import CorruptionRecord, HardNegativeChartGenerator
from data.osu_parser import (
    BeatGrid,
    ChartGrid,
    OsuManiaChart,
    align_chart_to_grid,
    build_chart_representation,
    parse_osu_file,
    parse_osu_text,
)

__all__ = ["OsuManiaDataset", "dynamic_collate", "build_dataloader"]

CACHE_VERSION = "1.0.0"
_SPLIT_ALIASES = {"valid": "val", "validation": "val", "eval": "val", "testing": "test"}

_CRITIQUE_KEYS = (
    "critique",
    "modding_critique",
    "critique_text",
    "comments",
    "review",
    "comment",
)
_SCORE_KEYS = ("scores", "score_targets", "modding_scores", "ratings", "score")
_ANOMALY_KEYS = (
    "anomaly_labels",
    "anomalies",
    "bar_anomalies",
    "anomaly_bars",
    "bars",
    "defects",
)

_CHART_IDENTITY_KEYS = (
    "title",
    "artist",
    "creator",
    "version",
    "dialog",
    "audio_filename",
    "cs",
    "od",
    "hp",
    "stars",
    "duration_ms",
    "first_offset_ms",
    "last_object_ms",
)

# ---------------------------------------------------------------------------
# Config / path helpers
# ---------------------------------------------------------------------------


def _project_root() -> Path:
    return Path(__file__).resolve().parent.parent


def _ensure_config_mapping(config: Any) -> dict[str, Any]:
    if isinstance(config, Mapping):
        return dict(config)
    if isinstance(config, (str, os.PathLike)):
        path = Path(config)
        if not path.is_absolute():
            path = _project_root() / path
        try:
            import yaml
        except Exception as exc:  # pragma: no cover - PyYAML is a hard requirement
            raise RuntimeError("PyYAML is required to load a config file") from exc
        with open(path, "r", encoding="utf-8") as handle:
            loaded = yaml.safe_load(handle) or {}
        if not isinstance(loaded, Mapping):
            raise TypeError(f"config file {path} did not produce a mapping")
        return dict(loaded)
    raise TypeError("config must be a mapping or a path to a yaml file")


def _data_config(config: Mapping[str, Any]) -> dict[str, Any]:
    nested = config.get("data")
    if isinstance(nested, Mapping):
        return dict(nested)
    return dict(config)


def _nested_get(mapping: Any, keys: Sequence[str], default: Any = None) -> Any:
    current: Any = mapping
    for key in keys:
        if not isinstance(current, Mapping) or key not in current:
            return default
        current = current[key]
    return current


def _cfg_value(data_cfg: Mapping[str, Any], key: str, default: Any) -> Any:
    value = data_cfg.get(key)
    return default if value is None else value


def _resolve_data_path(value: Any) -> Path | None:
    if value is None or value == "":
        return None
    path = Path(os.path.expanduser(str(value)))
    if path.is_absolute():
        return path
    candidate = _project_root() / path
    if candidate.exists():
        return candidate
    cwd_candidate = Path.cwd() / path
    if cwd_candidate.exists():
        return cwd_candidate
    return candidate


def _resolve_manifest_relative(value: Any, base: Path) -> Path | None:
    if value is None or value == "":
        return None
    path = Path(os.path.expanduser(str(value)))
    if path.is_absolute():
        return path
    candidate = base / path
    if candidate.exists():
        return candidate
    return _resolve_data_path(value)


def _safe_stem(text: str, max_length: int = 64) -> str:
    cleaned = "".join(ch if ch.isalnum() else "_" for ch in str(text))
    cleaned = "_".join(part for part in cleaned.split("_") if part)
    return (cleaned or "chart")[:max_length]


def _sha1_text(text: str) -> str:
    return hashlib.sha1(text.encode("utf-8", errors="replace")).hexdigest()


def _finite_float(value: Any, default: float = 0.0) -> float:
    try:
        result = float(value)
    except (TypeError, ValueError):
        return float(default)
    if not math.isfinite(result):
        return float(default)
    return result


def _json_safe(value: Any) -> Any:
    if value is None or isinstance(value, (bool, int, float, str)):
        if isinstance(value, float) and not math.isfinite(value):
            return 0.0
        return value
    if isinstance(value, (np.integer,)):
        return int(value)
    if isinstance(value, (np.floating,)):
        result = float(value)
        return result if math.isfinite(result) else 0.0
    if isinstance(value, (np.bool_,)):
        return bool(value)
    if isinstance(value, (list, tuple)):
        return [_json_safe(item) for item in value]
    if isinstance(value, Mapping):
        return {str(key): _json_safe(item) for key, item in value.items()}
    return str(value)


def _finite_array(array: np.ndarray, fill: float = 0.0) -> np.ndarray:
    result = np.asarray(array)
    if np.issubdtype(result.dtype, np.floating):
        if not np.all(np.isfinite(result)):
            result = np.nan_to_num(result, nan=fill, posinf=fill, neginf=fill)
    return result


def _fit_length(array: np.ndarray, length: int, fill: float = 0.0) -> np.ndarray:
    """Crop or zero-pad the first axis of array to exactly length rows."""

    arr = np.asarray(array)
    if arr.ndim == 0:
        arr = arr.reshape(1)
    rows = arr.shape[0]
    if rows == length:
        return arr
    if rows > length:
        return arr[:length]
    tail = list(arr.shape[1:])
    pad = np.full((length - rows, *tail), fill, dtype=arr.dtype)
    return np.concatenate([arr, pad], axis=0)


def _fit_width(array: np.ndarray, width: int) -> np.ndarray:
    arr = np.asarray(array)
    if arr.ndim == 1:
        arr = arr.reshape(-1, 1)
    cols = arr.shape[1]
    if cols == width:
        return arr
    if cols > width:
        return arr[:, :width]
    pad = np.zeros((arr.shape[0], width - cols), dtype=arr.dtype)
    return np.concatenate([arr, pad], axis=1)


# ---------------------------------------------------------------------------
# Corpus discovery
# ---------------------------------------------------------------------------


@dataclass
class _ChartEntry:
    rel_path: str
    path: Path | None = None
    osu_text: str | None = None
    audio_path: Path | None = None
    metadata_path: Path | None = None
    split: str | None = None
    inline_metadata: dict[str, Any] = field(default_factory=dict)

    @property
    def display_name(self) -> str:
        return self.rel_path

    def identity(self) -> dict[str, Any]:
        if self.osu_text is not None:
            return {"kind": "text", "sha1": _sha1_text(self.osu_text), "rel": self.rel_path}
        assert self.path is not None
        try:
            stat = self.path.stat()
            return {
                "kind": "file",
                "path": str(self.path.resolve()),
                "mtime_ns": int(stat.st_mtime_ns),
                "size": int(stat.st_size),
            }
        except OSError:
            return {"kind": "missing", "path": str(self.path), "rel": self.rel_path}

    @property
    def cache_key(self) -> str:
        payload = json.dumps(self.identity(), sort_keys=True, ensure_ascii=False)
        return hashlib.sha1(payload.encode("utf-8")).hexdigest()

    @property
    def chart_stem(self) -> str:
        return Path(self.rel_path).stem


def _normalise_split_name(name: Any) -> str:
    text = str(name or "train").strip().lower()
    return _SPLIT_ALIASES.get(text, text)


def _split_counts(count: int, ratios: Mapping[str, float]) -> dict[str, int]:
    """Allocate a corpus count into train/val/test sizes, keeping tiny corpora usable."""

    names = [name for name in ("train", "val", "test") if float(ratios.get(name, 0.0) or 0.0) > 0.0]
    counts = {name: 0 for name in ("train", "val", "test")}
    if count <= 0:
        return counts
    if count < len(names):
        for name in names[:count]:
            counts[name] = 1
        return counts
    total_ratio = float(sum(float(ratios.get(name, 0.0) or 0.0) for name in names))
    assigned = 0
    for name in names:
        share = float(ratios.get(name, 0.0) or 0.0) / max(total_ratio, 1e-9)
        counts[name] = max(1, int(round(count * share)))
        assigned += counts[name]
    while assigned > count:
        target = max(names, key=lambda name: counts[name])
        if counts[target] <= 1:
            break
        counts[target] -= 1
        assigned -= 1
    while assigned < count:
        counts["train"] += 1
        assigned += 1
    return counts


def _assign_splits(
    entries: list[_ChartEntry],
    ratios: Mapping[str, float],
    seed: int,
) -> list[_ChartEntry]:
    flexible = [entry for entry in entries if not entry.split]
    flexible.sort(key=lambda entry: entry.rel_path.lower())
    if flexible:
        rng = np.random.default_rng(int(seed))
        order = rng.permutation(len(flexible))
        shuffled = [flexible[int(index)] for index in order]
        counts = _split_counts(len(shuffled), ratios)
        cursor = 0
        for split_name in ("train", "val", "test"):
            for _ in range(counts[split_name]):
                if cursor >= len(shuffled):
                    break
                shuffled[cursor].split = split_name
                cursor += 1
        while cursor < len(shuffled):
            shuffled[cursor].split = "train"
            cursor += 1
    entries.sort(key=lambda entry: entry.rel_path.lower())
    return entries


def _manifest_records(path: Path) -> list[dict[str, Any]]:
    suffix = path.suffix.lower()
    records: list[dict[str, Any]] = []
    if suffix in (".jsonl", ".ndjson"):
        for line in path.read_text(encoding="utf-8").splitlines():
            line = line.strip()
            if not line or line.startswith("#"):
                continue
            records.append(json.loads(line))
        return records
    if suffix == ".json":
        loaded = json.loads(path.read_text(encoding="utf-8"))
        if isinstance(loaded, Mapping):
            loaded = loaded.get("charts") or loaded.get("records") or loaded.get("entries") or []
        if not isinstance(loaded, list):
            raise ValueError(f"unsupported manifest structure in {path}")
        return [dict(item) for item in loaded if isinstance(item, Mapping)]
    if suffix in (".csv", ".tsv"):
        delimiter = "," if suffix == ".csv" else "\t"
        with open(path, "r", encoding="utf-8", newline="") as handle:
            reader = csv.DictReader(handle, delimiter=delimiter)
            for row in reader:
                clean = {str(k).strip(): v for k, v in row.items() if k is not None}
                if any(value not in (None, "") for value in clean.values()):
                    records.append(clean)
        return records
    raise ValueError(f"unsupported manifest extension: {path}")


def _entry_from_manifest_record(
    record: Mapping[str, Any],
    base_dir: Path,
    data_cfg: Mapping[str, Any],
    index: int,
) -> _ChartEntry | None:
    osu_value = (
        record.get("osu_path")
        or record.get("path")
        or record.get("file")
        or record.get("osu")
    )
    osu_text = record.get("osu_text") or record.get("text")
    name = record.get("name") or record.get("id") or record.get("title") or f"chart_{index:05d}"
    audio_value = record.get("audio_path") or record.get("audio")
    metadata_value = record.get("metadata_path") or record.get("metadata")
    split = record.get("split")

    osu_path: Path | None = None
    if osu_value:
        osu_path = _resolve_manifest_relative(osu_value, base_dir)
        if osu_path is not None and not osu_path.is_file():
            warnings.warn(
                f"manifest entry {index} references a missing .osu file: {osu_value}",
                RuntimeWarning,
                stacklevel=2,
            )
            osu_path = None
    if osu_path is None and not osu_text:
        warnings.warn(
            f"manifest entry {index} has neither a readable .osu path nor inline osu_text; skipped",
            RuntimeWarning,
            stacklevel=2,
        )
        return None

    audio_path: Path | None = None
    if audio_value:
        audio_path = _resolve_manifest_relative(audio_value, base_dir)
        if audio_path is not None and not audio_path.is_file():
            warnings.warn(
                f"manifest entry {index} references a missing audio file: {audio_value}",
                RuntimeWarning,
                stacklevel=2,
            )
            audio_path = None

    metadata_path: Path | None = None
    if metadata_value:
        metadata_path = _resolve_manifest_relative(metadata_value, base_dir)
        if metadata_path is not None and not metadata_path.is_file():
            warnings.warn(
                f"manifest entry {index} references a missing metadata file: {metadata_value}",
                RuntimeWarning,
                stacklevel=2,
            )
            metadata_path = None

    inline_metadata: dict[str, Any] = {}
    for key in (
        *_SCORE_KEYS,
        *_ANOMALY_KEYS,
        *_CRITIQUE_KEYS,
    ):
        if key in record and record[key] not in (None, ""):
            inline_metadata[key] = record[key]

    rel_path = str(name)
    if osu_path is not None:
        try:
            rel_path = osu_path.relative_to(Path.cwd()).as_posix()
        except ValueError:
            rel_path = str(name if not str(name).lower().endswith(".osu") else name)
        if not rel_path.lower().endswith(".osu"):
            rel_path += ".osu"

    return _ChartEntry(
        rel_path=rel_path,
        path=osu_path,
        osu_text=str(osu_text) if osu_text else None,
        audio_path=audio_path,
        metadata_path=metadata_path,
        split=_normalise_split_name(split) if split else None,
        inline_metadata=inline_metadata,
    )


def _discover_entries(config: Mapping[str, Any]) -> list[_ChartEntry]:
    data_cfg = _data_config(config)
    manifest_value = data_cfg.get("manifest")
    if manifest_value:
        manifest_path = _resolve_data_path(manifest_value)
        if manifest_path is None or not manifest_path.is_file():
            raise RuntimeError(
                "data.manifest was provided but the file does not exist: "
                f"{manifest_value!r} (resolved to {manifest_path})"
            )
        raw_records = _manifest_records(manifest_path)
        entries: list[_ChartEntry] = []
        for index, record in enumerate(raw_records):
            entry = _entry_from_manifest_record(
                record, manifest_path.parent, data_cfg, index
            )
            if entry is not None:
                entries.append(entry)
        if not entries:
            raise RuntimeError(
                f"manifest {manifest_path} did not contain any usable chart entry. "
                "Each record needs osu_path/path/... or osu_text."
            )
        return entries

    osu_dir = _resolve_data_path(data_cfg.get("osu_dir"))
    if osu_dir is None:
        raise RuntimeError(
            "No corpus configured: please set data.osu_dir or data.manifest in the config."
        )
    if osu_dir.is_file() and osu_dir.suffix.lower() == ".osu":
        return [_ChartEntry(rel_path=osu_dir.name, path=osu_dir)]
    if not osu_dir.is_dir():
        raise RuntimeError(
            "Empty corpus: data.osu_dir does not exist or is not a directory.\n"
            f"  configured path : {data_cfg.get('osu_dir')!r}\n"
            f"  resolved path   : {osu_dir}\n"
            "Expected layout: <data.osu_dir>/**/*.osu (audio files under data.audio_dir)."
        )
    paths = sorted(
        (path for path in osu_dir.rglob("*.osu") if path.is_file()),
        key=lambda path: path.relative_to(osu_dir).as_posix().lower(),
    )
    if not paths:
        raise RuntimeError(
            "Empty corpus: no .osu charts were found.\n"
            f"  scanned directory: {osu_dir}\n"
            "Expected layout: <data.osu_dir>/**/*.osu (audio files under data.audio_dir)."
            " Provide data.manifest for inline/custom corpora."
        )
    return [
        _ChartEntry(rel_path=path.relative_to(osu_dir).as_posix(), path=path)
        for path in paths
    ]


# ---------------------------------------------------------------------------
# Tokenizer loading
# ---------------------------------------------------------------------------


def _load_tokenizer(config: Mapping[str, Any]) -> Any | None:
    data_cfg = _data_config(config)
    dataset_cfg = data_cfg.get("dataset") if isinstance(data_cfg.get("dataset"), Mapping) else {}
    candidate = dataset_cfg.get("tokenizer")
    if candidate is not None and not isinstance(candidate, (str, os.PathLike)):
        return candidate
    target = dataset_cfg.get("tokenizer_path") or (
        candidate if isinstance(candidate, (str, os.PathLike)) else None
    )
    if target is None:
        critique_cfg = _nested_get(config, ("model", "heads", "critique"), {})
        mode = str(critique_cfg.get("mode", "local")) if isinstance(critique_cfg, Mapping) else "local"
        if mode.lower().startswith("qwen"):
            target = critique_cfg.get("qwen_model_name") if isinstance(critique_cfg, Mapping) else None
    if target is None:
        return None
    try:
        from transformers import AutoTokenizer  # type: ignore
    except Exception:
        warnings.warn(
            "transformers is not installed; no critique tokenizer could be loaded. "
            "Stage 3 will train scores/anomalies only (empty LM samples).",
            RuntimeWarning,
            stacklevel=2,
        )
        return None
    try:
        return AutoTokenizer.from_pretrained(str(target))
    except Exception as exc:
        warnings.warn(
            f"could not load tokenizer {target!r}: {exc!r}. Stage 3 LM samples will be empty.",
            RuntimeWarning,
            stacklevel=2,
        )
        return None


# ---------------------------------------------------------------------------
# Dataset
# ---------------------------------------------------------------------------


class OsuManiaDataset(Dataset):
    """PyTorch dataset for all three training stages of OsuMania4K-CriticFormer."""

    def __init__(
        self,
        config: Mapping[str, Any] | str | os.PathLike,
        split: str = "train",
        stage: int = 1,
        paired_negatives: bool | None = None,
        tokenizer: Any = None,
    ) -> None:
        config_map = _ensure_config_mapping(config)
        self.config: dict[str, Any] = config_map
        self.data_config: dict[str, Any] = _data_config(config_map)
        data_cfg = self.data_config
        dataset_cfg = data_cfg.get("dataset") if isinstance(data_cfg.get("dataset"), Mapping) else {}

        self.split = _normalise_split_name(split)
        if self.split not in ("train", "val", "test"):
            raise ValueError(
                f"unknown split {split!r}; expected one of train / val / test"
            )
        self.stage = int(stage)
        if self.stage not in (1, 2, 3):
            raise ValueError(f"stage must be 1, 2 or 3, got {self.stage}")

        self.seed = int(
            _nested_get(config_map, ("project", "seed"), data_cfg.get("seed", 42)) or 42
        )
        self.subdivision = int(
            _cfg_value(data_cfg, "grid_subdivision", _nested_get(config_map, ("project", "grid_subdivision"), 48))
        )
        self.beats_per_bar = int(_cfg_value(data_cfg, "beats_per_bar", 4))
        self.num_columns = int(_cfg_value(data_cfg, "num_columns", 4))
        self.max_seq_len = int(_cfg_value(data_cfg, "max_seq_len", 8192))
        self.min_seq_len = int(_cfg_value(data_cfg, "min_seq_len", 0) or 0)
        self.crop_mode = str(_cfg_value(data_cfg, "crop_mode", "random")).lower()
        self.eval_center_crop = bool(dataset_cfg.get("eval_center_crop", True))
        self.audio_dim = int(_cfg_value(data_cfg, "audio_dim", 164))
        self.perc_dim = int(_cfg_value(data_cfg, "perc_dim", 80))
        self.harm_dim = int(_cfg_value(data_cfg, "harm_dim", 84))
        self.strict_audio = bool(_cfg_value(data_cfg, "strict_audio", False))
        self.use_cache = bool(dataset_cfg.get("use_cache", data_cfg.get("use_cache", True)))
        self.cache_audio = bool(_cfg_value(data_cfg, "cache_audio", True))
        self.strict_metadata = bool(dataset_cfg.get("strict_metadata", False))
        self.return_metadata = bool(dataset_cfg.get("return_metadata", True))
        self.default_score_value = float(dataset_cfg.get("default_score", 5.0))
        self.negative_align_tolerance_steps = float(
            dataset_cfg.get("negative_align_tolerance_steps", 12.0)
        )
        self.memory_cache_size = max(0, int(dataset_cfg.get("memory_cache_size", 2)))
        self.chart_cache_size = max(0, int(dataset_cfg.get("chart_cache_size", 32)))

        score_names = _nested_get(config_map, ("model", "heads", "score_names"), None)
        if not isinstance(score_names, Sequence) or not score_names:
            score_names = [
                "Rhythmic_Fidelity",
                "Structural_Expressiveness",
                "Playability_Flow",
                "Creativity_Gimmick",
                "Rankability",
            ]
        self.score_names = [str(name) for name in score_names]
        self.score_dim = len(self.score_names)
        critique_cfg = _nested_get(config_map, ("model", "heads", "critique"), {})
        max_position = 512
        if isinstance(critique_cfg, Mapping):
            max_position = int(critique_cfg.get("max_position", 512) or 512)
        self.max_critique_len = max(
            8, int(dataset_cfg.get("max_critique_len", max_position - 1) or (max_position - 1))
        )

        self.osu_dir = _resolve_data_path(data_cfg.get("osu_dir"))
        self.audio_dir = _resolve_data_path(data_cfg.get("audio_dir"))
        self.cache_dir = _resolve_data_path(data_cfg.get("cache_dir"))
        self.metadata_dir = _resolve_data_path(data_cfg.get("metadata_dir"))

        if tokenizer is not None:
            self.tokenizer = self._resolve_tokenizer(tokenizer)
        else:
            # _load_tokenizer already honours data.dataset.tokenizer (object or
            # path) and data.dataset.tokenizer_path / qwen2.5 model name.
            self.tokenizer = _load_tokenizer(config_map)

        all_entries = _discover_entries(config_map)
        ratios = {
            "train": float(_cfg_value(data_cfg, "train_ratio", 0.9)),
            "val": float(_cfg_value(data_cfg, "val_ratio", 0.05)),
            "test": float(_cfg_value(data_cfg, "test_ratio", 0.05)),
        }
        all_entries = _assign_splits(all_entries, ratios, self.seed)
        selected = [entry for entry in all_entries if entry.split == self.split]
        if not selected:
            counts = {
                name: sum(1 for entry in all_entries if entry.split == name)
                for name in ("train", "val", "test")
            }
            if len(all_entries) < 10:
                warnings.warn(
                    f"split {self.split!r} is empty for a tiny corpus "
                    f"({len(all_entries)} chart(s), split counts {counts}); "
                    "falling back to the whole corpus for smoke testing.",
                    RuntimeWarning,
                    stacklevel=2,
                )
                selected = list(all_entries)
            else:
                raise RuntimeError(
                    f"split {self.split!r} contains no chart "
                    f"(corpus={len(all_entries)}, split counts={counts}); "
                    "adjust data.train_ratio / val_ratio / test_ratio or the manifest splits."
                )
        self.entries: list[_ChartEntry] = selected
        self._split_counts = {
            name: sum(1 for entry in all_entries if entry.split == name)
            for name in ("train", "val", "test")
        }

        effective_paired = paired_negatives
        if effective_paired is None:
            configured = bool(dataset_cfg.get("paired_negatives", False))
            effective_paired = configured or (self.stage == 2)
        self.paired_negatives = bool(effective_paired)

        negative_types = dataset_cfg.get("negative_types")
        if negative_types is None:
            augment_cfg = data_cfg.get("augment")
            if isinstance(augment_cfg, Mapping):
                negative_types = augment_cfg.get("forced_types")
        if negative_types is not None and not isinstance(negative_types, (list, tuple)):
            negative_types = None
        self.negative_types: list[str] | None = (
            [str(kind) for kind in negative_types] if negative_types else None
        )

        augment_cfg = data_cfg.get("augment") if isinstance(data_cfg.get("augment"), Mapping) else {}
        generator_config = dict(config_map)
        if augment_cfg and "augment" not in config_map:
            generator_config["augment"] = dict(augment_cfg)
        self.negative_generator = HardNegativeChartGenerator(
            config=generator_config, seed=self.seed
        )

        if self.use_cache and self.cache_dir is not None:
            try:
                self.cache_dir.mkdir(parents=True, exist_ok=True)
            except OSError as exc:
                warnings.warn(
                    f"could not create cache dir {self.cache_dir!r}: {exc!r}; caching disabled",
                    RuntimeWarning,
                    stacklevel=2,
                )
                self.use_cache = False

        self._audio_index_cache: dict[str, Path] | None = None
        self._chart_cache: OrderedDict[str, OsuManiaChart] = OrderedDict()
        self._payload_memory: OrderedDict[str, dict[str, Any]] = OrderedDict()
        self._warned: set[str] = set()
        self._epoch = 0
        self._config_fingerprint = self._build_config_fingerprint()
        self.audio_device = self._resolve_audio_device()

    # -- basic protocol -------------------------------------------------------
    def __len__(self) -> int:
        return len(self.entries)

    @property
    def corpus_size(self) -> int:
        return len(self.entries)

    @property
    def split_counts(self) -> dict[str, int]:
        return dict(self._split_counts)

    def set_epoch(self, epoch: int) -> None:
        """Set the epoch used for deterministic random cropping / negative seeds."""

        self._epoch = int(epoch)

    def __getitem__(self, index: int) -> dict[str, Any]:
        entry = self.entries[index]
        payload = self._get_payload(entry)
        grid_arrays = payload["grid_arrays"]
        chart_arrays = payload["chart_arrays"]
        audio_arrays = payload["audio_arrays"]
        if audio_arrays is None:
            audio_arrays = self._extract_audio_for_payload(entry, payload)
            payload["audio_arrays"] = audio_arrays

        n_steps = int(np.asarray(chart_arrays["states"]).shape[0])
        start, stop = self._crop_window(n_steps, index)
        window = slice(start, stop)
        length = stop - start
        if length <= 0:
            raise RuntimeError(
                f"empty crop for chart {entry.rel_path!r} (n_steps={n_steps}); "
                "check data.max_seq_len / data.crop_mode"
            )

        states = np.asarray(chart_arrays["states"])[window].astype(np.int64, copy=False)
        kin = _finite_array(np.asarray(chart_arrays["kin"])[window]).astype(np.float32, copy=False)
        bar_index_full = np.asarray(grid_arrays["bar_index"])[window].astype(np.int64, copy=False)
        bar_offset = int(bar_index_full[0]) if bar_index_full.size else 0
        bar_index = (bar_index_full - bar_offset).astype(np.int64, copy=False)
        n_bars = int(bar_index[-1]) + 1 if bar_index.size else 1

        audio = _fit_width(
            _finite_array(np.asarray(audio_arrays["audio"])[window]), self.audio_dim
        ).astype(np.float32, copy=False)
        onset_env = _finite_array(np.asarray(audio_arrays["onset_env"])[window]).astype(
            np.float32, copy=False
        )
        rms_db = _finite_array(np.asarray(audio_arrays["rms_db"])[window]).astype(
            np.float32, copy=False
        )
        is_break = np.asarray(audio_arrays["is_break"])[window].astype(np.float32, copy=False)
        if is_break.ndim != 1:
            is_break = is_break.reshape(-1)

        item: dict[str, Any] = {
            "audio_features": np.ascontiguousarray(audio, dtype=np.float32),
            "states": np.ascontiguousarray(states, dtype=np.int64),
            "kin": np.ascontiguousarray(kin, dtype=np.float32),
            "phase_id": np.ascontiguousarray(
                np.asarray(grid_arrays["phase_id"])[window].astype(np.int64, copy=False)
            ),
            "phase_sin": np.ascontiguousarray(
                np.asarray(grid_arrays["phase_sin"])[window].astype(np.float32, copy=False)
            ),
            "phase_cos": np.ascontiguousarray(
                np.asarray(grid_arrays["phase_cos"])[window].astype(np.float32, copy=False)
            ),
            "delta_ms": np.ascontiguousarray(
                _finite_array(np.asarray(grid_arrays["delta_ms"])[window]).astype(
                    np.float32, copy=False
                )
            ),
            "ms": np.ascontiguousarray(
                _finite_array(np.asarray(grid_arrays["times_ms"])[window]).astype(
                    np.float32, copy=False
                )
            ),
            "bpm": np.ascontiguousarray(
                _finite_array(np.asarray(grid_arrays["bpm"])[window]).astype(
                    np.float32, copy=False
                )
            ),
            "sv": np.ascontiguousarray(
                _finite_array(np.asarray(grid_arrays["sv"])[window]).astype(
                    np.float32, copy=False
                )
            ),
            "effective_velocity": np.ascontiguousarray(
                _finite_array(np.asarray(grid_arrays["effective_velocity"])[window]).astype(
                    np.float32, copy=False
                )
            ),
            "bar_index": np.ascontiguousarray(bar_index, dtype=np.int64),
            "onset_env": np.ascontiguousarray(onset_env, dtype=np.float32),
            "rms_db": np.ascontiguousarray(rms_db, dtype=np.float32),
            "is_break": np.ascontiguousarray(is_break, dtype=np.float32),
            "length": int(length),
            "n_bars": int(n_bars),
        }

        metadata: dict[str, Any] = self._entry_metadata(entry, payload)
        metadata["crop_start"] = int(start)
        metadata["crop_stop"] = int(stop)
        metadata["n_steps"] = int(n_steps)
        metadata["n_bars"] = int(n_bars)

        if self.stage == 3:
            sidecar = self._read_metadata_sidecar(entry, payload)
            scores, anomalies, critique_text = self._labels_from_metadata(
                sidecar, payload, bar_offset, n_bars
            )
            item["score_targets"] = np.ascontiguousarray(scores, dtype=np.float32)
            item["anomaly_labels"] = np.ascontiguousarray(anomalies, dtype=np.float32)
            input_ids, labels, attention_mask = self._tokenize_critique(critique_text)
            item["critique_input_ids"] = input_ids
            item["critique_labels"] = labels
            item["critique_attention_mask"] = attention_mask
            metadata["critique_text"] = critique_text or ""
            metadata["has_scores"] = bool(sidecar is not None)
            metadata["has_critique"] = bool(critique_text)
            metadata["has_lm_sample"] = bool(input_ids.size)

        if self.paired_negatives:
            item.update(
                self._make_negative(
                    entry=entry,
                    payload=payload,
                    window=window,
                    bar_offset=bar_offset,
                    n_bars=n_bars,
                    index=index,
                    onset_env=onset_env,
                )
            )

        item["audio_missing"] = bool(payload.get("meta", {}).get("audio_missing", True))
        metadata["audio_missing"] = item["audio_missing"]
        metadata["audio_path"] = payload.get("meta", {}).get("audio_path")
        metadata["negative_types"] = list(self.negative_types or [])
        item["metadata"] = _json_safe(metadata) if self.return_metadata else {}
        return item

    # -- audio device ---------------------------------------------------------
    def _resolve_audio_device(self) -> str | None:
        configured = str(_cfg_value(self.data_config, "audio_device", "auto")).lower()
        if configured in ("auto", "cuda_if_available", "") or configured.startswith("cuda"):
            try:
                cuda_available = bool(torch.cuda.is_available())
            except Exception as exc:
                self._warn_once(
                    "cuda_probe",
                    f"torch.cuda.is_available() failed ({exc!r}); falling back to CPU audio extraction",
                )
                cuda_available = False
            if cuda_available and (configured.startswith("cuda") or configured == "auto"):
                return "cuda"
            return None
        if configured == "cpu":
            return None
        return configured

    def _audio_feature_config(self) -> dict[str, Any]:
        merged = dict(self.data_config)
        merged["data"] = dict(self.data_config)
        return merged

    # -- tokenizer ------------------------------------------------------------
    def _resolve_tokenizer(self, tokenizer: Any) -> Any | None:
        if tokenizer is None:
            return _load_tokenizer(self.config)
        candidate = tokenizer
        if isinstance(candidate, (str, os.PathLike)):
            try:
                from transformers import AutoTokenizer  # type: ignore

                return AutoTokenizer.from_pretrained(str(candidate))
            except Exception as exc:
                warnings.warn(
                    f"could not load tokenizer {str(candidate)!r}: {exc!r}",
                    RuntimeWarning,
                    stacklevel=2,
                )
                return None
        return candidate

    def _extract_token_ids(self, output: Any) -> list[int]:
        if output is None:
            return []
        if isinstance(output, Mapping):
            output = output.get("input_ids", output.get("ids"))
        elif hasattr(output, "input_ids"):
            output = output.input_ids
        if isinstance(output, torch.Tensor):
            array = output.detach().cpu().numpy()
        else:
            array = np.asarray(output)
        if array.ndim >= 2:
            array = array[0]
        try:
            values = array.reshape(-1).tolist()
        except Exception:
            return []
        return [int(value) for value in values if str(value).lstrip("-").isdigit()]

    def _tokenize_critique(
        self, critique_text: str | None
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        empty_ids = np.zeros(0, dtype=np.int64)
        empty_labels = np.zeros(0, dtype=np.int64)
        empty_mask = np.zeros(0, dtype=bool)
        if not critique_text or self.tokenizer is None:
            return empty_ids, empty_labels, empty_mask
        text = str(critique_text).strip()
        if not text:
            return empty_ids, empty_labels, empty_mask
        max_length = self.max_critique_len
        ids: list[int] = []
        tokenizer = self.tokenizer
        errors: list[str] = []
        try:
            if callable(tokenizer):
                try:
                    encoded = tokenizer(
                        text,
                        add_special_tokens=True,
                        truncation=True,
                        max_length=max_length,
                    )
                except TypeError:
                    encoded = tokenizer(text)
                ids = self._extract_token_ids(encoded)
            elif hasattr(tokenizer, "encode"):
                encoded = tokenizer.encode(
                    text,
                    add_special_tokens=True,
                    truncation=True,
                    max_length=max_length,
                )
                ids = self._extract_token_ids(encoded)
        except Exception as exc:
            errors.append(repr(exc))
            ids = []
        if not ids:
            try:
                if hasattr(tokenizer, "encode"):
                    ids = self._extract_token_ids(
                        tokenizer.encode(text, add_special_tokens=True)
                    )
            except Exception as exc:
                errors.append(repr(exc))
        if not ids:
            self._warn_once(
                "tokenizer",
                f"could not tokenize critique text with tokenizer {type(tokenizer).__name__}: "
                f"{'; '.join(errors) or 'empty token ids'}; LM sample skipped",
            )
            return empty_ids, empty_labels, empty_mask
        ids = ids[:max_length]
        input_ids = np.asarray(ids, dtype=np.int64)
        labels = np.asarray(ids, dtype=np.int64).copy()
        attention_mask = np.ones(input_ids.shape[0], dtype=bool)
        return input_ids, labels, attention_mask

    # -- metadata / labels ----------------------------------------------------
    def _read_metadata_sidecar(
        self, entry: _ChartEntry, payload: Mapping[str, Any]
    ) -> Any | None:
        if entry.inline_metadata:
            return dict(entry.inline_metadata)
        metadata_path = entry.metadata_path or self._guess_metadata_path(entry)
        if metadata_path is None or not metadata_path.is_file():
            if self.strict_metadata:
                raise RuntimeError(
                    f"strict_metadata is enabled but no metadata sidecar was found for "
                    f"chart {entry.rel_path!r} (looked in {self.metadata_dir})"
                )
            self._warn_once(
                f"metadata_missing:{entry.rel_path}",
                f"no metadata sidecar for chart {entry.rel_path!r}; using default labels",
            )
            return None
        try:
            raw = json.loads(metadata_path.read_text(encoding="utf-8"))
        except Exception as exc:
            if self.strict_metadata:
                raise RuntimeError(
                    f"failed to read metadata sidecar {metadata_path}: {exc!r}"
                ) from exc
            self._warn_once(
                f"metadata_invalid:{metadata_path}",
                f"failed to read metadata sidecar {metadata_path}: {exc!r}; using defaults",
            )
            return None
        return raw

    def _guess_metadata_path(self, entry: _ChartEntry) -> Path | None:
        if self.metadata_dir is None:
            return None
        rel = Path(entry.rel_path)
        candidates = [
            self.metadata_dir / rel.with_suffix(".json"),
            self.metadata_dir / rel.parent / (rel.stem + ".json.txt"),
            self.metadata_dir / (rel.stem + ".json"),
            self.metadata_dir / (rel.name + ".json"),
        ]
        for candidate in candidates:
            if candidate.is_file():
                return candidate
        return None

    def _parse_scores(self, raw: Any) -> np.ndarray:
        default = np.full((self.score_dim,), self.default_score_value, dtype=np.float32)
        if not isinstance(raw, Mapping):
            return default
        value: Any = None
        for key in _SCORE_KEYS:
            if key in raw and raw[key] is not None:
                value = raw[key]
                break
        if value is None:
            return default
        scores = default.copy()
        if isinstance(value, Mapping):
            for index, name in enumerate(self.score_names):
                candidate = value.get(name)
                if candidate is None:
                    candidate = value.get(name.lower())
                if candidate is None:
                    candidate = value.get(name.replace("_", " ").lower())
                if candidate is None:
                    continue
                scores[index] = _finite_float(candidate, self.default_score_value)
        elif isinstance(value, (list, tuple, np.ndarray)):
            for index, candidate in enumerate(list(value)[: self.score_dim]):
                scores[index] = _finite_float(candidate, self.default_score_value)
        else:
            return default
        scores = np.nan_to_num(
            scores, nan=self.default_score_value, posinf=10.0, neginf=0.0
        ).astype(np.float32)
        return np.clip(scores, 0.0, 10.0).astype(np.float32)

    def _parse_anomalies(self, raw: Any) -> np.ndarray | None:
        if not isinstance(raw, Mapping):
            return None
        value: Any = None
        for key in _ANOMALY_KEYS:
            if key in raw and raw[key] is not None:
                value = raw[key]
                break
        if value is None:
            return None
        pairs: dict[int, float] = {}
        if isinstance(value, Mapping):
            for key, item in value.items():
                try:
                    bar = int(float(key))
                except (TypeError, ValueError):
                    continue
                pairs[bar] = _finite_float(item, 0.0)
            nested_bars = value.get("bars")
            nested_labels = value.get("labels") or value.get("values")
            if isinstance(nested_bars, (list, tuple)) and isinstance(
                nested_labels, (list, tuple)
            ):
                for bar, label in zip(nested_bars, nested_labels):
                    try:
                        pairs[int(bar)] = _finite_float(label, 0.0)
                    except (TypeError, ValueError):
                        continue
        elif isinstance(value, (list, tuple, np.ndarray)):
            numeric: list[float] = []
            structured: list[tuple[int, float]] = []
            is_structured = False
            for item in value:
                if isinstance(item, Mapping):
                    is_structured = True
                    bar = item.get("bar_index", item.get("bar", item.get("index")))
                    label = item.get("severity", item.get("label", item.get("value", item.get("anomaly", 0.0))))
                    try:
                        structured.append((int(bar), _finite_float(label, 0.0)))
                    except (TypeError, ValueError):
                        continue
                else:
                    if is_structured:
                        continue
                    numeric.append(_finite_float(item, 0.0))
            if structured:
                for bar, label in structured:
                    pairs[bar] = max(pairs.get(bar, 0.0), label)
            elif numeric:
                return np.clip(np.asarray(numeric, dtype=np.float32), 0.0, 1.0)
        if not pairs:
            return None
        size = max(pairs) + 1
        result = np.zeros(size, dtype=np.float32)
        for bar, label in pairs.items():
            if 0 <= bar < size:
                result[bar] = max(result[bar], float(label))
        return np.clip(result, 0.0, 1.0)

    def _parse_critique(self, raw: Any) -> str | None:
        if not isinstance(raw, Mapping):
            return None
        value: Any = None
        for key in _CRITIQUE_KEYS:
            if key in raw and raw[key] not in (None, ""):
                value = raw[key]
                break
        if value is None:
            return None
        if isinstance(value, Mapping):
            value = value.get("text") or value.get("critique") or json.dumps(
                value, ensure_ascii=False
            )
        if isinstance(value, (list, tuple)):
            parts = [str(item) for item in value if item not in (None, "")]
            return "\n".join(parts) if parts else None
        text = str(value).strip()
        return text or None

    def _labels_from_metadata(
        self,
        raw: Any,
        payload: Mapping[str, Any],
        bar_offset: int,
        n_bars: int,
    ) -> tuple[np.ndarray, np.ndarray, str | None]:
        scores = self._parse_scores(raw)
        anomalies_full = self._parse_anomalies(raw)
        anomalies = np.zeros((n_bars,), dtype=np.float32)
        if anomalies_full is not None and anomalies_full.size:
            take = anomalies_full[bar_offset : bar_offset + n_bars]
            if take.size:
                anomalies[: take.size] = take[:n_bars]
        critique_text = self._parse_critique(raw)
        return scores, anomalies, critique_text

    def _entry_metadata(
        self, entry: _ChartEntry, payload: Mapping[str, Any]
    ) -> dict[str, Any]:
        meta = payload.get("meta", {}) if isinstance(payload, Mapping) else {}
        identity = {}
        for key in _CHART_IDENTITY_KEYS:
            if key in meta and meta[key] is not None:
                identity[key] = _json_safe(meta[key])
        identity.update(
            {
                "rel_path": entry.rel_path,
                "split": self.split,
                "stage": self.stage,
                "cache_fingerprint": meta.get("fingerprint"),
            }
        )
        return identity

    # -- path / audio helpers -------------------------------------------------
    def _entry_fingerprint(self, entry: _ChartEntry) -> str:
        payload = {
            "version": CACHE_VERSION,
            "chart": entry.identity(),
            "config": self._config_fingerprint,
        }
        encoded = json.dumps(payload, sort_keys=True, ensure_ascii=False).encode("utf-8")
        return hashlib.sha1(encoded).hexdigest()

    def _build_config_fingerprint(self) -> dict[str, Any]:
        audio_keys = (
            "sample_rate",
            "n_mels",
            "n_fft",
            "hop_length",
            "fmin",
            "fmax",
            "cqt_bins_per_octave",
            "hpss_margin",
            "silence_rms_db",
            "break_onset_threshold",
        )
        return {
            "subdivision": self.subdivision,
            "beats_per_bar": self.beats_per_bar,
            "num_columns": self.num_columns,
            "audio_dim": self.audio_dim,
            "audio": {key: _json_safe(self.data_config.get(key)) for key in audio_keys},
        }

    def _cache_path(self, entry: _ChartEntry, fingerprint: str) -> Path | None:
        if self.cache_dir is None:
            return None
        stem = _safe_stem(entry.rel_path.replace("\\", "/"), 48)
        return self.cache_dir / f"{fingerprint[:24]}_{stem}.npz"

    def _audio_index(self) -> dict[str, Path]:
        if self._audio_index_cache is not None:
            return self._audio_index_cache
        index: dict[str, Path] = {}
        audio_dir = self.audio_dir
        if audio_dir is not None and audio_dir.is_dir():
            try:
                for path in audio_dir.rglob("*"):
                    if not path.is_file():
                        continue
                    name = path.name.lower()
                    stem = path.stem.lower()
                    index.setdefault(name, path)
                    index.setdefault(stem, path)
            except OSError as exc:
                self._warn_once(
                    "audio_index",
                    f"could not fully scan audio directory {audio_dir}: {exc!r}; "
                    f"continuing with the {len(index)} entries resolved so far",
                )
        self._audio_index_cache = index
        return index

    def _audio_candidates(
        self, audio_filename: str | None, chart_dir: Path | None
    ) -> list[Path]:
        candidates: list[Path] = []
        if not audio_filename:
            return candidates
        name = Path(str(audio_filename).replace("\\", "/")).name
        if chart_dir is not None:
            candidates.extend(
                [
                    chart_dir / str(audio_filename),
                    chart_dir / name,
                ]
            )
        if self.audio_dir is not None:
            candidates.extend(
                [
                    self.audio_dir / str(audio_filename),
                    self.audio_dir / name,
                ]
            )
        if self.osu_dir is not None and self.osu_dir.is_file():
            candidates.append(self.osu_dir.parent / name)
        unique: list[Path] = []
        seen: set[str] = set()
        for candidate in candidates:
            key = str(candidate).lower()
            if key in seen:
                continue
            seen.add(key)
            unique.append(candidate)
        return unique

    def _find_audio_path(
        self,
        entry: _ChartEntry,
        audio_filename: str | None = None,
        chart_path: str | None = None,
    ) -> Path | None:
        if entry.audio_path is not None and entry.audio_path.is_file():
            return entry.audio_path
        chart_dir: Path | None = None
        if entry.path is not None:
            chart_dir = entry.path.parent
        elif chart_path:
            try:
                candidate = Path(chart_path)
                chart_dir = candidate.parent if candidate.is_file() or candidate.suffix else None
            except Exception:
                chart_dir = None
        for candidate in self._audio_candidates(audio_filename, chart_dir):
            try:
                if candidate.is_file():
                    return candidate
            except OSError:
                continue
        index = self._audio_index()
        if audio_filename:
            name = Path(str(audio_filename).replace("\\", "/")).name.lower()
            stem = Path(name).stem.lower()
            if name in index:
                return index[name]
            if stem in index:
                return index[stem]
        if entry.path is not None:
            name = entry.path.name.lower()
            stem = entry.path.stem.lower()
            if name in index:
                return index[name]
            if stem in index:
                return index[stem]
        return None

    # -- chart parsing --------------------------------------------------------
    def _load_chart(self, entry: _ChartEntry) -> OsuManiaChart:
        key = entry.cache_key
        if self.chart_cache_size > 0:
            cached = self._chart_cache.get(key)
            if cached is not None:
                self._chart_cache.move_to_end(key)
                return cached
        try:
            if entry.osu_text is not None:
                chart = parse_osu_text(entry.osu_text, path=entry.rel_path)
            else:
                assert entry.path is not None
                chart = parse_osu_file(str(entry.path))
        except Exception as exc:
            raise RuntimeError(
                f"failed to parse chart {entry.rel_path!r}: {exc!r}. "
                "Check that the file is a valid osu!mania 4K .osu chart."
            ) from exc
        if chart is None:
            raise RuntimeError(f"parser returned None for chart {entry.rel_path!r}")
        hit_objects = list(getattr(chart, "hit_objects", []) or [])
        if not hit_objects:
            raise RuntimeError(
                f"chart {entry.rel_path!r} contains no hit objects; "
                "it cannot be used for training."
            )
        if self.chart_cache_size > 0:
            self._chart_cache[key] = chart
            while len(self._chart_cache) > self.chart_cache_size:
                self._chart_cache.popitem(last=False)
        return chart

    # -- payload build / cache ------------------------------------------------
    def _get_payload(self, entry: _ChartEntry) -> dict[str, Any]:
        fingerprint = self._entry_fingerprint(entry)
        cache_path = self._cache_path(entry, fingerprint)
        allow_legacy_cache = False
        if self.use_cache and self.cache_dir is not None and cache_path is not None \
                and not cache_path.is_file() and bool(self.data_config.get("cache_only", False)):
            stem = _safe_stem(entry.rel_path.replace("\\", "/"), 48)
            candidates = sorted(self.cache_dir.glob(f"*_{stem}.npz"))
            if candidates:
                cache_path = candidates[0]
                allow_legacy_cache = True
        memory_key = str(cache_path) if cache_path is not None else entry.cache_key
        if self.memory_cache_size > 0:
            cached_payload = self._payload_memory.get(memory_key)
            if cached_payload is not None:
                self._payload_memory.move_to_end(memory_key)
                return cached_payload
        payload: dict[str, Any] | None = None
        if self.use_cache and cache_path is not None and cache_path.is_file():
            payload = self._load_cached_payload(
                cache_path, fingerprint, entry, allow_legacy_cache=allow_legacy_cache)
        if payload is None:
            payload = self._build_payload(entry, fingerprint)
            if self.use_cache and cache_path is not None:
                self._save_cached_payload(cache_path, payload)
        if self.memory_cache_size > 0:
            self._payload_memory[memory_key] = payload
            while len(self._payload_memory) > self.memory_cache_size:
                self._payload_memory.popitem(last=False)
        return payload

    def _build_payload(self, entry: _ChartEntry, fingerprint: str) -> dict[str, Any]:
        chart = self._load_chart(entry)
        try:
            representation = build_chart_representation(
                chart,
                subdivision=self.subdivision,
                beats_per_bar=self.beats_per_bar,
                max_seq_len=None,
            )
        except TypeError:
            representation = build_chart_representation(chart)
        grid, chart_grid = self._split_representation(representation)
        if grid is None or chart_grid is None:
            raise RuntimeError(
                f"build_chart_representation returned an unexpected value for {entry.rel_path!r}"
            )
        grid_arrays = self._grid_arrays(grid)
        n_steps = int(grid_arrays["times_ms"].shape[0])
        states = np.asarray(getattr(chart_grid, "states"))
        kin = np.asarray(getattr(chart_grid, "kin"))
        if states.shape[0] != n_steps or kin.shape[0] != n_steps:
            n_steps = min(n_steps, states.shape[0], kin.shape[0])
            n_steps = max(1, n_steps)
            grid_arrays = self._truncate_arrays(grid_arrays, n_steps)
            states = states[:n_steps]
            kin = kin[:n_steps]
        chart_arrays = {
            "states": states.astype(np.int8, copy=False),
            "kin": _finite_array(kin).astype(np.float32, copy=False),
        }
        grid_arrays = {
            key: _finite_array(value) if np.issubdtype(np.asarray(value).dtype, np.floating) else np.asarray(value)
            for key, value in grid_arrays.items()
        }
        audio_arrays, audio_missing, audio_path = self._extract_audio(entry, chart, grid)
        n_bars = int(np.max(grid_arrays["bar_index"])) + 1 if n_steps else 0
        meta: dict[str, Any] = {
            "version": CACHE_VERSION,
            "fingerprint": fingerprint,
            "rel_path": entry.rel_path,
            "chart_path": str(entry.path) if entry.path is not None else None,
            "n_steps": int(n_steps),
            "n_bars": int(n_bars),
            "audio_filename": getattr(chart, "audio_filename", None),
            "audio_path": str(audio_path) if audio_path is not None else None,
            "audio_missing": bool(audio_missing),
            "audio_present": audio_arrays is not None,
            "cache_audio": bool(self.cache_audio),
            "grid_start_ms": float(getattr(grid, "start_ms", 0.0)),
            "grid_end_ms": float(getattr(grid, "end_ms", 0.0)),
        }
        if audio_path is not None:
            try:
                stat = audio_path.stat()
                meta["audio_mtime_ns"] = int(stat.st_mtime_ns)
                meta["audio_size"] = int(stat.st_size)
            except OSError as exc:
                # The audio disappeared between resolution and stat: keep the
                # cache entry without freshness metadata (it will be revalidated
                # on the next load) and record the reason for debugging.
                meta["audio_mtime_ns"] = None
                meta["audio_size"] = None
                self._warn_once(
                    f"audio_stat:{audio_path}",
                    f"could not stat audio file {audio_path}: {exc!r}; "
                    "feature cache will be revalidated against the file on next load",
                )
        for key in _CHART_IDENTITY_KEYS:
            value = getattr(chart, key, None) if key != "audio_filename" else None
            if value is not None:
                meta[key] = _json_safe(value)
        if audio_arrays is None:
            audio_arrays = self._silent_audio(n_steps)
        return {
            "meta": meta,
            "grid_arrays": grid_arrays,
            "chart_arrays": chart_arrays,
            "audio_arrays": audio_arrays,
        }

    @staticmethod
    def _split_representation(representation: Any) -> tuple[Any, Any]:
        if isinstance(representation, tuple) and len(representation) == 2:
            return representation[0], representation[1]
        grid = getattr(representation, "grid", None)
        if grid is not None:
            return grid, representation
        raise RuntimeError(
            "build_chart_representation must return (BeatGrid, ChartGrid)"
        )

    def _grid_arrays(self, grid: Any) -> dict[str, np.ndarray]:
        mapping = {
            "times_ms": np.float64,
            "delta_ms": np.float64,
            "beat_len_ms": np.float32,
            "bpm": np.float32,
            "sv": np.float32,
            "effective_velocity": np.float32,
            "beat_pos": np.float64,
            "bar_index": np.int64,
            "bar_phase": np.float32,
            "phase_id": np.int64,
            "phase_sin": np.float32,
            "phase_cos": np.float32,
            "subdivision_index": np.int64,
        }
        arrays: dict[str, np.ndarray] = {}
        for key, dtype in mapping.items():
            value = getattr(grid, key, None)
            if value is None:
                raise RuntimeError(
                    f"BeatGrid is missing required array {key!r}; "
                    "data/osu_parser.py does not match CONTRACTS.md section 1"
                )
            arrays[key] = np.asarray(value).reshape(-1).astype(dtype, copy=False)
        lengths = {key: int(value.shape[0]) for key, value in arrays.items()}
        base_length = lengths["times_ms"]
        for key, length in lengths.items():
            if length != base_length:
                raise RuntimeError(
                    f"BeatGrid arrays have inconsistent lengths: {key}={length} vs "
                    f"times_ms={base_length}"
                )
        if base_length == 0:
            raise RuntimeError("build_chart_representation produced an empty BeatGrid")
        arrays["start_ms"] = np.asarray([float(getattr(grid, "start_ms", 0.0))])
        arrays["end_ms"] = np.asarray([float(getattr(grid, "end_ms", 0.0))])
        return arrays

    @staticmethod
    def _truncate_arrays(arrays: Mapping[str, np.ndarray], length: int) -> dict[str, np.ndarray]:
        truncated: dict[str, np.ndarray] = {}
        for key, value in arrays.items():
            arr = np.asarray(value)
            if arr.ndim >= 1 and arr.shape[0] > length:
                truncated[key] = arr[:length]
            else:
                truncated[key] = arr
        return truncated

    def _grid_from_payload(self, payload: Mapping[str, Any]) -> BeatGrid:
        cached = payload.get("_grid_obj") if isinstance(payload, dict) else None
        if cached is not None:
            return cached
        arrays = payload["grid_arrays"]
        grid_kwargs = {
            "times_ms": np.asarray(arrays["times_ms"], dtype=np.float64),
            "delta_ms": np.asarray(arrays["delta_ms"], dtype=np.float64),
            "beat_len_ms": np.asarray(arrays["beat_len_ms"], dtype=np.float32),
            "bpm": np.asarray(arrays["bpm"], dtype=np.float32),
            "sv": np.asarray(arrays["sv"], dtype=np.float32),
            "effective_velocity": np.asarray(arrays["effective_velocity"], dtype=np.float32),
            "beat_pos": np.asarray(arrays["beat_pos"], dtype=np.float64),
            "bar_index": np.asarray(arrays["bar_index"], dtype=np.int64),
            "bar_phase": np.asarray(arrays["bar_phase"], dtype=np.float32),
            "phase_id": np.asarray(arrays["phase_id"], dtype=np.int64),
            "phase_sin": np.asarray(arrays["phase_sin"], dtype=np.float32),
            "phase_cos": np.asarray(arrays["phase_cos"], dtype=np.float32),
            "subdivision_index": np.asarray(arrays["subdivision_index"], dtype=np.int64),
            "start_ms": float(np.asarray(arrays["start_ms"]).reshape(-1)[0]),
            "end_ms": float(np.asarray(arrays["end_ms"]).reshape(-1)[0]),
        }
        try:
            grid = BeatGrid(**grid_kwargs)
        except TypeError as exc:
            raise RuntimeError(
                "could not reconstruct BeatGrid from the cache; data/osu_parser.py "
                f"field names do not match CONTRACTS.md: {exc!r}. "
                "Delete data.cache_dir and retry."
            ) from exc
        if isinstance(payload, dict):
            payload["_grid_obj"] = grid
        return grid

    # -- cache IO -------------------------------------------------------------
    def _load_cached_payload(
        self, cache_path: Path, fingerprint: str, entry: _ChartEntry,
        allow_legacy_cache: bool = False,
    ) -> dict[str, Any] | None:
        try:
            with np.load(cache_path, allow_pickle=False) as data:
                if "meta" not in data.files:
                    return None
                meta_raw = np.asarray(data["meta"]).reshape(-1)
                if meta_raw.size == 0:
                    return None
                meta = json.loads(str(meta_raw[0]))
                if not isinstance(meta, Mapping):
                    return None
                if meta.get("version") != CACHE_VERSION and not allow_legacy_cache:
                    return None
                if meta.get("fingerprint") != fingerprint and not allow_legacy_cache:
                    return None
                if not allow_legacy_cache and not self._cached_audio_still_valid(meta, entry):
                    return None
                grid_arrays = {
                    key: np.array(data[key]) for key in data.files if key.startswith("g_")
                }
                for required in (
                    "g_times_ms",
                    "g_phase_id",
                    "g_bar_index",
                    "g_delta_ms",
                    "g_beat_pos",
                    "g_beat_len_ms",
                    "g_bpm",
                    "g_sv",
                    "g_effective_velocity",
                    "g_bar_phase",
                    "g_phase_sin",
                    "g_phase_cos",
                    "g_subdivision_index",
                ):
                    if required not in data.files:
                        return None
                grid_arrays = {key[2:]: value for key, value in grid_arrays.items()}
                grid_arrays["start_ms"] = np.asarray([_finite_float(meta.get("grid_start_ms"), 0.0)])
                grid_arrays["end_ms"] = np.asarray([_finite_float(meta.get("grid_end_ms"), 0.0)])
                if "states" not in data.files or "kin" not in data.files:
                    return None
                chart_arrays = {
                    "states": np.array(data["states"]),
                    "kin": np.array(data["kin"], dtype=np.float32),
                }
                n_steps = int(meta.get("n_steps", chart_arrays["states"].shape[0]))
                if n_steps <= 0:
                    return None
                chart_arrays["states"] = chart_arrays["states"][:n_steps]
                chart_arrays["kin"] = chart_arrays["kin"][:n_steps]
                audio_arrays: dict[str, np.ndarray] | None = None
                audio_keys = ("audio", "onset_env", "rms_db", "is_break")
                if all(key in data.files for key in audio_keys):
                    audio_arrays = {
                        "audio": np.array(data["audio"], dtype=np.float32),
                        "onset_env": np.array(data["onset_env"], dtype=np.float32),
                        "rms_db": np.array(data["rms_db"], dtype=np.float32),
                        "is_break": np.array(data["is_break"], dtype=np.float32),
                    }
                meta_dict = dict(meta)
                return {
                    "meta": meta_dict,
                    "grid_arrays": grid_arrays,
                    "chart_arrays": chart_arrays,
                    "audio_arrays": audio_arrays,
                }
        except Exception as exc:
            self._warn_once(
                f"cache_invalid:{cache_path}",
                f"failed to load feature cache {cache_path}: {exc!r}; rebuilding",
            )
            return None

    def _cached_audio_still_valid(self, meta: Mapping[str, Any], entry: _ChartEntry) -> bool:
        recorded_path = meta.get("audio_path")
        recorded_missing = bool(meta.get("audio_missing", True))
        try:
            current = self._find_audio_path(
                entry,
                audio_filename=meta.get("audio_filename"),
                chart_path=meta.get("chart_path"),
            )
        except Exception:
            current = None
        if recorded_path is None:
            return current is None
        if current is None:
            return False
        try:
            if str(current) != str(recorded_path):
                return False
            stat = current.stat()
        except OSError:
            return False
        recorded_mtime = meta.get("audio_mtime_ns")
        recorded_size = meta.get("audio_size")
        if recorded_mtime is not None and int(recorded_mtime) != int(stat.st_mtime_ns):
            return False
        if recorded_size is not None and int(recorded_size) != int(stat.st_size):
            return False
        if recorded_missing:
            return False
        return True

    def _save_cached_payload(self, cache_path: Path, payload: Mapping[str, Any]) -> None:
        if cache_path is None:
            return
        tmp_path = cache_path.with_suffix(
            f".{os.getpid()}.{_sha1_text(str(os.getpid()) + cache_path.name)[:8]}.tmp.npz"
        )
        arrays: dict[str, np.ndarray] = {
            "meta": np.asarray(
                json.dumps(payload["meta"], ensure_ascii=False, allow_nan=False)
            )
        }
        for key, value in payload["grid_arrays"].items():
            if key in ("start_ms", "end_ms"):
                continue
            arrays["g_" + key] = np.asarray(value)
        arrays["states"] = np.asarray(payload["chart_arrays"]["states"])
        arrays["kin"] = np.asarray(payload["chart_arrays"]["kin"])
        audio_arrays = payload.get("audio_arrays")
        if self.cache_audio and isinstance(audio_arrays, Mapping):
            for key in ("audio", "onset_env", "rms_db", "is_break"):
                value = audio_arrays.get(key)
                if value is not None:
                    arrays[key] = np.asarray(value)
        try:
            cache_path.parent.mkdir(parents=True, exist_ok=True)
            np.savez_compressed(tmp_path, **arrays)
            os.replace(tmp_path, cache_path)
        except Exception as exc:
            self._warn_once(
                f"cache_write:{cache_path}",
                f"could not write feature cache {cache_path}: {exc!r}",
            )
            try:
                if tmp_path.exists():
                    tmp_path.unlink()
            except OSError as cleanup_error:
                self._warn_once(
                    f"cache_cleanup:{cache_path}",
                    f"could not remove temporary cache file {tmp_path}: {cleanup_error!r}",
                )

    @classmethod
    def clear_cache(cls, config: Mapping[str, Any] | str | os.PathLike) -> int:
        """Delete all cached npz feature files. Returns the number removed."""

        config_map = _ensure_config_mapping(config)
        data_cfg = _data_config(config_map)
        cache_dir = _resolve_data_path(data_cfg.get("cache_dir"))
        if cache_dir is None or not cache_dir.is_dir():
            return 0
        removed = 0
        for path in cache_dir.glob("*.npz"):
            try:
                path.unlink()
                removed += 1
            except OSError:
                continue
        return removed

    # -- audio extraction -----------------------------------------------------
    def _silent_audio(self, length: int) -> dict[str, np.ndarray]:
        return {
            "audio": np.zeros((max(1, length), self.audio_dim), dtype=np.float32),
            "onset_env": np.zeros((max(1, length),), dtype=np.float32),
            "rms_db": np.full((max(1, length),), -80.0, dtype=np.float32),
            "is_break": np.zeros((max(1, length),), dtype=np.float32),
        }

    def _extract_audio(
        self, entry: _ChartEntry, chart: OsuManiaChart, grid: BeatGrid
    ) -> tuple[dict[str, np.ndarray] | None, bool, Path | None]:
        n_steps = int(np.asarray(getattr(grid, "times_ms")).reshape(-1).shape[0])
        audio_filename = getattr(chart, "audio_filename", None)
        audio_path = self._find_audio_path(entry, audio_filename)
        if audio_path is None:
            if self.strict_audio:
                raise RuntimeError(
                    f"strict_audio is enabled but no audio file was found for chart "
                    f"{entry.rel_path!r} (audio_filename={audio_filename!r}; "
                    f"audio_dir={self.audio_dir})"
                )
            self._warn_once(
                f"audio_missing:{entry.rel_path}",
                f"no audio file found for chart {entry.rel_path!r}; using deterministic zero audio",
            )
            return None, True, None
        try:
            bundle = extract_audio_features(
                str(audio_path),
                grid,
                config=self._audio_feature_config(),
                device=self.audio_device,
            )
            arrays = self._bundle_to_arrays(bundle, n_steps)
            return arrays, False, audio_path
        except Exception as exc:
            if self.strict_audio:
                raise RuntimeError(
                    f"strict_audio is enabled and audio feature extraction failed for "
                    f"{audio_path}: {exc!r}"
                ) from exc
            self._warn_once(
                f"audio_invalid:{audio_path}",
                f"audio feature extraction failed for {audio_path}: {exc!r}; using zero audio",
            )
            return None, True, audio_path

    def _extract_audio_for_payload(
        self, entry: _ChartEntry, payload: dict[str, Any]
    ) -> dict[str, np.ndarray]:
        n_steps = int(payload["meta"].get("n_steps", 1))
        try:
            chart = self._load_chart(entry)
            grid = self._grid_from_payload(payload)
            audio_arrays, audio_missing, audio_path = self._extract_audio(entry, chart, grid)
            if audio_arrays is not None:
                return audio_arrays
            return self._silent_audio(n_steps)
        except Exception as exc:
            if self.strict_audio:
                raise
            self._warn_once(
                f"audio_payload:{entry.rel_path}",
                f"could not extract audio for {entry.rel_path!r}: {exc!r}; using zero audio",
            )
            return self._silent_audio(n_steps)

    def _bundle_to_arrays(self, bundle: Any, n_steps: int) -> dict[str, np.ndarray]:
        audio = getattr(bundle, "audio", None)
        if audio is None:
            perc = getattr(bundle, "perc", None)
            harm = getattr(bundle, "harm", None)
            if perc is not None and harm is not None:
                audio = np.concatenate(
                    [np.asarray(perc), np.asarray(harm)], axis=-1
                )
            else:
                audio = np.zeros((n_steps, self.audio_dim), dtype=np.float32)
        audio = _fit_width(_fit_length(_finite_array(np.asarray(audio)), n_steps), self.audio_dim)
        onset_env = _fit_length(
            _finite_array(np.asarray(getattr(bundle, "onset_env", np.zeros(n_steps)))), n_steps
        )
        rms_db = _fit_length(
            _finite_array(np.asarray(getattr(bundle, "rms_db", np.full(n_steps, -80.0)))),
            n_steps,
            fill=-80.0,
        )
        is_break = _fit_length(
            np.asarray(getattr(bundle, "is_break", np.zeros(n_steps, dtype=bool))).astype(
                np.float32
            ),
            n_steps,
        )
        return {
            "audio": np.ascontiguousarray(audio, dtype=np.float32),
            "onset_env": np.ascontiguousarray(onset_env, dtype=np.float32),
            "rms_db": np.ascontiguousarray(rms_db, dtype=np.float32),
            "is_break": np.ascontiguousarray(is_break, dtype=np.float32),
        }

    # -- cropping -------------------------------------------------------------
    def _rng_for(self, index: int, tag: str) -> np.random.Generator:
        offset = 1 if tag == "crop" else 2
        return np.random.default_rng(
            (int(self.seed), int(self._epoch), int(index), int(offset))
        )

    def _crop_window(self, total_length: int, index: int) -> tuple[int, int]:
        max_length = self.max_seq_len
        mode = self.crop_mode
        if (
            max_length is None
            or int(max_length) <= 0
            or mode in ("none", "full", "off")
            or total_length <= int(max_length)
        ):
            return 0, int(total_length)
        max_length = int(max_length)
        limit = int(total_length) - max_length
        if mode == "center" or (self.split != "train" and self.eval_center_crop):
            start = limit // 2
        elif mode == "random":
            rng = self._rng_for(index, "crop")
            start = int(rng.integers(0, limit + 1))
        else:
            start = 0
        return int(start), int(start + max_length)

    # -- paired negatives -----------------------------------------------------
    def _negative_align_tolerance(self, grid: BeatGrid) -> float:
        times = np.asarray(getattr(grid, "times_ms")).reshape(-1)
        if times.size < 2:
            return 50.0
        deltas = np.diff(times)
        deltas = deltas[np.isfinite(deltas) & (deltas > 0)]
        median = float(np.median(deltas)) if deltas.size else 10.0
        return max(10.0, self.negative_align_tolerance_steps * median)

    def _make_negative_from_arrays(
        self,
        entry: _ChartEntry,
        payload: Mapping[str, Any],
        window: slice,
        index: int,
        onset_env: np.ndarray,
    ) -> dict[str, Any]:
        """Generate a lightweight negative directly from cached chart arrays.

        This is used in cache-only mode where the original .osu file is not
        available.  It perturbs the cached grid instead of re-parsing the chart.
        """
        chart_arrays = payload["chart_arrays"]
        states = np.asarray(chart_arrays["states"])[window].copy().astype(np.int64)
        kin = _finite_array(np.asarray(chart_arrays["kin"])[window]).astype(np.float32)
        if states.ndim != 2 or states.shape[0] == 0:
            raise ValueError("cached chart window is empty")
        rng = self._rng_for(index, "negative_arrays")
        corruptions: list[dict[str, Any]] = []

        active = states > 0
        if active.any() and states.shape[0] > 4:
            shift = int(rng.choice([-3, -2, -1, 1, 2, 3]))
            shifted_states = np.zeros_like(states)
            shifted_kin = np.zeros_like(kin)
            if shift > 0:
                shifted_states[shift:] = states[:-shift]
                shifted_kin[shift:] = kin[:-shift]
            else:
                shifted_states[:shift] = states[-shift:]
                shifted_kin[:shift] = kin[-shift:]
            states, kin = shifted_states, shifted_kin
            corruptions.append({"type": "time_shift", "steps": shift})

        if rng.random() < 0.6 and states.shape[1] > 1:
            perm = rng.permutation(states.shape[1])
            states = states[:, perm]
            corruptions.append({"type": "lane_swap", "permutation": [int(v) for v in perm]})

        if rng.random() < 0.6:
            mask = active & (rng.random(states.shape) < 0.18)
            states[mask] = 0
            corruptions.append({"type": "note_dropout"})

        if rng.random() < 0.5 and states.size:
            empty = np.argwhere(states == 0)
            if empty.size:
                row, col = empty[int(rng.integers(0, len(empty)))]
                states[int(row), int(col)] = 1
                corruptions.append({"type": "spurious_note"})

        if not corruptions:
            states = np.roll(states, 1, axis=0)
            kin = np.roll(kin, 1, axis=0)
            corruptions.append({"type": "time_roll", "steps": 1})

        return {
            "neg_states": np.ascontiguousarray(states),
            "neg_kin": np.ascontiguousarray(kin),
            "neg_onset_env": np.ascontiguousarray(np.asarray(onset_env, dtype=np.float32)),
            "negative_corruptions": corruptions,
        }

    def _make_negative(
        self,
        entry: _ChartEntry,
        payload: Mapping[str, Any],
        window: slice,
        bar_offset: int,
        n_bars: int,
        index: int,
        onset_env: np.ndarray,
    ) -> dict[str, Any]:
        item: dict[str, Any] = {}
        try:
            chart = self._load_chart(entry)
            grid = self._grid_from_payload(payload)
            audio_arrays = payload.get("audio_arrays") or {}
            audio_context: dict[str, np.ndarray] = {}
            for key in ("onset_env", "rms_db", "is_break"):
                value = audio_arrays.get(key)
                if value is not None:
                    audio_context[key] = np.asarray(value)
            rng = self._rng_for(index, "negative")
            result = self.negative_generator.generate(
                chart,
                rng=rng,
                forced_types=self.negative_types,
                audio_context=audio_context if audio_context else None,
                grid=grid,
            )
            tolerance = self._negative_align_tolerance(grid)
            corrupted_grid = align_chart_to_grid(
                result.chart,
                grid,
                tolerance_ms=tolerance,
                compute_kinematics=True,
            )
            neg_states = self._extract_chart_grid_array(corrupted_grid, "states")
            neg_kin = self._extract_chart_grid_array(corrupted_grid, "kin")
            total_steps = int(np.asarray(grid.times_ms).reshape(-1).shape[0])
            neg_states = _fit_length(np.asarray(neg_states), total_steps)
            neg_kin = _fit_length(
                _fit_width(np.asarray(neg_kin), 24), total_steps
            )
            item["neg_states"] = np.ascontiguousarray(
                neg_states[window].astype(np.int64, copy=False)
            )
            item["neg_kin"] = np.ascontiguousarray(
                _finite_array(neg_kin[window]).astype(np.float32, copy=False)
            )
            item["neg_onset_env"] = np.ascontiguousarray(
                np.asarray(onset_env, dtype=np.float32)
            )
            item["negative_corruptions"] = [
                _record_to_dict(record) for record in result.corruptions
            ]
        except Exception as exc:
            if self.strict_metadata:
                raise
            if bool(self.data_config.get("cache_only", False)):
                return self._make_negative_from_arrays(entry, payload, window, index, onset_env)
            self._warn_once(
                f"negative_failed:{entry.rel_path}",
                f"paired negative generation failed for {entry.rel_path!r}: {exc!r}; "
                "falling back to the positive chart as its own negative",
            )
            item["neg_states"] = item.get("neg_states", None)
            item["neg_states"] = np.ascontiguousarray(
                np.asarray(payload["chart_arrays"]["states"])[window].astype(np.int64, copy=False)
            )
            item["neg_kin"] = np.ascontiguousarray(
                _finite_array(np.asarray(payload["chart_arrays"]["kin"])[window]).astype(
                    np.float32, copy=False
                )
            )
            item["neg_onset_env"] = np.ascontiguousarray(np.asarray(onset_env, dtype=np.float32))
            item["negative_corruptions"] = []
        return item

    @staticmethod
    def _extract_chart_grid_array(chart_grid: Any, key: str) -> np.ndarray:
        value = getattr(chart_grid, key, None)
        if value is None:
            raise RuntimeError(
                f"align_chart_to_grid result is missing {key!r}; expected a ChartGrid"
            )
        return np.asarray(value)

    # -- warning helpers ------------------------------------------------------
    def _warn_once(self, key: str, message: str) -> None:
        if key in self._warned:
            return
        self._warned.add(key)
        warnings.warn(message, RuntimeWarning, stacklevel=2)


# ---------------------------------------------------------------------------
# Negative corruption record -> plain dict
# ---------------------------------------------------------------------------


def _record_to_dict(record: Any) -> dict[str, Any]:
    return {
        "kind": str(getattr(record, "kind", "")),
        "bar_index": int(getattr(record, "bar_index", 0)),
        "time_ms": float(getattr(record, "time_ms", 0.0)),
        "column": (
            None if getattr(record, "column", None) is None else int(getattr(record, "column"))
        ),
        "severity": float(getattr(record, "severity", 0.0)),
        "dimension": str(getattr(record, "dimension", "")),
        "critique": str(getattr(record, "critique", "")),
    }


# ---------------------------------------------------------------------------
# Dynamic collate
# ---------------------------------------------------------------------------

_TIME_KEYS_2D = (
    ("audio_features", np.float32),
    ("states", np.int64),
    ("kin", np.float32),
)
_TIME_KEYS_1D = (
    ("phase_id", np.int64),
    ("phase_sin", np.float32),
    ("phase_cos", np.float32),
    ("delta_ms", np.float32),
    ("ms", np.float32),
    ("bpm", np.float32),
    ("sv", np.float32),
    ("effective_velocity", np.float32),
    ("bar_index", np.int64),
    ("onset_env", np.float32),
    ("rms_db", np.float32),
    ("is_break", np.float32),
)
_NEG_TIME_KEYS_2D = (
    ("neg_states", np.int64),
    ("neg_kin", np.float32),
)


def _pad_time_2d(values: list[np.ndarray], total_length: int, dtype: np.dtype) -> np.ndarray:
    rows = len(values)
    tail = tuple(np.asarray(values[0]).shape[1:])
    output = np.zeros((rows, total_length, *tail), dtype=dtype)
    for index, value in enumerate(values):
        array = np.asarray(value, dtype=dtype)
        take = min(array.shape[0], total_length)
        output[index, :take] = array[:take]
    return output


def _pad_time_1d(values: list[np.ndarray], total_length: int, dtype: np.dtype) -> np.ndarray:
    rows = len(values)
    output = np.zeros((rows, total_length), dtype=dtype)
    for index, value in enumerate(values):
        array = np.asarray(value, dtype=dtype).reshape(-1)
        take = min(array.shape[0], total_length)
        output[index, :take] = array[:take]
    return output


def dynamic_collate(
    batch: list[dict[str, Any]],
) -> dict[str, torch.Tensor | list]:
    """Pad variable-length items into the exact batched keys of CONTRACTS.md section 4."""

    if not isinstance(batch, (list, tuple)) or len(batch) == 0:
        raise ValueError("dynamic_collate received an empty batch")
    items = list(batch)
    batch_size = len(items)

    lengths: list[int] = []
    for item in items:
        length = item.get("length")
        if length is None:
            length = int(np.asarray(item["states"]).shape[0])
        lengths.append(int(length))
    total_length = max(1, max(lengths))

    output: dict[str, Any] = {}
    for key, dtype in _TIME_KEYS_2D:
        values = [np.asarray(item[key]) for item in items]
        output[key] = torch.from_numpy(_pad_time_2d(values, total_length, np.dtype(dtype)))
    for key, dtype in _TIME_KEYS_1D:
        values = [np.asarray(item[key]) for item in items]
        output[key] = torch.from_numpy(_pad_time_1d(values, total_length, np.dtype(dtype)))

    attention_mask = np.zeros((batch_size, total_length), dtype=bool)
    for index, length in enumerate(lengths):
        attention_mask[index, : max(0, min(length, total_length))] = True
    output["attention_mask"] = torch.from_numpy(attention_mask)
    output["lengths"] = torch.tensor(lengths, dtype=torch.long)

    n_bars_list: list[int] = []
    for item in items:
        n_bars = item.get("n_bars")
        if n_bars is None:
            bar_index = np.asarray(item["bar_index"]).reshape(-1)
            n_bars = int(bar_index[-1]) + 1 if bar_index.size else 1
        n_bars_list.append(int(n_bars))
    max_bars = max(1, max(n_bars_list))
    bar_mask = np.zeros((batch_size, max_bars), dtype=bool)
    anomaly_labels = np.zeros((batch_size, max_bars), dtype=np.float32)
    for index, item in enumerate(items):
        n_bars = min(n_bars_list[index], max_bars)
        bar_mask[index, :n_bars] = True
        if "anomaly_labels" in item:
            value = np.asarray(item["anomaly_labels"], dtype=np.float32).reshape(-1)
            take = min(n_bars, value.size)
            anomaly_labels[index, :take] = value[:take]
    output["n_bars"] = torch.tensor(n_bars_list, dtype=torch.long)
    output["bar_mask"] = torch.from_numpy(bar_mask)

    for key, dtype in _NEG_TIME_KEYS_2D:
        values = []
        for item in items:
            value = item.get(key)
            if value is None:
                tail = (4,) if key == "neg_states" else (24,)
                values.append(np.zeros((total_length, *tail), dtype=dtype))
            else:
                values.append(np.asarray(value))
        output[key] = torch.from_numpy(_pad_time_2d(values, total_length, np.dtype(dtype)))

    neg_onset_values: list[np.ndarray] = []
    for item in items:
        value = item.get("neg_onset_env")
        if value is None:
            value = np.zeros((total_length,), dtype=np.float32)
        neg_onset_values.append(np.asarray(value))
    output["neg_onset_env"] = torch.from_numpy(
        _pad_time_1d(neg_onset_values, total_length, np.dtype(np.float32))
    )

    score_targets = np.full(
        (batch_size, 5), 5.0, dtype=np.float32
    )
    for index, item in enumerate(items):
        if "score_targets" not in item:
            continue
        value = np.asarray(item["score_targets"], dtype=np.float32).reshape(-1)
        take = min(5, value.size)
        score_targets[index, :take] = value[:take]
    output["score_targets"] = torch.from_numpy(score_targets)
    output["anomaly_labels"] = torch.from_numpy(anomaly_labels)

    lengths_critique: list[int] = []
    for item in items:
        value = item.get("critique_input_ids")
        lengths_critique.append(0 if value is None else int(np.asarray(value).shape[0]))
    max_critique = max(lengths_critique) if lengths_critique else 0
    critique_ids = np.zeros((batch_size, max_critique), dtype=np.int64)
    critique_labels = np.full((batch_size, max_critique), -100, dtype=np.int64)
    critique_mask = np.zeros((batch_size, max_critique), dtype=bool)
    for index, item in enumerate(items):
        ids = item.get("critique_input_ids")
        if ids is None:
            continue
        ids_array = np.asarray(ids, dtype=np.int64).reshape(-1)[:max_critique]
        if ids_array.size == 0:
            continue
        take = ids_array.size
        critique_ids[index, :take] = ids_array
        labels = item.get("critique_labels")
        labels_array = (
            np.asarray(labels, dtype=np.int64).reshape(-1)[:take]
            if labels is not None
            else ids_array.copy()
        )
        critique_labels[index, : labels_array.size] = labels_array
        mask = item.get("critique_attention_mask")
        mask_array = (
            np.asarray(mask).astype(bool).reshape(-1)[:take]
            if mask is not None
            else np.ones(take, dtype=bool)
        )
        critique_mask[index, : mask_array.size] = mask_array
    output["critique_input_ids"] = torch.from_numpy(critique_ids)
    output["critique_labels"] = torch.from_numpy(critique_labels)
    output["critique_attention_mask"] = torch.from_numpy(critique_mask)

    metadata: list[Any] = []
    for item in items:
        metadata.append(item.get("metadata", {}))
    output["metadata"] = metadata
    output["audio_missing"] = torch.tensor([
        bool(item.get("audio_missing", m.get("audio_missing", False) if isinstance(m, Mapping) else False))
        for item, m in zip(items, metadata)
    ], dtype=torch.bool)
    return output


# ---------------------------------------------------------------------------
# DataLoader factory
# ---------------------------------------------------------------------------


def build_dataloader(
    config: Mapping[str, Any] | str | os.PathLike,
    split: str = "train",
    stage: int = 1,
    batch_size: int | None = None,
    shuffle: bool | None = None,
    num_workers: int | None = None,
    paired_negatives: bool | None = None,
    tokenizer: Any = None,
) -> DataLoader:
    """Build a DataLoader with the dynamic-padding collate for a given split/stage."""

    config_map = _ensure_config_mapping(config)
    data_cfg = _data_config(config_map)
    training_cfg = config_map.get("training") if isinstance(config_map.get("training"), Mapping) else {}
    dataset_cfg = data_cfg.get("dataset") if isinstance(data_cfg.get("dataset"), Mapping) else {}

    resolved_split = _normalise_split_name(split)
    dataset = OsuManiaDataset(
        config_map,
        split=resolved_split,
        stage=stage,
        paired_negatives=paired_negatives,
        tokenizer=tokenizer,
    )

    if batch_size is None:
        if resolved_split == "train":
            batch_size = int(training_cfg.get("batch_size", 1) or 1)
        else:
            batch_size = int(
                training_cfg.get("eval_batch_size", training_cfg.get("batch_size", 1)) or 1
            )
    batch_size = max(1, int(batch_size))
    if shuffle is None:
        shuffle = resolved_split == "train"
    if num_workers is None:
        num_workers = int(
            training_cfg.get(
                "num_workers", dataset_cfg.get("num_workers", data_cfg.get("audio_workers", 0))
            )
            or 0
        )
    num_workers = max(0, int(num_workers))
    kwargs: dict[str, Any] = {
        "batch_size": batch_size,
        "shuffle": bool(shuffle),
        "num_workers": num_workers,
        "collate_fn": dynamic_collate,
        "drop_last": False,
        "pin_memory": bool(torch.cuda.is_available()),
    }
    if num_workers > 0:
        kwargs["persistent_workers"] = bool(
            training_cfg.get("persistent_workers", dataset_cfg.get("persistent_workers", True))
        )
        prefetch = int(
            training_cfg.get("prefetch_factor", dataset_cfg.get("prefetch_factor", 2)) or 2
        )
        kwargs["prefetch_factor"] = max(1, prefetch)
    return DataLoader(dataset, **kwargs)
