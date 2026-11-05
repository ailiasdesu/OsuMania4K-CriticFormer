"""Hard-negative chart generation for OsuMania4K-CriticFormer (CONTRACTS.md section 3).

The generator takes an OsuManiaChart of a good (human mapped) beatmap and injects
one or more musically / kinematically plausible defects.  Every injected defect is
summarised by a CorruptionRecord whose critique field is a Chinese, timestamped,
Markdown style sentence of the form "[mm:ss:mmm | Dimension] ...".  The corrupted
chart is returned as a clone; the input chart is never mutated.

Five corruption families are implemented:

accent_inversion
    Notes sitting on strong metrical positions (1/1, 1/2, 1/4 beat) are shifted
    onto weak subdivisions (1/16, 1/12, 1/8 beat) and a weak-beat note is moved
    into the vacated strong slot.  The accent hierarchy of the pattern is inverted
    while note density stays roughly constant.

kinematic_disruption
    Two consecutive notes are forced into the same column and squeezed below the
    jack threshold, injecting a mechanical same-hand jack / broken hand flow.

ln_release_collision
    The first note after a long-note (LN) tail in the same column is moved into a
    musically illegal 15-35 ms release / press collision window, i.e. the player
    would have to release and press the same key almost simultaneously.  Charts
    without LNs get a synthetic LN fabricated first (falls back gracefully).

silence_overmapping
    Extra notes are inserted into a musically quiet / break section (detected from
    aligned audio context when available, otherwise from an empty or low-density
    bar), i.e. mapping notes where the song has (almost) no sound.

off_snap_drift
    A 2-4 bar window is progressively shifted off the 1/48 metronome grid by 1-2
    grid steps, simulating unsnapped / drifting note placement.

The class supports forced_types for deterministic unit tests, an optional
aligned audio context (onset_env / rms_db / is_break) and an optional precomputed
BeatGrid.  Without audio context the algorithms fall back to waveform-free
timing heuristics.
"""

from __future__ import annotations

import copy
import math
import warnings
from dataclasses import dataclass, field, replace
from typing import Any, Mapping, Sequence

import numpy as np

from data.osu_parser import BeatGrid, HitObject, OsuManiaChart

__all__ = [
    "BEATS_PER_BAR",
    "CORRUPTION_KINDS",
    "DIMENSIONS",
    "GRID_SUBDIVISION",
    "KIND_DIMENSIONS",
    "NUM_COLUMNS",
    "CorruptionRecord",
    "CorruptionResult",
    "HardNegativeChartGenerator",
    "format_critique_timestamp",
]

# ---------------------------------------------------------------------------
# Global constants (mirror CONTRACTS.md section 0)
# ---------------------------------------------------------------------------
GRID_SUBDIVISION = 48
BEATS_PER_BAR = 4
NUM_COLUMNS = 4

CORRUPTION_KINDS = (
    "accent_inversion",
    "kinematic_disruption",
    "ln_release_collision",
    "silence_overmapping",
    "off_snap_drift",
)

DIMENSIONS = (
    "Rhythmic_Fidelity",
    "Structural_Expressiveness",
    "Playability_Flow",
    "Creativity_Gimmick",
    "Rankability",
)

KIND_DIMENSIONS = {
    "accent_inversion": "Rhythmic_Fidelity",
    "kinematic_disruption": "Playability_Flow",
    "ln_release_collision": "Playability_Flow",
    "silence_overmapping": "Structural_Expressiveness",
    "off_snap_drift": "Rhythmic_Fidelity",
}

#: phase ids considered metrically strong (1/1 beat and 1/2 beat pulse positions)
_STRONG_PHASES = (0, 1)
#: phase ids considered metrically weak (1/3, 1/4, 1/6, 1/8, 1/12, 1/16, other)
_WEAK_PHASES = (2, 3, 4, 5, 6, 7, 8)

_PHASE_NAMES = {
    0: "1/1 拍（正拍）",
    1: "1/2 拍",
    2: "1/3 拍",
    3: "1/4 拍",
    4: "1/6 拍",
    5: "1/8 拍",
    6: "1/12 拍",
    7: "1/16 拍",
    8: "非标准分拍",
}

_DEFAULT_CONFIG: dict[str, Any] = {
    "enabled": True,
    "seed": 42,
    "max_corruptions": 2,
    "p_accent_inversion": 0.20,
    "p_kinematic_disruption": 0.20,
    "p_ln_release_collision": 0.20,
    "p_silence_overmapping": 0.20,
    "p_off_snap_drift": 0.20,
    "jack_threshold_ms": 75.0,
    "ln_collision_min_ms": 15.0,
    "ln_collision_max_ms": 35.0,
    "off_snap_steps": (1, 2),
    "silence_insert_density": 8,
    "max_records_per_kind": 3,
}

# ---------------------------------------------------------------------------
# Result containers (CONTRACTS.md section 3)
# ---------------------------------------------------------------------------


@dataclass
class CorruptionRecord:
    """A single injected chart defect with a timestamped Chinese critique."""

    kind: str
    bar_index: int
    time_ms: float
    column: int | None
    severity: float
    dimension: str
    critique: str


@dataclass
class CorruptionResult:
    """Result of one hard-negative generation pass."""

    chart: OsuManiaChart
    corruptions: list[CorruptionRecord] = field(default_factory=list)
    critique_text: str = ""
    defect_labels: dict[str, float] = field(default_factory=dict)

    @property
    def num_corruptions(self) -> int:
        return len(self.corruptions)

    @property
    def kinds(self) -> list[str]:
        seen: list[str] = []
        for record in self.corruptions:
            if record.kind not in seen:
                seen.append(record.kind)
        return seen


# ---------------------------------------------------------------------------
# Small helpers
# ---------------------------------------------------------------------------


def format_critique_timestamp(time_ms: float) -> str:
    """Format an absolute millisecond timestamp as mm:ss:mmm."""

    try:
        ms = float(time_ms)
    except (TypeError, ValueError):
        ms = 0.0
    if not math.isfinite(ms):
        ms = 0.0
    ms_int = int(round(max(0.0, ms)))
    minutes, remainder = divmod(ms_int, 60_000)
    seconds, millis = divmod(remainder, 1000)
    return f"{minutes:02d}:{seconds:02d}:{millis:03d}"


def _clamp(value: float, low: float, high: float) -> float:
    return float(min(high, max(low, value)))


def _safe_bar(bar: Any) -> int:
    try:
        value = int(bar)
    except (TypeError, ValueError):
        return 0
    return max(0, value)


def _phase_id_from_step(step_in_beat: int) -> int:
    """Map a 1/48 subdivision index inside one beat to the contract phase id."""

    step = int(step_in_beat) % GRID_SUBDIVISION
    if step == 0:
        return 0
    if step == 24:
        return 1
    if step == 16:
        return 2
    if step == 12:
        return 3
    if step == 8:
        return 4
    if step == 6:
        return 5
    if step == 4:
        return 6
    if step == 3:
        return 7
    return 8


def _rng_int(rng: Any, low: int, high: int) -> int:
    """Draw an integer from a numpy Generator or RandomState (high exclusive)."""

    if high <= low:
        return int(low)
    if hasattr(rng, "integers"):
        return int(rng.integers(int(low), int(high)))
    return int(rng.randint(int(low), int(high)))


def _rng_float(rng: Any, low: float = 0.0, high: float = 1.0) -> float:
    return float(rng.uniform(float(low), float(high)))


def _rng_choice(rng: Any, values: Sequence[Any]) -> Any:
    if len(values) == 0:
        raise ValueError("cannot choose from an empty sequence")
    index = _rng_int(rng, 0, len(values))
    return values[index]


def _rng_permutation(rng: Any, size: int) -> list[int]:
    if size <= 0:
        return []
    try:
        return [int(v) for v in np.asarray(rng.permutation(int(size))).reshape(-1).tolist()]
    except Exception:
        order = list(range(size))
        if hasattr(rng, "shuffle"):
            rng.shuffle(order)
        else:
            np.random.default_rng(0).shuffle(order)
        return [int(v) for v in order]


def _hit_is_ln(hit: Any) -> bool:
    end = getattr(hit, "end_time_ms", None)
    if end is None:
        try:
            return bool(getattr(hit, "is_ln", False))
        except Exception:
            return False
    try:
        return float(end) > float(hit.time_ms) + 1e-6
    except (TypeError, ValueError):
        return False


def _hit_end(hit: Any) -> float:
    try:
        time = float(hit.time_ms)
    except (TypeError, ValueError):
        time = 0.0
    end = getattr(hit, "end_time_ms", None)
    if end is None:
        return time
    try:
        end_value = float(end)
    except (TypeError, ValueError):
        return time
    if not math.isfinite(end_value) or end_value <= time:
        return time
    return end_value


def _hit_time(hit: Any) -> float:
    try:
        return float(hit.time_ms)
    except (TypeError, ValueError):
        return 0.0


def _with(hit: Any, **changes: Any) -> Any:
    """Return a shallow copy of a dataclass hit object with some fields changed."""

    try:
        return replace(hit, **changes)
    except Exception:
        clone = copy.copy(hit)
        for key, value in changes.items():
            try:
                setattr(clone, key, value)
            except Exception:
                try:
                    object.__setattr__(clone, key, value)
                except Exception:
                    return hit
        return clone


def _sort_hits(hits: list[Any]) -> None:
    hits.sort(key=lambda h: (_hit_time(h), int(getattr(h, "column", 0))))


def _refresh_chart(chart: OsuManiaChart, hits: list[Any]) -> None:
    """Write the mutated hit object list back to the chart and refresh bounds."""

    _sort_hits(hits)
    chart.hit_objects = hits
    if not hits:
        return
    try:
        last_object = float(max(_hit_end(h) for h in hits))
    except (TypeError, ValueError):
        # Non-numeric timestamps must never happen for a parsed chart; keep the
        # previous bound instead of writing a NaN/Inf into the chart metadata.
        last_object = float(getattr(chart, "last_object_ms", 0.0) or 0.0)
    chart.last_object_ms = last_object


def _clone_chart(chart: OsuManiaChart) -> OsuManiaChart:
    """Deep-copy a chart, defensively verifying that the clone is independent."""

    clone: Any = None
    try:
        clone = chart.clone()
    except Exception:
        clone = None
    if clone is None or clone is chart:
        clone = copy.deepcopy(chart)
    original_hits = list(getattr(chart, "hit_objects", []) or [])
    cloned_hits = getattr(clone, "hit_objects", None)
    independent = cloned_hits is not None
    if independent and original_hits and cloned_hits:
        independent = cloned_hits[0] is not original_hits[0]
    if not independent:
        clone = copy.deepcopy(chart)
    clone.hit_objects = list(getattr(clone, "hit_objects", []) or [])
    return clone


def _conflicts(
    hits: Sequence[Any],
    exclude: set[int],
    column: int,
    time_ms: float,
    tol: float = 4.0,
) -> bool:
    """Return True when placing a note at (column, time_ms) would collide."""

    t = float(time_ms)
    col = int(column)
    for index, hit in enumerate(hits):
        if index in exclude or int(getattr(hit, "column", 0)) != col:
            continue
        ht = _hit_time(hit)
        if abs(ht - t) <= tol:
            return True
        if _hit_is_ln(hit) and ht - tol <= t <= _hit_end(hit) + tol:
            return True
    return False


def _interval_conflicts(
    hits: Sequence[Any],
    exclude: set[int],
    column: int,
    t0: float,
    t1: float,
    tol: float = 4.0,
) -> bool:
    """Return True when a note/interval [t0, t1] would overlap a note in column."""

    low = float(min(t0, t1)) - float(tol)
    high = float(max(t0, t1)) + float(tol)
    col = int(column)
    for index, hit in enumerate(hits):
        if index in exclude or int(getattr(hit, "column", 0)) != col:
            continue
        ht = _hit_time(hit)
        he = _hit_end(hit)
        if he < low or ht > high:
            continue
        return True
    return False


def _next_same_col_index_after(
    hits: Sequence[Any], column: int, after_ms: float, exclude: set[int] | None = None
) -> int | None:
    excluded = exclude or set()
    best_index: int | None = None
    best_time = math.inf
    for index, hit in enumerate(hits):
        if index in excluded or int(getattr(hit, "column", 0)) != int(column):
            continue
        t = _hit_time(hit)
        if t > float(after_ms) + 0.5 and t < best_time:
            best_time = t
            best_index = index
    return best_index


def _next_note_time_in_col(
    hits: Sequence[Any], column: int, after_ms: float, exclude: set[int] | None = None
) -> float | None:
    index = _next_same_col_index_after(hits, column, after_ms, exclude)
    return None if index is None else _hit_time(hits[index])


def _audio_ctx_arrays(audio_context: Mapping[str, Any] | None) -> dict[str, np.ndarray]:
    """Extract aligned 1-D audio context arrays from the optional context dict."""

    if not isinstance(audio_context, Mapping):
        return {}
    result: dict[str, np.ndarray] = {}
    for key in ("onset_env", "rms_db", "is_break"):
        value = audio_context.get(key)
        if value is None:
            continue
        try:
            array = np.asarray(value).reshape(-1)
        except Exception:
            continue
        if array.size == 0:
            continue
        if key == "is_break":
            array = array.astype(np.float64)
        else:
            array = array.astype(np.float64)
        result[key] = array
    return result


# ---------------------------------------------------------------------------
# Tempo / bar helper: works with a BeatGrid or just the timing points
# ---------------------------------------------------------------------------


class _TempoMap:
    """Bar / beat / phase lookup with optional BeatGrid fast path."""

    def __init__(self, chart: OsuManiaChart, grid: BeatGrid | None = None,
                 beats_per_bar: int = BEATS_PER_BAR) -> None:
        self.beats_per_bar = max(1, int(beats_per_bar))
        self.grid: BeatGrid | None = None
        self._gt = np.zeros(0, dtype=np.float64)
        self._gbeat = np.zeros(0, dtype=np.float64)
        self._gbar = np.zeros(0, dtype=np.int64)
        self._gbl = np.zeros(0, dtype=np.float32)
        self._gphase = np.zeros(0, dtype=np.int64)
        self._gsub = np.zeros(0, dtype=np.int64)
        if grid is not None:
            self._try_init_grid(grid)

        self._red_times: list[float] = []
        self._red_len: list[float] = []
        self._red_beats: list[float] = []
        self._red_times_arr = np.zeros(0, dtype=np.float64)
        self._red_len_arr = np.ones(0, dtype=np.float64)
        self._red_beats_arr = np.zeros(0, dtype=np.float64)

        timing_points = list(getattr(chart, "timing_points", []) or [])
        red: list[tuple[float, float]] = []
        for point in timing_points:
            try:
                beat_len = float(getattr(point, "beat_length_ms", 0.0) or 0.0)
                time_ms = float(getattr(point, "time_ms", 0.0) or 0.0)
            except (TypeError, ValueError):
                continue
            inherited = getattr(point, "uninherited", None)
            is_red = bool(inherited) if inherited is not None else beat_len > 0.0
            if not is_red or not math.isfinite(beat_len) or beat_len <= 1e-3:
                continue
            if not math.isfinite(time_ms):
                continue
            if red and abs(time_ms - red[-1][0]) <= 1e-6:
                red[-1] = (time_ms, beat_len)
            else:
                red.append((time_ms, beat_len))
        red.sort(key=lambda item: item[0])

        default_start = float(getattr(chart, "first_offset_ms", 0.0) or 0.0)
        if red:
            self._red_times = [float(item[0]) for item in red]
            self._red_len = [float(item[1]) for item in red]
            beats: list[float] = [0.0]
            for index in range(1, len(red)):
                beats.append(
                    beats[-1]
                    + (self._red_times[index] - self._red_times[index - 1])
                    / max(self._red_len[index - 1], 1e-6)
                )
            self._red_beats = beats
        else:
            start = default_start if math.isfinite(default_start) else 0.0
            try:
                hit_objects = list(getattr(chart, "hit_objects", []) or [])
                if hit_objects:
                    first = min(_hit_time(h) for h in hit_objects)
                    if math.isfinite(first) and first < start:
                        start = first
            except (TypeError, ValueError):
                # Keep the deterministic 500 ms beat fallback anchored at the
                # chart offset when the hit-object list is malformed.
                start = default_start if math.isfinite(default_start) else 0.0
            self._red_times = [float(start)]
            self._red_len = [500.0]
            self._red_beats = [0.0]

        self._red_times_arr = np.asarray(self._red_times, dtype=np.float64)
        self._red_len_arr = np.asarray(self._red_len, dtype=np.float64)
        self._red_beats_arr = np.asarray(self._red_beats, dtype=np.float64)

    # -- construction helpers -------------------------------------------------
    def _try_init_grid(self, grid: BeatGrid) -> None:
        try:
            times = np.asarray(grid.times_ms, dtype=np.float64).reshape(-1)
            if times.size < 2:
                return
            if not np.all(np.isfinite(times)):
                return
            order = np.argsort(times, kind="stable")
            times = times[order]
            bar_index = np.asarray(grid.bar_index, dtype=np.int64).reshape(-1)[order]
            beat_pos = np.asarray(grid.beat_pos, dtype=np.float64).reshape(-1)[order]
            beat_len = np.asarray(grid.beat_len_ms, dtype=np.float64).reshape(-1)[order]
            phase_id = np.asarray(grid.phase_id, dtype=np.int64).reshape(-1)[order]
            if bar_index.size != times.size or beat_pos.size != times.size:
                return
            if beat_len.size != times.size or phase_id.size != times.size:
                return
            subdivision = np.asarray(getattr(grid, "subdivision_index", np.zeros(0)), dtype=np.int64).reshape(-1)
            if subdivision.size != times.size:
                subdivision = np.zeros(times.size, dtype=np.int64)
            self._gt = times
            self._gbeat = beat_pos
            self._gbar = bar_index
            self._gbl = np.maximum(beat_len, 1e-3).astype(np.float32)
            self._gphase = phase_id
            self._gsub = subdivision[order] if subdivision.size == times.size else subdivision
            self.grid = grid
        except Exception:
            self.grid = None

    # -- scalar lookups -------------------------------------------------------
    def _nearest_grid_index(self, time_ms: float) -> int:
        times = self._gt
        if times.size == 0:
            return 0
        index = int(np.searchsorted(times, float(time_ms), side="left"))
        if index <= 0:
            return 0
        if index >= times.size:
            return int(times.size - 1)
        left = float(times[index - 1])
        right = float(times[index])
        if abs(right - float(time_ms)) < abs(float(time_ms) - left):
            return index
        return index - 1

    def _nearest_grid_indices(self, times: np.ndarray) -> np.ndarray:
        grid_times = self._gt
        indices = np.searchsorted(grid_times, times, side="left")
        indices = np.clip(indices, 0, grid_times.size - 1)
        right = np.clip(indices + 1, 0, grid_times.size - 1)
        choose_right = np.abs(grid_times[right] - times) < np.abs(times - grid_times[indices])
        return np.where(choose_right, right, indices).astype(np.int64)

    def beat_len_at(self, time_ms: float) -> float:
        if self.grid is not None:
            index = self._nearest_grid_index(time_ms)
            return max(1e-3, float(self._gbl[index]))
        segments = np.searchsorted(self._red_times_arr, float(time_ms), side="right") - 1
        segments = int(min(max(segments, 0), self._red_len_arr.size - 1))
        return max(1e-3, float(self._red_len_arr[segments]))

    def beats_at(self, time_ms: float) -> float:
        if self.grid is not None:
            index = self._nearest_grid_index(time_ms)
            return float(
                self._gbeat[index]
                + (float(time_ms) - float(self._gt[index])) / max(float(self._gbl[index]), 1e-6)
            )
        segments = np.searchsorted(self._red_times_arr, float(time_ms), side="right") - 1
        segments = int(min(max(segments, 0), self._red_len_arr.size - 1))
        return float(
            self._red_beats_arr[segments]
            + (float(time_ms) - self._red_times_arr[segments])
            / max(self._red_len_arr[segments], 1e-6)
        )

    def beats_at_many(self, times: np.ndarray) -> np.ndarray:
        arr = np.asarray(times, dtype=np.float64).reshape(-1)
        if arr.size == 0:
            return np.zeros(0, dtype=np.float64)
        if self.grid is not None:
            indices = self._nearest_grid_indices(arr)
            return self._gbeat[indices] + (arr - self._gt[indices]) / np.maximum(
                self._gbl[indices].astype(np.float64), 1e-6
            )
        segments = np.searchsorted(self._red_times_arr, arr, side="right") - 1
        segments = np.clip(segments, 0, self._red_len_arr.size - 1)
        return self._red_beats_arr[segments] + (
            (arr - self._red_times_arr[segments])
            / np.maximum(self._red_len_arr[segments], 1e-6)
        )

    def bar_of(self, time_ms: float) -> int:
        return int(math.floor(self.beats_at(time_ms) / self.beats_per_bar))

    def bars_of_many(self, times: np.ndarray) -> np.ndarray:
        beats = self.beats_at_many(times)
        return np.floor(beats / float(self.beats_per_bar)).astype(np.int64)

    def bar_start(self, bar: int) -> float:
        target = float(int(bar) * self.beats_per_bar)
        if self.grid is not None:
            index = int(np.searchsorted(self._gbeat, target, side="left"))
            if index <= 0:
                return float(self._gt[0] + (target - self._gbeat[0]) * self._gbl[0])
            if index >= self._gbeat.size:
                return float(
                    self._gt[-1] + (target - self._gbeat[-1]) * self._gbl[-1]
                )
            return float(self._gt[index] + (target - self._gbeat[index]) * self._gbl[index])
        segments = int(np.searchsorted(self._red_beats_arr, target, side="right") - 1)
        segments = int(min(max(segments, 0), self._red_len_arr.size - 1))
        return float(
            self._red_times_arr[segments]
            + (target - self._red_beats_arr[segments]) * self._red_len_arr[segments]
        )

    def bar_bounds(self, bar: int) -> tuple[float, float]:
        return self.bar_start(int(bar)), self.bar_start(int(bar) + 1)

    def phase_id_at(self, time_ms: float) -> int:
        if self.grid is not None:
            index = self._nearest_grid_index(time_ms)
            return int(self._gphase[index])
        beats = self.beats_at(time_ms)
        fraction = beats - math.floor(beats)
        step = int(round(fraction * GRID_SUBDIVISION)) % GRID_SUBDIVISION
        return _phase_id_from_step(step)

    def step_index_at(self, time_ms: float) -> int:
        """1/48 subdivision index inside the current beat (0..47)."""

        beats = self.beats_at(time_ms)
        fraction = beats - math.floor(beats)
        return int(round(fraction * GRID_SUBDIVISION)) % GRID_SUBDIVISION

    def grid_index_of(self, time_ms: float) -> int:
        if self.grid is None:
            raise RuntimeError("grid index requested without a BeatGrid")
        return self._nearest_grid_index(time_ms)

    def step_ms_at(self, time_ms: float) -> float:
        return self.beat_len_at(time_ms) / float(GRID_SUBDIVISION)

    def bar_count(self, hits: Sequence[Any] | None = None) -> int:
        if self.grid is not None:
            return int(max(1, self._gbar.max() + 1))
        bars = self.bars_of_many(
            np.asarray([_hit_time(h) for h in (hits or [])], dtype=np.float64)
        )
        if bars.size == 0:
            return 1
        return int(max(1, int(bars.max()) + 1))

    def bar_step_grid_index(self, bar: int, step: int) -> int | None:
        """Grid array index for subdivision step of a bar, if a grid exists."""

        if self.grid is None:
            return None
        positions = np.nonzero(self._gbar == int(bar))[0]
        if positions.size == 0:
            return None
        sub = self._gsub[positions]
        if sub.size == positions.size:
            location = int(np.searchsorted(sub, int(step), side="left"))
            if location < positions.size and int(sub[location]) == int(step):
                return int(positions[location])
        if 0 <= int(step) < positions.size:
            return int(positions[int(step)])
        return None


def _bar_groups(hits: Sequence[Any], tempo: _TempoMap) -> dict[int, list[int]]:
    times = np.asarray([_hit_time(h) for h in hits], dtype=np.float64)
    bars = tempo.bars_of_many(times)
    groups: dict[int, list[int]] = {}
    for index in range(times.size):
        groups.setdefault(int(bars[index]), []).append(index)
    return groups


# ---------------------------------------------------------------------------
# Public generator
# ---------------------------------------------------------------------------


class HardNegativeChartGenerator:
    """Generate hard negative (defective) 4K charts from clean ones."""

    def __init__(self, config: Mapping[str, Any] | None = None, seed: int = 0) -> None:
        self.config = _normalize_config(config)
        config_seed = self.config.get("seed")
        if (seed is None) or (int(seed) == 0 and config_seed is not None):
            self.seed = int(config_seed)
        else:
            self.seed = int(seed)
        self.max_corruptions = max(1, int(self.config.get("max_corruptions", 2)))
        self.jack_threshold_ms = max(1.0, float(self.config.get("jack_threshold_ms", 75.0)))
        self.ln_collision_min_ms = max(1.0, float(self.config.get("ln_collision_min_ms", 15.0)))
        self.ln_collision_max_ms = max(
            self.ln_collision_min_ms + 1.0,
            float(self.config.get("ln_collision_max_ms", 35.0)),
        )
        self.silence_insert_density = max(1, int(self.config.get("silence_insert_density", 8)))
        steps = self.config.get("off_snap_steps", (1, 2))
        if isinstance(steps, (int, np.integer)):
            steps = (int(steps),)
        clean_steps = sorted({abs(int(step)) for step in steps if int(step) > 0})
        self.off_snap_steps = clean_steps or [1, 2]
        self.max_records_per_kind = max(1, int(self.config.get("max_records_per_kind", 3)))

    # -- public API -----------------------------------------------------------
    def generate(
        self,
        chart: OsuManiaChart,
        rng: np.random.Generator | None = None,
        forced_types: Sequence[str] | None = None,
        audio_context: Mapping[str, Any] | None = None,
        grid: BeatGrid | None = None,
    ) -> CorruptionResult:
        if chart is None:
            raise TypeError("HardNegativeChartGenerator.generate received chart=None")
        if rng is None:
            working_rng: Any = np.random.default_rng(self.seed)
        elif isinstance(rng, (int, np.integer)):
            working_rng = np.random.default_rng(int(rng))
        else:
            working_rng = rng

        working_chart = _clone_chart(chart)
        hits = list(getattr(working_chart, "hit_objects", []) or [])
        tempo = _TempoMap(working_chart, grid, beats_per_bar=self.config.get("beats_per_bar", BEATS_PER_BAR))
        requested = self._select_kinds(working_rng, forced_types)
        records: list[CorruptionRecord] = []

        appliers = {
            "accent_inversion": self._apply_accent_inversion,
            "kinematic_disruption": self._apply_kinematic_disruption,
            "ln_release_collision": self._apply_ln_release_collision,
            "silence_overmapping": self._apply_silence_overmapping,
            "off_snap_drift": self._apply_off_snap_drift,
        }
        if hits:
            for kind in requested:
                applier = appliers[kind]
                try:
                    applier(working_chart, hits, tempo, working_rng, records, audio_context)
                except Exception as exc:  # never let negative synthesis crash a run
                    warnings.warn(
                        f"hard-negative corruption '{kind}' failed and was skipped: {exc!r}",
                        RuntimeWarning,
                        stacklevel=2,
                    )
                _sort_hits(hits)

        _refresh_chart(working_chart, hits)
        defect_labels = {kind: 0.0 for kind in CORRUPTION_KINDS}
        for record in records:
            if record.kind in defect_labels:
                defect_labels[record.kind] += max(0.0, float(record.severity))
        critique_text = _build_critique(records, defect_labels, requested)
        return CorruptionResult(
            chart=working_chart,
            corruptions=records,
            critique_text=critique_text,
            defect_labels=defect_labels,
        )

    # -- corruption selection -------------------------------------------------
    def _select_kinds(self, rng: Any, forced_types: Sequence[str] | None) -> list[str]:
        if forced_types is not None:
            selected: list[str] = []
            for kind in forced_types:
                kind_str = str(kind)
                if kind_str not in CORRUPTION_KINDS:
                    raise ValueError(
                        f"unknown corruption type '{kind_str}'; valid types: {list(CORRUPTION_KINDS)}"
                    )
                if kind_str not in selected:
                    selected.append(kind_str)
            return selected
        if not bool(self.config.get("enabled", True)):
            return []
        weights: list[tuple[str, float]] = []
        for kind in CORRUPTION_KINDS:
            probability = float(self.config.get(f"p_{kind}", 0.0) or 0.0)
            if probability > 0.0:
                weights.append((kind, probability))
        if not weights:
            return []
        max_types = min(self.max_corruptions, len(weights))
        how_many = _rng_int(rng, 1, max_types + 1)
        pool = [kind for kind, _ in weights]
        rem_weights = [weight for _, weight in weights]
        selected = []
        for _ in range(how_many):
            total = float(sum(rem_weights))
            if total <= 0.0:
                break
            threshold = _rng_float(rng, 0.0, total)
            cumulative = 0.0
            chosen_index = len(pool) - 1
            for index, weight in enumerate(rem_weights):
                cumulative += weight
                if threshold <= cumulative:
                    chosen_index = index
                    break
            selected.append(pool.pop(chosen_index))
            rem_weights.pop(chosen_index)
        return selected

    # -- helpers --------------------------------------------------------------
    def _record(
        self,
        kind: str,
        bar: Any,
        time_ms: float,
        column: int | None,
        severity: float,
        detail: str,
    ) -> CorruptionRecord:
        dimension = KIND_DIMENSIONS[kind]
        timestamp = format_critique_timestamp(time_ms)
        critique = f"[{timestamp} | {dimension}] {detail}"
        return CorruptionRecord(
            kind=kind,
            bar_index=_safe_bar(bar),
            time_ms=float(time_ms),
            column=None if column is None else int(column),
            severity=_clamp(float(severity), 0.0, 1.0),
            dimension=dimension,
            critique=critique,
        )

    # -- 1. accent inversion --------------------------------------------------
    def _apply_accent_inversion(
        self,
        chart: OsuManiaChart,
        hits: list[Any],
        tempo: _TempoMap,
        rng: Any,
        records: list[CorruptionRecord],
        audio_context: Mapping[str, Any] | None,
    ) -> None:
        groups = _bar_groups(hits, tempo)
        candidates: list[tuple[int, list[int], list[int]]] = []
        for bar, indices in groups.items():
            if len(indices) < 2:
                continue
            strong = [i for i in indices if tempo.phase_id_at(_hit_time(hits[i])) in _STRONG_PHASES]
            weak = [i for i in indices if tempo.phase_id_at(_hit_time(hits[i])) in _WEAK_PHASES]
            if strong:
                candidates.append((int(bar), strong, weak))
        if not candidates:
            # Very sparse charts (one note per bar): still displace a note so
            # forced-type unit tests exercise this corruption family.
            for bar, indices in groups.items():
                if indices:
                    candidates.append((int(bar), [indices[0]], []))
        if not candidates:
            return

        used_bars: set[int] = set()
        applied = 0
        for order_index in _rng_permutation(rng, len(candidates)):
            if applied >= self.max_records_per_kind:
                break
            bar, strong, weak = candidates[order_index]
            if bar in used_bars:
                continue
            candidate_a = _rng_choice(rng, strong)
            hit_a = hits[candidate_a]
            old_time = _hit_time(hit_a)
            beat_len = tempo.beat_len_at(old_time)
            step_ms = max(1e-3, beat_len / GRID_SUBDIVISION)
            phase_step = tempo.step_index_at(old_time)
            target_time: float | None = None
            target_offset = 0
            offsets = _rng_permutation(rng, 8)
            offset_pool = [-8, -6, -4, -3, 3, 4, 6, 8]
            for offset_rank in offsets:
                offset = offset_pool[offset_rank]
                new_phase = _phase_id_from_step(phase_step + offset)
                if new_phase not in _WEAK_PHASES:
                    continue
                candidate_time = old_time + offset * step_ms
                if candidate_time <= 1.0:
                    continue
                if tempo.bar_of(candidate_time) != bar:
                    continue
                tolerance = max(1.0, min(4.0, step_ms * 0.5))
                if _conflicts(hits, {candidate_a}, int(getattr(hit_a, "column", 0)),
                              candidate_time, tol=tolerance):
                    continue
                if _hit_is_ln(hit_a):
                    duration = _hit_end(hit_a) - old_time
                    if _interval_conflicts(
                        hits,
                        {candidate_a},
                        int(getattr(hit_a, "column", 0)),
                        candidate_time,
                        candidate_time + duration,
                        tol=tolerance,
                    ):
                        continue
                target_time = candidate_time
                target_offset = offset
                break
            if target_time is None:
                continue

            duration = _hit_end(hit_a) - old_time
            target_phase = _phase_id_from_step(phase_step + target_offset)
            column_a = int(getattr(hit_a, "column", 0))
            moved_strong = _with(
                hit_a,
                time_ms=target_time,
                end_time_ms=(target_time + duration) if _hit_is_ln(hit_a) else getattr(hit_a, "end_time_ms", None),
            )
            hits[candidate_a] = moved_strong

            weak_moved = False
            if weak and _rng_float(rng) < 0.75:
                for _attempt in range(4):
                    candidate_b = _rng_choice(rng, weak)
                    if candidate_b == candidate_a:
                        continue
                    hit_b = hits[candidate_b]
                    if _hit_is_ln(hit_b):
                        continue
                    column_b = int(getattr(hit_b, "column", 0))
                    tolerance = max(1.0, min(4.0, step_ms * 0.5))
                    if _conflicts(hits, {candidate_a, candidate_b}, column_b, old_time, tol=tolerance):
                        continue
                    hits[candidate_b] = _with(hit_b, time_ms=old_time)
                    weak_moved = True
                    break

            used_bars.add(bar)
            applied += 1
            displacement = abs(target_time - old_time)
            severity = _clamp(0.45 + 0.05 * abs(target_offset) + (0.08 if weak_moved else 0.0), 0.2, 0.95)
            old_phase_name = _PHASE_NAMES.get(tempo.phase_id_at(old_time), "非标准分拍")
            detail = (
                f"重音错位：第{bar + 1}小节的{old_phase_name}音符被移到"
                f"{_PHASE_NAMES.get(target_phase, '弱分拍')}位置（偏移 {displacement:.1f} ms，"
                f"{target_offset:+d}/48 拍），强拍落点被抹空、弱分拍被无端加重，"
                f"重音层级与音乐的强弱律动相反，段落骨架听感被破坏。"
            )
            if weak_moved:
                detail += "同时一个弱拍音符被塞进空出的强拍位置，左右手重音归属被对调。"
            records.append(
                self._record(
                    "accent_inversion",
                    bar,
                    target_time,
                    column_a,
                    severity,
                    detail,
                )
            )

    # -- 2. kinematic disruption / jack injection -----------------------------
    def _apply_kinematic_disruption(
        self,
        chart: OsuManiaChart,
        hits: list[Any],
        tempo: _TempoMap,
        rng: Any,
        records: list[CorruptionRecord],
        audio_context: Mapping[str, Any] | None,
    ) -> None:
        threshold = self.jack_threshold_ms
        groups = _bar_groups(hits, tempo)
        candidates: list[tuple[int, int, int, float]] = []
        for bar, indices in groups.items():
            for position in range(len(indices) - 1):
                first_index = indices[position]
                second_index = indices[position + 1]
                first_hit = hits[first_index]
                second_hit = hits[second_index]
                if _hit_is_ln(second_hit):
                    continue
                gap = _hit_time(second_hit) - _hit_time(first_hit)
                if gap <= 0.5:
                    continue
                beat_len = tempo.beat_len_at(_hit_time(first_hit))
                if gap > max(2.0 * beat_len, 6.0 * threshold):
                    continue
                candidates.append((int(bar), first_index, second_index, gap))
        if not candidates:
            self._inject_duplicate_jack(hits, tempo, rng, records)
            return

        used_bars: set[int] = set()
        applied = 0
        for order_index in _rng_permutation(rng, len(candidates)):
            if applied >= self.max_records_per_kind:
                break
            bar, first_index, second_index, gap = candidates[order_index]
            if bar in used_bars:
                continue
            first_hit = hits[first_index]
            second_hit = hits[second_index]
            column = int(getattr(first_hit, "column", 0))
            target_gap = _rng_float(rng, 0.45, 0.9) * threshold
            new_time = _hit_time(first_hit) + target_gap
            if new_time <= _hit_time(first_hit) + 1.0:
                continue
            if tempo.bar_of(new_time) != bar:
                continue
            if _conflicts(hits, {second_index}, column, new_time):
                continue
            next_time = _next_note_time_in_col(hits, column, new_time, exclude={second_index})
            if next_time is not None and next_time - new_time < 2.0:
                continue
            old_time = _hit_time(second_hit)
            hits[second_index] = _with(
                second_hit,
                time_ms=new_time,
                column=column,
                end_time_ms=getattr(second_hit, "end_time_ms", None),
            )
            used_bars.add(bar)
            applied += 1
            displacement = abs(old_time - new_time)
            severity = _clamp(0.40 + 0.45 * (1.0 - target_gap / threshold), 0.4, 0.9)
            detail = (
                f"手型破坏：第{bar + 1}小节 {column + 1} 轨在 {target_gap:.0f} ms 内出现强制连打"
                f"（jack），相邻两次击打挤在同一轨道且间距低于 {threshold:.0f} ms 的安全拆指阈值"
                f"（原间距 {gap:.0f} ms，被压缩 {displacement:.0f} ms），形成机械重复的手部负荷，"
                f"交替手型被破坏，容易造成漏键与腱鞘疲劳。"
            )
            records.append(
                self._record("kinematic_disruption", bar, new_time, column, severity, detail)
            )
        if applied == 0:
            self._inject_duplicate_jack(hits, tempo, rng, records)

    def _inject_duplicate_jack(
        self,
        hits: list[Any],
        tempo: _TempoMap,
        rng: Any,
        records: list[CorruptionRecord],
    ) -> bool:
        """Fallback: duplicate an existing note into a same-column jack when no pair fits."""

        threshold = self.jack_threshold_ms
        candidates = [index for index, hit in enumerate(hits) if not _hit_is_ln(hit)]
        if not candidates:
            candidates = list(range(len(hits)))
        for order_index in _rng_permutation(rng, len(candidates)):
            index = candidates[order_index]
            hit = hits[index]
            column = int(getattr(hit, "column", 0))
            target_gap = _rng_float(rng, 0.45, 0.9) * threshold
            base_time = _hit_time(hit)
            for direction in (1.0, -1.0):
                new_time = base_time + direction * target_gap
                if new_time <= 0.5:
                    continue
                if _conflicts(hits, set(), column, new_time, tol=1.0):
                    continue
                try:
                    duplicate = HitObject(
                        time_ms=float(new_time), column=int(column), end_time_ms=None
                    )
                except Exception:
                    duplicate = _make_simple_hit(time_ms=float(new_time), column=int(column))
                hits.append(duplicate)
                severity = _clamp(0.40 + 0.45 * (1.0 - target_gap / threshold), 0.4, 0.9)
                bar = tempo.bar_of(new_time)
                detail = (
                    f"手型破坏：在第{_safe_bar(bar) + 1}小节 {column + 1} 轨插入了一个与既有音符仅相隔 "
                    f"{target_gap:.0f} ms 的强制连打（jack），间距低于 {threshold:.0f} ms 的安全拆指阈值，"
                    f"形成机械重复的同轨击打与不合理的单指负荷，破坏交替手型与流动感。"
                )
                records.append(
                    self._record("kinematic_disruption", bar, new_time, column, severity, detail)
                )
                return True
        return False

    # -- 3. LN release collision ----------------------------------------------
    def _apply_ln_release_collision(
        self,
        chart: OsuManiaChart,
        hits: list[Any],
        tempo: _TempoMap,
        rng: Any,
        records: list[CorruptionRecord],
        audio_context: Mapping[str, Any] | None,
    ) -> None:
        minimum = self.ln_collision_min_ms
        maximum = self.ln_collision_max_ms
        candidates: list[tuple[int, int, int, float]] = []
        for index, hit in enumerate(hits):
            if not _hit_is_ln(hit):
                continue
            end_time = _hit_end(hit)
            column = int(getattr(hit, "column", 0))
            next_index = _next_same_col_index_after(hits, column, end_time)
            if next_index is None:
                continue
            next_hit = hits[next_index]
            if _hit_is_ln(next_hit):
                continue
            gap = _hit_time(next_hit) - end_time
            if gap <= 2.0:
                continue
            bar = tempo.bar_of(end_time)
            candidates.append((index, next_index, int(bar), gap))

        applied = 0
        used_bars: set[int] = set()
        for order_index in _rng_permutation(rng, len(candidates)):
            if applied >= self.max_records_per_kind:
                break
            ln_index, next_index, bar, gap = candidates[order_index]
            if bar in used_bars:
                continue
            ln_hit = hits[ln_index]
            next_hit = hits[next_index]
            end_time = _hit_end(ln_hit)
            column = int(getattr(ln_hit, "column", 0))
            target_delta = _rng_float(rng, minimum, maximum)
            new_time = end_time + target_delta
            if new_time >= _hit_time(next_hit) - 0.5:
                continue
            if _conflicts(hits, {ln_index, next_index}, column, new_time, tol=1.0):
                continue
            hits[next_index] = _with(next_hit, time_ms=new_time)
            used_bars.add(bar)
            applied += 1
            severity = _clamp(
                0.55 + 0.35 * (1.0 - (target_delta - minimum) / max(maximum - minimum, 1e-6)),
                0.5,
                0.95,
            )
            detail = (
                f"长条释放冲突：第{bar + 1}小节 {column + 1} 轨长条尾部与下一个音符仅间隔 "
                f"{target_delta:.1f} ms（原为 {gap:.1f} ms），落在 15-35 ms 的非法释放/再按窗口内；"
                f"玩家必须在释放长条的同一瞬间再次击打同一条轨道，物理上无法稳定完成，"
                f"极易造成断连与误判。"
            )
            records.append(
                self._record("ln_release_collision", bar, new_time, column, severity, detail)
            )

        if applied == 0 and hits:
            fabricated = self._fabricate_ln_collision(hits, tempo, rng, minimum, maximum)
            if fabricated is not None:
                bar, column, new_time, end_time, target_delta = fabricated
                severity = _clamp(
                    0.55 + 0.35 * (1.0 - (target_delta - minimum) / max(maximum - minimum, 1e-6)),
                    0.5,
                    0.95,
                )
                detail = (
                    f"长条释放冲突：第{bar + 1}小节 {column + 1} 轨新增长条尾部与紧随其后的音符仅间隔 "
                    f"{target_delta:.1f} ms，处于 15-35 ms 的非法释放/再按窗口；演奏时同一手指需在"
                    f"释放长条的瞬间再次击键，属于不可完成的冲突配置。"
                )
                records.append(
                    self._record("ln_release_collision", bar, new_time, column, severity, detail)
                )

    def _fabricate_ln_collision(
        self,
        hits: list[Any],
        tempo: _TempoMap,
        rng: Any,
        minimum: float,
        maximum: float,
    ) -> tuple[int, int, float, float, float] | None:
        """Create an LN + release collision on charts that contain no LNs."""

        candidates: list[tuple[int, int, float]] = []
        for index, hit in enumerate(hits):
            if _hit_is_ln(hit):
                continue
            column = int(getattr(hit, "column", 0))
            next_index = _next_same_col_index_after(hits, column, _hit_time(hit))
            if next_index is None:
                continue
            gap = _hit_time(hits[next_index]) - _hit_time(hit)
            max_gap = max(20.0 * maximum, 2000.0)
            if gap <= 2.5 * maximum or gap > max_gap:
                continue
            candidates.append((index, next_index, gap))
        if not candidates:
            return None
        for order_index in _rng_permutation(rng, len(candidates)):
            index, next_index, gap = candidates[order_index]
            hit = hits[index]
            column = int(getattr(hit, "column", 0))
            beat_len = tempo.beat_len_at(_hit_time(hit))
            duration = max(0.125 * beat_len, min(0.35 * gap, 0.5 * beat_len))
            end_time = _hit_time(hit) + duration
            target_delta = _rng_float(rng, minimum, maximum)
            new_time = end_time + target_delta
            if new_time >= _hit_time(hits[next_index]) - 0.5:
                continue
            if end_time >= _hit_time(hits[next_index]) - 0.5:
                continue
            if _conflicts(hits, {index, next_index}, column, end_time, tol=1.0):
                continue
            hits[index] = _with(hit, end_time_ms=end_time)
            hits[next_index] = _with(hits[next_index], time_ms=new_time)
            bar = tempo.bar_of(end_time)
            return int(bar), column, new_time, end_time, target_delta
        # Absolute last resort: fabricate an LN and append a fresh release
        # collision note in the same column so the defect can always fire.
        tap_indices = [i for i, hit in enumerate(hits) if not _hit_is_ln(hit)]
        for order_index in _rng_permutation(rng, len(tap_indices)):
            index = tap_indices[order_index]
            hit = hits[index]
            column = int(getattr(hit, "column", 0))
            beat_len = tempo.beat_len_at(_hit_time(hit))
            next_index = _next_same_col_index_after(hits, column, _hit_time(hit))
            if next_index is not None:
                available = _hit_time(hits[next_index]) - _hit_time(hit)
                duration = max(1.0, min(0.25 * beat_len, 0.5 * available))
            else:
                duration = max(1.0, 0.25 * beat_len)
            end_time = _hit_time(hit) + duration
            if end_time <= _hit_time(hit):
                continue
            target_delta = _rng_float(rng, minimum, maximum)
            new_time = end_time + target_delta
            if _conflicts(hits, {index}, column, end_time, tol=1.0):
                continue
            if _conflicts(hits, {index}, column, new_time, tol=1.0):
                continue
            try:
                inserted = HitObject(
                    time_ms=float(new_time), column=int(column), end_time_ms=None
                )
            except Exception:
                inserted = _make_simple_hit(time_ms=float(new_time), column=int(column))
            hits[index] = _with(hit, end_time_ms=end_time)
            hits.append(inserted)
            bar = tempo.bar_of(end_time)
            return int(bar), column, new_time, end_time, target_delta
        return None

    # -- 4. silence overmapping -----------------------------------------------
    def _apply_silence_overmapping(
        self,
        chart: OsuManiaChart,
        hits: list[Any],
        tempo: _TempoMap,
        rng: Any,
        records: list[CorruptionRecord],
        audio_context: Mapping[str, Any] | None,
    ) -> None:
        density = self.silence_insert_density
        note_times = np.asarray([_hit_time(h) for h in hits], dtype=np.float64)
        note_bars = tempo.bars_of_many(note_times) if note_times.size else np.zeros(0, dtype=np.int64)
        bar_count = tempo.bar_count(hits)
        counts = np.zeros(bar_count, dtype=np.float64)
        if note_bars.size:
            np.add.at(counts, np.clip(note_bars, 0, bar_count - 1), 1.0)

        context = _audio_ctx_arrays(audio_context)
        quiet_fraction: np.ndarray | None = None
        mean_rms: np.ndarray | None = None
        if tempo.grid is not None and context:
            grid_bars = np.asarray(tempo.grid.bar_index, dtype=np.int64)
            length = grid_bars.size
            if "is_break" in context and context["is_break"].size == length:
                break_values = (context["is_break"] > 0.5).astype(np.float64)
                totals = np.bincount(grid_bars, minlength=bar_count).astype(np.float64)
                sums = np.bincount(grid_bars, weights=break_values, minlength=bar_count)
                quiet_fraction = sums / np.maximum(totals, 1.0)
            if "rms_db" in context and context["rms_db"].size == length:
                rms_values = context["rms_db"].astype(np.float64)
                totals = np.bincount(grid_bars, minlength=bar_count).astype(np.float64)
                sums = np.bincount(grid_bars, weights=rms_values, minlength=bar_count)
                mean_rms = sums / np.maximum(totals, 1.0)

        max_count = float(max(1.0, counts.max() if counts.size else 1.0))
        if quiet_fraction is not None:
            scores = quiet_fraction + 0.35 * (1.0 - counts / max_count)
        else:
            scores = 1.0 - counts / max_count
        order = np.argsort(-scores)
        candidate_bars = [int(b) for b in order[: max(1, min(8, order.size))]]
        if not candidate_bars:
            return

        applied = 0
        used_bars: set[int] = set()
        for bar in candidate_bars:
            if applied >= min(2, self.max_records_per_kind):
                break
            if bar in used_bars:
                continue
            inserted_times: list[float] = []
            low, high = tempo.bar_bounds(bar)
            beat_len = tempo.beat_len_at(low)
            slots = _silence_slots(density)
            previous_columns: list[int] = []
            previous_time = -1e18
            for step in slots:
                if tempo.grid is not None:
                    grid_index = tempo.bar_step_grid_index(bar, step)
                    if grid_index is None:
                        continue
                    time_ms = float(tempo.grid.times_ms[grid_index])
                else:
                    time_ms = low + (float(step) / GRID_SUBDIVISION) * beat_len
                if not (low - 1e-6 <= time_ms < high - 1e-6):
                    continue
                column: int | None = None
                for _attempt in range(8):
                    candidate_column = _rng_int(rng, 0, NUM_COLUMNS)
                    if candidate_column in previous_columns and time_ms - previous_time < 30.0:
                        continue
                    if _conflicts(hits, set(), candidate_column, time_ms, tol=5.0):
                        continue
                    column = candidate_column
                    break
                if column is None:
                    continue
                try:
                    inserted = HitObject(
                        time_ms=float(time_ms),
                        column=int(column),
                        end_time_ms=None,
                    )
                except Exception:
                    inserted = _make_simple_hit(time_ms=float(time_ms), column=int(column))
                hits.append(inserted)
                inserted_times.append(float(time_ms))
                previous_columns = [column]
                previous_time = float(time_ms)
            if not inserted_times:
                continue
            used_bars.add(bar)
            applied += 1
            quietness = float(quiet_fraction[bar]) if quiet_fraction is not None else float(
                _clamp(1.0 - counts[bar] / max_count, 0.0, 1.0)
            )
            severity = _clamp(0.45 + 0.35 * quietness + 0.02 * len(inserted_times), 0.3, 0.95)
            rms_sentence = ""
            if mean_rms is not None and math.isfinite(float(mean_rms[bar])):
                rms_sentence = f"（该小节平均 RMS 约 {float(mean_rms[bar]):.1f} dB）"
            detail = (
                f"空拍超铺：音频在第{bar + 1}小节处于安静/断奏区间{rms_sentence}，"
                f"谱面却额外插入 {len(inserted_times)} 个音符（原有 {int(counts[bar])} 个），"
                f"在无音可踩处堆叠密度，造成过度铺面与体感错位，破坏段落呼吸感。"
            )
            records.append(
                self._record(
                    "silence_overmapping",
                    bar,
                    inserted_times[0],
                    None,
                    severity,
                    detail,
                )
            )

    # -- 5. off-snap drift ----------------------------------------------------
    def _apply_off_snap_drift(
        self,
        chart: OsuManiaChart,
        hits: list[Any],
        tempo: _TempoMap,
        rng: Any,
        records: list[CorruptionRecord],
        audio_context: Mapping[str, Any] | None,
    ) -> None:
        groups = _bar_groups(hits, tempo)
        if len(groups) < 2:
            return
        bars_sorted = sorted(groups.keys())
        window_length = _rng_int(rng, 2, 5)
        starts: list[int] = []
        for bar in bars_sorted:
            if all((bar + offset) in groups for offset in range(window_length)):
                starts.append(bar)
        if not starts and window_length > 2:
            window_length = 2
            starts = [b for b in bars_sorted if (b + 1) in groups]
        if not starts:
            return
        start_bar = int(starts[_rng_int(rng, 0, len(starts))])
        direction = -1 if _rng_float(rng) < 0.5 else 1
        steps = list(self.off_snap_steps)
        min_step = steps[0]
        max_step = steps[-1]
        offsets = [
            direction * (min_step if slot < window_length // 2 else max_step)
            for slot in range(window_length)
        ]
        offsets[-1] = direction * max_step

        times = np.asarray([_hit_time(h) for h in hits], dtype=np.float64)
        trial = times.copy()
        moved_by_bar: dict[int, list[int]] = {}
        for slot in range(window_length):
            bar = start_bar + slot
            offset = offsets[slot]
            indices = groups.get(bar, [])
            if not indices:
                continue
            beat_len = tempo.beat_len_at(tempo.bar_start(bar))
            step_ms = beat_len / GRID_SUBDIVISION
            moved: list[int] = []
            for index in indices:
                hit = hits[index]
                if tempo.grid is not None:
                    base_index = tempo.grid_index_of(times[index])
                    new_index = base_index + offset
                    if new_index < 0 or new_index >= tempo._gt.size:
                        continue
                    new_time = float(tempo._gt[new_index])
                else:
                    new_time = float(times[index] + offset * step_ms)
                if new_time <= 0.5:
                    continue
                if tempo.bar_of(new_time) != bar:
                    continue
                trial[index] = new_time
                moved.append(index)
            if moved:
                moved_by_bar[bar] = moved
        if not moved_by_bar:
            return
        if not _validate_trial_times(hits, trial):
            return

        for bar in sorted(moved_by_bar.keys()):
            indices = moved_by_bar[bar]
            moved_count = 0
            for index in indices:
                hit = hits[index]
                delta = float(trial[index] - times[index])
                if abs(delta) < 1e-9:
                    continue
                if _hit_is_ln(hit):
                    hits[index] = _with(
                        hit,
                        time_ms=float(trial[index]),
                        end_time_ms=_hit_end(hit) + delta,
                    )
                else:
                    hits[index] = _with(hit, time_ms=float(trial[index]))
                moved_count += 1
            if moved_count == 0:
                continue
            slot = bar - start_bar
            offset = offsets[slot] if 0 <= slot < len(offsets) else offsets[-1]
            step_ms = tempo.beat_len_at(tempo.bar_start(bar)) / GRID_SUBDIVISION
            severity = _clamp(0.30 + 0.28 * abs(offset), 0.3, 0.95)
            detail = (
                f"网格漂移：自第{start_bar + 1}小节起连续 {window_length} 小节整体偏移 1/48 拍网格"
                f"（本小节 {offset:+d}/48 拍，约 {abs(offset) * step_ms:.1f} ms，影响 {moved_count} 个音符），"
                f"偏移随小节逐步累积，渐进式脱离节拍器网格，读谱时产生累积性错位感与击打延迟。"
            )
            records.append(
                self._record(
                    "off_snap_drift",
                    bar,
                    float(trial[indices[0]]),
                    None,
                    severity,
                    detail,
                )
            )


# ---------------------------------------------------------------------------
# Charts without an LN: build a plain HitObject-like instance if needed
# ---------------------------------------------------------------------------


def _make_simple_hit(time_ms: float, column: int) -> Any:
    """Last-resort constructor used only if the parser dataclass rejects kwargs."""

    from data.osu_parser import HitObject as ParserHitObject

    return ParserHitObject(time_ms=float(time_ms), column=int(column), end_time_ms=None)


# ---------------------------------------------------------------------------
# Trial-time validation for the off-snap drift
# ---------------------------------------------------------------------------


def _validate_trial_times(hits: Sequence[Any], trial: np.ndarray) -> bool:
    """Validate a candidate time assignment: per-column order and LN bodies."""

    if trial.shape[0] != len(hits):
        return False
    columns = np.asarray([int(getattr(h, "column", 0)) for h in hits], dtype=np.int64)
    for column in range(NUM_COLUMNS):
        indices = np.nonzero(columns == column)[0]
        if indices.size == 0:
            continue
        sorted_indices = indices[np.argsort(trial[indices], kind="stable")]
        previous_end = -math.inf
        for index in sorted_indices:
            current = float(trial[index])
            if not math.isfinite(current):
                return False
            if current < previous_end + 1.0:
                return False
            hit = hits[index]
            previous_end = current + (_hit_end(hit) - _hit_time(hit))
    return True


# ---------------------------------------------------------------------------
# Critique text assembly
# ---------------------------------------------------------------------------


def _silence_slots(density: int) -> list[int]:
    count = max(1, min(int(density), 16))
    if count == 1:
        return [0]
    step = max(1, 192 // count)
    return [int(step * index) for index in range(count)]


def _build_critique(
    records: Sequence[CorruptionRecord],
    defect_labels: Mapping[str, float],
    requested_kinds: Sequence[str],
) -> str:
    lines: list[str] = ["# 谱面缺陷诊断报告（负样本）", ""]
    if records:
        applied: list[str] = []
        for record in records:
            if record.kind not in applied:
                applied.append(record.kind)
        total = float(sum(max(0.0, float(record.severity)) for record in records))
        lines.append("- 请求注入类型：" + ("、".join(requested_kinds) if requested_kinds else "未指定"))
        lines.append("- 实际注入类型：" + "、".join(applied))
        lines.append(f"- 缺陷记录数：{len(records)}")
        lines.append(f"- 缺陷总强度：{total:.3f}")
        lines.append("")
        lines.append("## 逐条诊断")
        for index, record in enumerate(records, 1):
            lines.append(f"{index}. {record.critique}")
    else:
        lines.append("未注入可用的缺陷样本：当前谱面过于简单或不满足注入条件，按正样本处理。")
    lines.append("")
    lines.append("## 缺陷标签统计")
    for kind in CORRUPTION_KINDS:
        value = float(defect_labels.get(kind, 0.0))
        lines.append(f"- {kind}: {value:.3f}")
    return "\n".join(lines)


# ---------------------------------------------------------------------------
# Config normalisation
# ---------------------------------------------------------------------------


def _normalize_config(config: Mapping[str, Any] | None) -> dict[str, Any]:
    merged: dict[str, Any] = dict(_DEFAULT_CONFIG)
    if config is None:
        return merged
    if not isinstance(config, Mapping):
        raise TypeError("HardNegativeChartGenerator config must be a mapping")
    sources: list[Mapping[str, Any]] = []
    nested_data = config.get("data")
    nested_augment = None
    if isinstance(nested_data, Mapping):
        nested_augment = nested_data.get("augment")
    top_augment = config.get("augment")
    if isinstance(top_augment, Mapping):
        sources.append(top_augment)
    if isinstance(nested_augment, Mapping):
        sources.append(nested_augment)
    if not sources:
        if isinstance(config.get("negative"), Mapping):
            sources.append(config["negative"])
        else:
            sources.append(config)
    for source in sources:
        for key, value in source.items():
            if value is not None:
                merged[key] = value
    if "beats_per_bar" in merged:
        merged["beats_per_bar"] = max(1, int(merged["beats_per_bar"]))
    return merged
