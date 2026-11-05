"""osu!mania chart parsing and 1/subdivision beat-grid alignment.

This module is the single data-layer implementation behind CONTRACTS.md section 1.
Everything downstream (dataset, augmentations, model encoders) consumes the
dataclasses defined here.

Conventions (see CONTRACTS.md section 0)
---------------------------------------
* Time unit is milliseconds. The data layer keeps float64 internally and
  produces float32 tensors for the model-facing feature arrays.
* GRID_SUBDIVISION = 48 grid steps per osu! beat (quarter note).
* One bar is BEATS_PER_BAR = 4 beats = 192 grid steps (4/4 only).
* State ids: 0 empty, 1 tap, 2 LN head, 3 LN body, 4 LN tail.
* Phase class ids: 0=1/1, 1=1/2, 2=1/3, 3=1/4, 4=1/6, 5=1/8, 6=1/12, 7=1/16, 8=other.

Grid semantics implemented here
-------------------------------
* The beat timeline is anchored at the first uninherited (red) timing point.
  Steps are spaced beat_length_ms / subdivision apart; a new red timing point
  starts a new segment at its own timestamp with its own beat length.  Green
  (inherited) timing points never change grid spacing, they only change the
  sampled sv multiplier.
* Default grid start is chart.first_offset_ms (earliest timing point / hit
  object), snapped down to the grid so the first step is <= the first event.
  Default grid end is chart.last_object_ms; one extra sentinel step is
  appended so that the last note always has a next grid point and every note
  has a well defined nearest step.
* delta_ms[0] is the local step duration (there is no previous step) and
  delta_ms[t] = times_ms[t] - times_ms[t-1] for t >= 1 (backward difference).
  At a BPM change the first step of the new segment therefore reports the
  previous segment's step (it is the gap to the previous step), while the
  following step reports the new segment's step.
* beat_pos counts beats from the first red timing point; bar_index is
  floor(beat_pos / beats_per_bar) (negative before the anchor is possible only
  for maps placing notes before their first red line).
"""

from __future__ import annotations

import copy
import math
from dataclasses import dataclass, field
from pathlib import Path
from typing import Sequence

import numpy as np

# ---------------------------------------------------------------------------
# Global constants (CONTRACTS.md section 0)
# ---------------------------------------------------------------------------
GRID_SUBDIVISION: int = 48          # grid steps per osu! beat (quarter note)
BEATS_PER_BAR: int = 4              # 4/4 meter
NUM_COLUMNS: int = 4                # osu!mania 4K
NUM_STATES: int = 5                 # empty / tap / LN head / LN body / LN tail
NUM_PHASES: int = 9                 # 1/1, 1/2, 1/3, 1/4, 1/6, 1/8, 1/12, 1/16, other

STATE_EMPTY: int = 0
STATE_TAP: int = 1
STATE_LN_HEAD: int = 2
STATE_LN_BODY: int = 3
STATE_LN_TAIL: int = 4

PHASE_OTHER: int = 8

# (denominator, phase class) ordered from the coarsest to the finest musical
# division.  A grid step whose offset within the beat is an exact multiple of
# 1/denominator of a beat belongs to the first matching class.
_PHASE_DENOMINATORS: tuple[tuple[int, int], ...] = (
    (1, 0),   # 1/1  -> on the beat
    (2, 1),   # 1/2
    (3, 2),   # 1/3
    (4, 3),   # 1/4
    (6, 4),   # 1/6
    (8, 5),   # 1/8
    (12, 6),  # 1/12
    (16, 7),  # 1/16
)

_MANIA_GAME_MODE: int = 3
_DEFAULT_BEAT_LENGTH_MS: float = 500.0   # 120 BPM fallback
_DEFAULT_BPM: float = 120.0
# Safety cap for pathological/malformed charts.  600k 1/48 steps is ~3.5 hours
# at 120 BPM; regular charts are 1-2 orders of magnitude smaller.
_MAX_GRID_STEPS: int = 600_000
_SNAP_EPS_MS: float = 1e-7


# ---------------------------------------------------------------------------
# Dataclasses (CONTRACTS.md section 1)
# ---------------------------------------------------------------------------
@dataclass(slots=True)
class TimingPoint:
    """A single osu! timing point.

    beat_length_ms is positive for uninherited (red) points and 0.0 for
    inherited (green) points, whose scroll velocity is stored in
    sv_multiplier (>= 0, 1.0 for red points).
    """

    time_ms: float
    beat_length_ms: float
    meter: int = 4
    uninherited: bool = True
    sv_multiplier: float = 1.0
    effects: int = 0

    @property
    def bpm(self) -> float:
        """BPM for uninherited points, 0.0 for inherited points."""
        if self.uninherited and self.beat_length_ms > 1e-9:
            return 60000.0 / self.beat_length_ms
        return 0.0


@dataclass(slots=True)
class HitObject:
    """A single osu!mania hit object (tap or long note)."""

    time_ms: float
    column: int                          # 0..3
    end_time_ms: float | None = None     # None for taps, > time_ms for LNs
    hit_sound: int = 0

    @property
    def is_ln(self) -> bool:
        """True when this object is a long note (end strictly after start)."""
        return self.end_time_ms is not None and self.end_time_ms > self.time_ms

    @property
    def duration_ms(self) -> float:
        """Held duration in milliseconds; 0.0 for taps."""
        if not self.is_ln:
            return 0.0
        return float(self.end_time_ms) - float(self.time_ms)


@dataclass
class OsuManiaChart:
    """Parsed 4K osu!mania chart."""

    path: str = "<memory>"
    title: str = ""
    artist: str = ""
    creator: str = ""
    version: str = ""
    audio_filename: str = ""
    cs: float = 4.0
    od: float = 5.0
    hp: float = 5.0
    stars: float = 0.0
    timing_points: list[TimingPoint] = field(default_factory=list)   # sorted by time
    hit_objects: list[HitObject] = field(default_factory=list)       # sorted by time
    first_offset_ms: float = 0.0
    last_object_ms: float = 0.0
    duration_ms: float = 0.0

    def clone(self) -> "OsuManiaChart":
        """Deep copy; augmentations must never mutate the input chart."""
        return copy.deepcopy(self)


@dataclass
class BeatGrid:
    """1/subdivision beat grid with per-step metrical features.

    All arrays are length T = number of grid steps.  Shapes are annotated on
    every field; dtypes follow CONTRACTS.md section 1 exactly.
    """

    times_ms: np.ndarray            # [T] float64 absolute milliseconds
    delta_ms: np.ndarray            # [T] float64, delta_ms[0] = local step
    beat_len_ms: np.ndarray         # [T] float32 beat length of the red segment
    bpm: np.ndarray                 # [T] float32 = 60000 / beat_len_ms
    sv: np.ndarray                  # [T] float32 scroll-velocity multiplier
    effective_velocity: np.ndarray  # [T] float32 = bpm * sv
    beat_pos: np.ndarray            # [T] float64 absolute beat index (anchor = 0)
    bar_index: np.ndarray           # [T] int64 0-based bar index
    bar_phase: np.ndarray           # [T] float32 fraction of bar in [0, 1)
    phase_id: np.ndarray            # [T] int64 beat-phase class id (9 classes)
    phase_sin: np.ndarray           # [T] float32 sin(2*pi*bar_phase)
    phase_cos: np.ndarray           # [T] float32 cos(2*pi*bar_phase)
    subdivision_index: np.ndarray   # [T] int64 step index within bar, 0..191
    start_ms: float = 0.0
    end_ms: float = 0.0

    def __len__(self) -> int:
        return int(self.times_ms.shape[0])

    @property
    def num_steps(self) -> int:
        """Number of grid steps T."""
        return int(self.times_ms.shape[0])

    @property
    def num_bars(self) -> int:
        """Number of bars covered by the grid (>= 1 when non-empty)."""
        if self.bar_index.size == 0:
            return 0
        return int(self.bar_index.max()) + 1

    def slice(self, start: int, stop: int) -> "BeatGrid":
        """Return a contiguous crop of this grid (used by max_seq_len cropping)."""
        n = len(self)
        start = int(min(max(start, 0), n))
        stop = int(min(max(stop, start), n))
        new_times = np.ascontiguousarray(self.times_ms[start:stop], dtype=np.float64)
        new_start = float(new_times[0]) if new_times.size else float(self.start_ms)
        new_end = float(new_times[-1]) if new_times.size else new_start
        return BeatGrid(
            times_ms=new_times,
            delta_ms=np.ascontiguousarray(self.delta_ms[start:stop], dtype=np.float64),
            beat_len_ms=np.ascontiguousarray(self.beat_len_ms[start:stop], dtype=np.float32),
            bpm=np.ascontiguousarray(self.bpm[start:stop], dtype=np.float32),
            sv=np.ascontiguousarray(self.sv[start:stop], dtype=np.float32),
            effective_velocity=np.ascontiguousarray(
                self.effective_velocity[start:stop], dtype=np.float32
            ),
            beat_pos=np.ascontiguousarray(self.beat_pos[start:stop], dtype=np.float64),
            bar_index=np.ascontiguousarray(self.bar_index[start:stop], dtype=np.int64),
            bar_phase=np.ascontiguousarray(self.bar_phase[start:stop], dtype=np.float32),
            phase_id=np.ascontiguousarray(self.phase_id[start:stop], dtype=np.int64),
            phase_sin=np.ascontiguousarray(self.phase_sin[start:stop], dtype=np.float32),
            phase_cos=np.ascontiguousarray(self.phase_cos[start:stop], dtype=np.float32),
            subdivision_index=np.ascontiguousarray(
                self.subdivision_index[start:stop], dtype=np.int64
            ),
            start_ms=new_start,
            end_ms=new_end,
        )


@dataclass
class ChartGrid:
    """Chart states/kinematics aligned to a BeatGrid."""

    grid: BeatGrid
    states: np.ndarray          # [T,4] int8
    onset_mask: np.ndarray      # [T,4] bool (tap or LN head)
    release_mask: np.ndarray    # [T,4] bool (LN tail)
    presence_mask: np.ndarray   # [T,4] bool (any non-empty state)
    snap_error_ms: np.ndarray   # [T,4] float32 (note_time - grid_time)
    kin: np.ndarray             # [T,24] float32

    def __len__(self) -> int:
        return int(self.states.shape[0])

    @property
    def num_steps(self) -> int:
        """Number of grid steps T."""
        return int(self.states.shape[0])

    @property
    def num_bars(self) -> int:
        """Number of bars covered by the underlying grid."""
        return self.grid.num_bars

    def slice(self, start: int, stop: int) -> "ChartGrid":
        """Return a contiguous crop of this representation."""
        n = len(self)
        start = int(min(max(start, 0), n))
        stop = int(min(max(stop, start), n))
        return ChartGrid(
            grid=self.grid.slice(start, stop),
            states=np.ascontiguousarray(self.states[start:stop], dtype=np.int8),
            onset_mask=np.ascontiguousarray(self.onset_mask[start:stop], dtype=bool),
            release_mask=np.ascontiguousarray(self.release_mask[start:stop], dtype=bool),
            presence_mask=np.ascontiguousarray(self.presence_mask[start:stop], dtype=bool),
            snap_error_ms=np.ascontiguousarray(
                self.snap_error_ms[start:stop], dtype=np.float32
            ),
            kin=np.ascontiguousarray(self.kin[start:stop], dtype=np.float32),
        )


# ---------------------------------------------------------------------------
# Small parsing helpers
# ---------------------------------------------------------------------------
def _read_text_file(path: Path) -> str:
    """Read an .osu file tolerantly (BOM, CRLF, legacy encodings)."""
    for encoding in ("utf-8-sig", "utf-8", "cp932"):
        try:
            return path.read_text(encoding=encoding)
        except UnicodeDecodeError:
            continue
    # Last resort: never fail on a single undecodable byte.
    return path.read_text(encoding="utf-8", errors="replace")


def _split_sections(text: str) -> dict[str, list[str]]:
    """Split the .osu body into {section_name: [non-empty line, ...]}.

    Lines before the first [Section] header and // comments are ignored,
    matching osu!'s tolerant reader.
    """
    sections: dict[str, list[str]] = {}
    current: str | None = None
    for raw_line in text.splitlines():
        line = raw_line.strip().lstrip("\ufeff")
        if not line or line.startswith("//"):
            continue
        if line.startswith("[") and line.endswith("]"):
            current = line[1:-1].strip()
            sections.setdefault(current, [])
            continue
        if current is not None:
            sections.setdefault(current, []).append(line)
    return sections


def _find_section(sections: dict[str, list[str]], name: str) -> list[str]:
    """Case-insensitive section lookup with an empty-list fallback."""
    if name in sections:
        return sections[name]
    lowered = name.lower()
    for key, lines in sections.items():
        if key.lower() == lowered:
            return lines
    return []


def _pairs(lines: Sequence[str]) -> dict[str, str]:
    """Parse key: value lines into a dict (later duplicates win)."""
    out: dict[str, str] = {}
    for line in lines:
        if ":" not in line:
            continue
        key, value = line.split(":", 1)
        key = key.strip()
        if not key:
            continue
        out[key] = value.strip()
    return out


def _pick(pairs: dict[str, str], *names: str, default: str = "") -> str:
    """Case-insensitive lookup of the first non-empty candidate key."""
    if not pairs:
        return default
    lowered = {key.lower(): value for key, value in pairs.items()}
    for name in names:
        value = lowered.get(name.lower())
        if value:
            return value
    return default


def _parse_float(value: str | None, default: float | None = None) -> float | None:
    """Tolerant float parser; returns default on bad/non-finite input."""
    if value is None:
        return default
    try:
        parsed = float(value)
    except (TypeError, ValueError):
        return default
    if not math.isfinite(parsed):
        return default
    return parsed


def _parse_int(value: str | None, default: int | None = None) -> int | None:
    """Tolerant int parser (accepts float-looking strings)."""
    parsed = _parse_float(value, None)
    if parsed is None:
        return default
    return int(round(parsed))


# ---------------------------------------------------------------------------
# .osu section parsers
# ---------------------------------------------------------------------------
def _parse_timing_points(lines: Sequence[str]) -> list[TimingPoint]:
    """Parse the [TimingPoints] section, skipping malformed lines.

    osu! line format::

        time,beatLength,meter,sampleSet,sampleIndex,volume,uninherited,effects

    A negative beatLength encodes an inherited (green) point with
    sv = -100 / beatLength.  The sign is authoritative when it disagrees with
    the uninherited column (seen in the wild); a zero beat length is malformed
    and skipped.
    """
    points: list[TimingPoint] = []
    for line in lines:
        fields = [field.strip() for field in line.split(",")]
        if len(fields) < 2:
            continue
        time_ms = _parse_float(fields[0])
        beat_length = _parse_float(fields[1])
        if time_ms is None or beat_length is None or beat_length == 0.0:
            continue  # malformed line -> tolerate and drop
        meter = _parse_int(fields[2], 4) if len(fields) > 2 else 4
        if meter is None or meter < 1:
            meter = 4
        effects = _parse_int(fields[7], 0) if len(fields) > 7 else 0
        if effects is None:
            effects = 0
        if beat_length > 0.0:
            # Red / uninherited point: defines the beat length from here on.
            uninherited = True
            beat_len_ms = float(beat_length)
            sv_multiplier = 1.0
        else:
            # Green / inherited point: only changes scroll velocity.
            uninherited = False
            beat_len_ms = 0.0
            sv_multiplier = -100.0 / float(beat_length)
            if not math.isfinite(sv_multiplier) or sv_multiplier <= 0.0:
                sv_multiplier = 1.0
            sv_multiplier = float(np.clip(sv_multiplier, 1e-3, 1000.0))
        points.append(
            TimingPoint(
                time_ms=float(time_ms),
                beat_length_ms=beat_len_ms,
                meter=int(meter),
                uninherited=uninherited,
                sv_multiplier=sv_multiplier,
                effects=int(effects),
            )
        )
    # Chronologically sorted; Python's sort is stable so equal-time points keep
    # their file order (a red point keeps precedence when it appears first).
    points.sort(key=lambda point: point.time_ms)
    return points


def _parse_hit_objects(lines: Sequence[str]) -> list[HitObject]:
    """Parse the [HitObjects] section, skipping malformed lines.

    osu!mania line format::

        x,y,time,type,hitSound,endTime:hitSample,...
    """
    objects: list[HitObject] = []
    for line in lines:
        fields = [field.strip() for field in line.split(",")]
        if len(fields) < 5:
            continue
        x = _parse_float(fields[0])
        time_ms = _parse_float(fields[2])
        type_id = _parse_int(fields[3])
        if x is None or time_ms is None or type_id is None:
            continue
        # osu!mania columns are encoded on a 512 px wide field: x=64,192,320,448.
        column = int(math.floor(x * float(NUM_COLUMNS) / 512.0))
        column = min(max(column, 0), NUM_COLUMNS - 1)
        hit_sound = _parse_int(fields[4], 0)
        if hit_sound is None:
            hit_sound = 0
        end_time_ms: float | None = None
        if (type_id & 128) and len(fields) >= 6:   # bit 7 -> hold note
            end_time = _parse_float(fields[5].split(":", 1)[0])
            if end_time is not None and end_time > float(time_ms) + 1e-6:
                end_time_ms = float(end_time)
        objects.append(
            HitObject(
                time_ms=float(time_ms),
                column=int(column),
                end_time_ms=end_time_ms,
                hit_sound=int(hit_sound),
            )
        )
    # Chronologically sorted (stable, so simultaneous notes keep file order).
    objects.sort(key=lambda obj: obj.time_ms)
    return objects


def _parse_osu_text(text: str, path: str, require_4k: bool) -> OsuManiaChart:
    """Internal parser shared by parse_osu_text / parse_osu_file."""
    sections = _split_sections(text)
    general = _pairs(_find_section(sections, "General"))
    metadata = _pairs(_find_section(sections, "Metadata"))
    difficulty = _pairs(_find_section(sections, "Difficulty"))

    mode = _parse_int(_pick(general, "Mode", default=""), None)
    if require_4k and mode is not None and mode != _MANIA_GAME_MODE:
        raise ValueError(
            f"{path}: expected osu!mania chart (Mode={_MANIA_GAME_MODE}), got Mode={mode}"
        )

    cs = _parse_float(_pick(difficulty, "CircleSize", default=""), 4.0)
    if cs is None:
        cs = 4.0
    if require_4k and abs(float(cs) - 4.0) > 1e-6:
        raise ValueError(f"{path}: expected 4K chart (CircleSize=4), got CircleSize={cs}")

    od = _parse_float(_pick(difficulty, "OverallDifficulty", default=""), 5.0)
    hp = _parse_float(_pick(difficulty, "HPDrainRate", default=""), 5.0)
    stars = _parse_float(_pick(metadata, "Stars", "StarRating", default=""), None)
    if stars is None:
        stars = _parse_float(_pick(difficulty, "Stars", "StarRating", default=""), None)
    if stars is None:
        stars = _parse_float(_pick(general, "Stars", "StarRating", default=""), 0.0)
    if stars is None:
        stars = 0.0

    title = _pick(metadata, "TitleUnicode") or _pick(metadata, "Title")
    artist = _pick(metadata, "ArtistUnicode") or _pick(metadata, "Artist")
    creator = _pick(metadata, "Creator")
    version = _pick(metadata, "Version")
    audio_filename = _pick(general, "AudioFilename") or _pick(metadata, "AudioFilename")

    timing_points = _parse_timing_points(_find_section(sections, "TimingPoints"))
    hit_objects = _parse_hit_objects(_find_section(sections, "HitObjects"))

    # first_offset_ms is the earliest event of any kind; last_object_ms is the
    # last hit object end (taps: start).  Both fall back to 0.0 for empty charts.
    event_times: list[float] = [point.time_ms for point in timing_points]
    event_times.extend(obj.time_ms for obj in hit_objects)
    first_offset_ms = float(min(event_times)) if event_times else 0.0

    object_ends: list[float] = []
    for obj in hit_objects:
        if obj.is_ln and obj.end_time_ms is not None:
            object_ends.append(float(obj.end_time_ms))
        else:
            object_ends.append(float(obj.time_ms))
    if object_ends:
        last_object_ms = float(max(object_ends))
    elif timing_points:
        last_object_ms = float(max(point.time_ms for point in timing_points))
    else:
        last_object_ms = first_offset_ms
    duration_ms = max(0.0, last_object_ms - first_offset_ms)

    return OsuManiaChart(
        path=str(path),
        title=title,
        artist=artist,
        creator=creator,
        version=version,
        audio_filename=audio_filename,
        cs=float(cs),
        od=float(od if od is not None else 5.0),
        hp=float(hp if hp is not None else 5.0),
        stars=float(stars),
        timing_points=timing_points,
        hit_objects=hit_objects,
        first_offset_ms=first_offset_ms,
        last_object_ms=last_object_ms,
        duration_ms=duration_ms,
    )


def parse_osu_text(
    text: str, path: str = "<memory>", require_4k: bool = True
) -> OsuManiaChart:
    """Parse the textual content of an .osu file.

    Args:
        text: Full .osu file text.
        path: Source identifier stored on the resulting chart.
        require_4k: When True (default) reject charts whose Mode is present
            and not osu!mania, or whose CircleSize is present and not 4.

    Returns:
        A fully populated OsuManiaChart.
    """
    return _parse_osu_text(text, path=str(path), require_4k=bool(require_4k))


def parse_osu_file(path: str | Path, require_4k: bool = True) -> OsuManiaChart:
    """Parse an .osu file from disk.

    Raises:
        FileNotFoundError: if path does not exist.
        ValueError: if require_4k and the chart is not a 4K osu!mania chart.
    """
    file_path = Path(path)
    if not file_path.is_file():
        raise FileNotFoundError(f"osu chart not found: {file_path}")
    text = _read_text_file(file_path)
    return _parse_osu_text(text, path=str(file_path), require_4k=bool(require_4k))


# ---------------------------------------------------------------------------
# Timing / SV helpers
# ---------------------------------------------------------------------------
def _sorted_timing_points(
    timing_points: Sequence[TimingPoint],
) -> tuple[list[TimingPoint], list[TimingPoint]]:
    """Return (red_points, green_points) both sorted chronologically."""
    reds = [
        point
        for point in timing_points
        if point.uninherited and point.beat_length_ms > 1e-9
    ]
    greens = [point for point in timing_points if not point.uninherited]
    reds.sort(key=lambda point: point.time_ms)
    greens.sort(key=lambda point: point.time_ms)
    return reds, greens


def compute_sv_at(
    timing_points: Sequence[TimingPoint], time_ms: float
) -> tuple[float, float, float]:
    """Return (bpm, beat_length_ms, sv_multiplier) effective at time_ms.

    The beat length comes from the last uninherited point at or before the
    query time (the first red point extends backwards when the query is before
    the chart's first red line, mirroring osu!'s beat timeline).  The SV
    multiplier comes from the last inherited point at or before the query time,
    defaulting to 1.0.
    """
    query = float(time_ms)
    if not math.isfinite(query):
        query = 0.0
    reds, greens = _sorted_timing_points(timing_points)

    beat_length_ms = _DEFAULT_BEAT_LENGTH_MS
    bpm = _DEFAULT_BPM
    if reds:
        red_times = np.asarray([point.time_ms for point in reds], dtype=np.float64)
        index = int(np.searchsorted(red_times, query, side="right")) - 1
        chosen = reds[index] if index >= 0 else reds[0]
        candidate = float(chosen.beat_length_ms)
        if math.isfinite(candidate) and candidate > 1e-9:
            beat_length_ms = candidate
            bpm = 60000.0 / candidate

    sv_multiplier = 1.0
    if greens:
        green_times = np.asarray([point.time_ms for point in greens], dtype=np.float64)
        index = int(np.searchsorted(green_times, query, side="right")) - 1
        if index >= 0:
            candidate_sv = float(greens[index].sv_multiplier)
            if math.isfinite(candidate_sv) and candidate_sv > 0.0:
                sv_multiplier = candidate_sv

    return float(bpm), float(beat_length_ms), float(sv_multiplier)


def _sample_sv(greens: Sequence[TimingPoint], times_ms: np.ndarray) -> np.ndarray:
    """Sample the inherited SV multiplier at every grid time. Shape: [T] float32."""
    count = int(times_ms.shape[0])
    sv = np.ones(count, dtype=np.float32)
    if not greens or count == 0:
        return sv
    green_times = np.asarray([point.time_ms for point in greens], dtype=np.float64)
    green_values = np.asarray(
        [float(point.sv_multiplier) for point in greens], dtype=np.float64
    )
    index = np.searchsorted(green_times, times_ms, side="right") - 1
    valid = index >= 0
    if valid.any():
        values = green_values[np.clip(index, 0, green_values.size - 1)]
        values = np.where(np.isfinite(values) & (values > 0.0), values, 1.0)
        sv[valid] = values[valid].astype(np.float32)
    return sv


# ---------------------------------------------------------------------------
# Beat grid construction
# ---------------------------------------------------------------------------
def build_beat_grid(
    chart: OsuManiaChart,
    subdivision: int = GRID_SUBDIVISION,
    beats_per_bar: int = BEATS_PER_BAR,
    start_ms: float | None = None,
    end_ms: float | None = None,
    tail_padding_steps: int = 0,
) -> BeatGrid:
    """Build the 1/subdivision beat grid for chart.

    The grid is rebuilt from the red timing points; green points only modulate
    sv (and therefore effective_velocity).  See the module docstring for the
    exact start/end/delta semantics.

    Args:
        chart: Parsed chart.
        subdivision: Grid steps per beat (default 48).
        beats_per_bar: Beats per bar (default 4, i.e. 4/4).
        start_ms: Optional explicit grid start (snapped down to the grid).
        end_ms: Optional explicit grid end (inclusive).
        tail_padding_steps: Extra grid steps appended after end_ms.
    """
    subdivision = int(subdivision)
    beats_per_bar = int(beats_per_bar)
    if subdivision < 1:
        raise ValueError(f"subdivision must be >= 1, got {subdivision}")
    if beats_per_bar < 1:
        raise ValueError(f"beats_per_bar must be >= 1, got {beats_per_bar}")

    reds, greens = _sorted_timing_points(chart.timing_points)
    if not reds:
        # No red timing point at all: assume a constant 120 BPM from the first
        # event (deterministic fallback instead of crashing).
        anchor_fallback = float(chart.first_offset_ms)
        reds = [
            TimingPoint(
                time_ms=anchor_fallback,
                beat_length_ms=_DEFAULT_BEAT_LENGTH_MS,
                meter=beats_per_bar,
                uninherited=True,
                sv_multiplier=1.0,
                effects=0,
            )
        ]

    # Collapse red points sharing (almost) the same timestamp: the last one wins
    # and zero-length segments can never be created.
    collapsed: list[TimingPoint] = []
    for point in reds:
        if collapsed and abs(point.time_ms - collapsed[-1].time_ms) <= 1e-7:
            collapsed[-1] = point
        else:
            collapsed.append(point)
    reds = collapsed

    red_times = np.asarray([float(point.time_ms) for point in reds], dtype=np.float64)
    beat_lengths = np.asarray(
        [max(float(point.beat_length_ms), 1e-6) for point in reds], dtype=np.float64
    )
    step_lengths = beat_lengths / float(subdivision)          # [R] ms per grid step
    anchor = float(red_times[0])

    # Absolute beat index at the start of each red segment. Shape: [R]
    beat_starts = np.zeros(red_times.shape[0], dtype=np.float64)
    for index in range(1, red_times.shape[0]):
        beat_starts[index] = beat_starts[index - 1] + (
            red_times[index] - red_times[index - 1]
        ) / beat_lengths[index - 1]

    # --- resolve boundaries ------------------------------------------------
    start_boundary = chart.first_offset_ms if start_ms is None else float(start_ms)
    if not math.isfinite(start_boundary):
        start_boundary = float(chart.first_offset_ms)
    end_boundary = chart.last_object_ms if end_ms is None else float(end_ms)
    if not math.isfinite(end_boundary):
        end_boundary = float(chart.last_object_ms)
    if end_boundary < start_boundary:
        end_boundary = start_boundary
    padding_steps = max(int(tail_padding_steps), 0)
    if padding_steps > 0:
        seg_index = int(np.searchsorted(red_times, end_boundary, side="right")) - 1
        seg_index = min(max(seg_index, 0), step_lengths.size - 1)
        end_boundary = end_boundary + padding_steps * float(step_lengths[seg_index])

    # --- generate grid steps ----------------------------------------------
    times_chunks: list[np.ndarray] = []
    seg_chunks: list[np.ndarray] = []
    k_chunks: list[np.ndarray] = []
    total_steps = 0

    def _append_chunk(segment_index: int, ks: np.ndarray) -> bool:
        """Append one vectorised run of grid steps. Returns False when capped."""
        nonlocal total_steps
        if ks.size == 0 or total_steps >= _MAX_GRID_STEPS:
            return total_steps < _MAX_GRID_STEPS
        remaining = _MAX_GRID_STEPS - total_steps
        if ks.size > remaining:
            ks = ks[:remaining]
        base = float(red_times[segment_index])
        step = float(step_lengths[segment_index])
        times_chunks.append(base + ks.astype(np.float64) * step)   # [n] float64 ms
        seg_chunks.append(np.full(ks.size, segment_index, dtype=np.int64))  # [n]
        k_chunks.append(ks.astype(np.int64))                       # [n]
        total_steps += int(ks.size)
        return total_steps < _MAX_GRID_STEPS

    # Backward extension of the first segment when the chart starts before its
    # first red timing point (osu! extends the first beat length backwards).
    if start_boundary < anchor - _SNAP_EPS_MS:
        k_first = int(math.floor((start_boundary - anchor) / step_lengths[0]))
        k_first = max(k_first, -_MAX_GRID_STEPS)
        _append_chunk(0, np.arange(k_first, 0, dtype=np.int64))

    # Forward generation over the red segments.
    i_start = int(np.searchsorted(red_times, start_boundary, side="right")) - 1
    if i_start < 0:
        i_start = 0
        k_from = 0
    else:
        k_from = int(
            math.floor(
                (start_boundary - float(red_times[i_start])) / step_lengths[i_start]
            )
        )
        k_from = max(k_from, 0)

    for seg_index in range(i_start, red_times.shape[0]):
        if total_steps >= _MAX_GRID_STEPS:
            break
        segment_start = float(red_times[seg_index])
        step = float(step_lengths[seg_index])
        if seg_index > i_start:
            k_from = 0
        if segment_start > end_boundary + _SNAP_EPS_MS:
            break
        # Last admissible k inside this segment, limited by the next red point
        # (exclusive) and by the grid end boundary (inclusive).
        if seg_index + 1 < red_times.shape[0]:
            span = float(red_times[seg_index + 1]) - segment_start
            k_cap_next = int(math.ceil(span / step - 1e-9)) - 1
        else:
            k_cap_next = None
        k_cap_end = int(math.floor((end_boundary - segment_start) / step + 1e-9))
        k_last = k_cap_end if k_cap_next is None else min(k_cap_next, k_cap_end)
        if k_last < k_from:
            continue
        ks = np.arange(k_from, k_last + 1, dtype=np.int64)   # [n] int64 step index
        if not _append_chunk(seg_index, ks):
            break

    # Guarantee at least two grid steps, and append one sentinel step strictly
    # after the grid end so that every event (including the last note) has a
    # well defined nearest step inside the grid.
    if not times_chunks:
        anchor_step = float(step_lengths[0])
        times_chunks.append(np.asarray([anchor, anchor + anchor_step], dtype=np.float64))
        seg_chunks.append(np.asarray([0, 0], dtype=np.int64))
        k_chunks.append(np.asarray([0, 1], dtype=np.int64))
        total_steps = 2
    elif total_steps < _MAX_GRID_STEPS:
        last_seg = int(seg_chunks[-1][-1])
        last_k = int(k_chunks[-1][-1])
        last_time = float(times_chunks[-1][-1])
        next_time = last_time + float(step_lengths[last_seg])
        if (
            last_seg + 1 < red_times.shape[0]
            and float(red_times[last_seg + 1]) < next_time - _SNAP_EPS_MS
        ):
            # Snap the sentinel step to the next red point rather than
            # overshooting it with the previous segment's spacing.
            times_chunks.append(
                np.asarray([float(red_times[last_seg + 1])], dtype=np.float64)
            )
            seg_chunks.append(np.asarray([last_seg + 1], dtype=np.int64))
            k_chunks.append(np.asarray([0], dtype=np.int64))
        else:
            times_chunks.append(np.asarray([next_time], dtype=np.float64))
            seg_chunks.append(np.asarray([last_seg], dtype=np.int64))
            k_chunks.append(np.asarray([last_k + 1], dtype=np.int64))

    times_ms = np.concatenate(times_chunks).astype(np.float64)   # [T] float64 ms
    segment_index = np.concatenate(seg_chunks).astype(np.int64)  # [T] int64
    step_index = np.concatenate(k_chunks).astype(np.int64)       # [T] int64

    # Defensive monotonicity enforcement (keeps the first occurrence).
    if times_ms.size > 1:
        keep = np.concatenate(([True], np.diff(times_ms) > _SNAP_EPS_MS)).astype(bool)
        if not keep.all():
            times_ms = times_ms[keep]
            segment_index = segment_index[keep]
            step_index = step_index[keep]

    count = int(times_ms.shape[0])
    beat_pos = beat_starts[segment_index] + step_index.astype(np.float64) / float(
        subdivision
    )   # [T] float64 absolute beat index

    # --- per-step metrical arrays -----------------------------------------
    beat_len_step = beat_lengths[segment_index].astype(np.float32)          # [T] f32
    bpm_step = (60000.0 / beat_lengths[segment_index]).astype(np.float32)   # [T] f32
    sv_step = _sample_sv(greens, times_ms)                                  # [T] f32
    effective_velocity = (bpm_step * sv_step).astype(np.float32)            # [T] f32

    # Integer grid-step index relative to the anchor: j = round(beat_pos * sub).
    steps_per_bar = subdivision * beats_per_bar
    beat_step_index = np.rint(beat_pos * float(subdivision)).astype(np.int64)  # [T]
    bar_index = np.floor_divide(beat_step_index, steps_per_bar).astype(np.int64)  # [T]
    subdivision_index = (
        beat_step_index - bar_index * steps_per_bar
    ).astype(np.int64)                                                   # [T] 0..191
    bar_phase = (
        subdivision_index.astype(np.float64) / float(steps_per_bar)
    ).astype(np.float32)                                                 # [T] [0,1)

    # Beat-phase classes: offset inside the beat expressed as 1/d of a beat.
    offset_in_beat = np.mod(subdivision_index, subdivision).astype(np.int64)  # [T]
    phase_id = np.full(count, PHASE_OTHER, dtype=np.int64)                   # [T]
    for denominator, phase_class in _PHASE_DENOMINATORS:
        mask = ((offset_in_beat * denominator) % subdivision == 0) & (
            phase_id == PHASE_OTHER
        )
        phase_id[mask] = phase_class

    phase_angle = 2.0 * math.pi * bar_phase.astype(np.float64)               # [T]
    phase_sin = np.sin(phase_angle).astype(np.float32)                       # [T] f32
    phase_cos = np.cos(phase_angle).astype(np.float32)                       # [T] f32

    # --- delta_ms: backward difference, first entry = local step ----------
    delta_ms = np.empty(count, dtype=np.float64)                             # [T] f64
    if count > 0:
        delta_ms[0] = float(beat_len_step[0]) / float(subdivision)
        if count > 1:
            delta_ms[1:] = np.diff(times_ms)

    return BeatGrid(
        times_ms=times_ms,
        delta_ms=delta_ms,
        beat_len_ms=beat_len_step,
        bpm=bpm_step,
        sv=sv_step,
        effective_velocity=effective_velocity,
        beat_pos=beat_pos,
        bar_index=bar_index,
        bar_phase=bar_phase,
        phase_id=phase_id,
        phase_sin=phase_sin,
        phase_cos=phase_cos,
        subdivision_index=subdivision_index,
        start_ms=float(times_ms[0]) if count else float(start_boundary),
        end_ms=float(times_ms[-1]) if count else float(start_boundary),
    )


# ---------------------------------------------------------------------------
# Chart -> grid alignment
# ---------------------------------------------------------------------------
def _nearest_step_index(times_ms: np.ndarray, time_ms: float) -> tuple[int, float]:
    """Closest grid step to time_ms; returns (index, error_ms).

    error_ms = time_ms - grid_time (positive when the note is late relative to
    the snapped step).
    """
    count = int(times_ms.shape[0])
    if count == 0:
        return 0, 0.0
    index = int(np.searchsorted(times_ms, time_ms, side="left"))
    if index <= 0:
        index = 0
    elif index >= count:
        index = count - 1
    else:
        before = index - 1
        if abs(float(times_ms[before]) - time_ms) <= abs(
            float(times_ms[index]) - time_ms
        ):
            index = before
    return index, float(time_ms - float(times_ms[index]))


def align_chart_to_grid(
    chart: OsuManiaChart,
    grid: BeatGrid,
    tolerance_ms: float | None = None,
    compute_kinematics: bool = True,
) -> ChartGrid:
    """Rasterise chart hit objects onto grid.

    Snap rule: every note endpoint (start for taps, start+end for LNs) is
    assigned to its closest grid step.  When several events land on the same
    (step, column) cell the priority is tail (4) > head (2) > tap (1); a long
    note whose head and tail snap to the same step keeps only the head (state 2)
    as required by CONTRACTS.md.  Cells strictly between a head and a tail
    become LN body (state 3) only when no endpoint/onset occupies them.

    Args:
        chart: Parsed chart.
        grid: Beat grid returned by build_beat_grid.
        tolerance_ms: When not None, notes whose endpoints are farther than
            this from their snapped step are dropped entirely.
        compute_kinematics: When False, kin is returned as zeros.
    """
    times_ms = np.asarray(grid.times_ms, dtype=np.float64).reshape(-1)  # [T]
    count = int(times_ms.shape[0])
    states = np.zeros((count, NUM_COLUMNS), dtype=np.int8)              # [T,4] int8
    snap_error = np.zeros((count, NUM_COLUMNS), dtype=np.float32)       # [T,4] f32
    claimed = np.zeros((count, NUM_COLUMNS), dtype=np.int8)             # [T,4] int8
    tolerance = None if tolerance_ms is None else float(tolerance_ms)

    ln_spans: list[tuple[int, int, int]] = []   # (head_step, tail_step, column)

    for obj in chart.hit_objects:
        column = int(min(max(int(obj.column), 0), NUM_COLUMNS - 1))
        head_step, head_error = _nearest_step_index(times_ms, float(obj.time_ms))
        if tolerance is not None and abs(head_error) > tolerance:
            continue
        if obj.is_ln and obj.end_time_ms is not None:
            tail_step, tail_error = _nearest_step_index(times_ms, float(obj.end_time_ms))
            if tolerance is not None and abs(tail_error) > tolerance:
                continue
            # Signed head claim (state 2 = LN head).
            if claimed[head_step, column] < STATE_LN_HEAD:
                claimed[head_step, column] = STATE_LN_HEAD
                states[head_step, column] = STATE_LN_HEAD
                snap_error[head_step, column] = np.float32(head_error)
            if tail_step > head_step:
                # Signed tail claim (state 4 = LN tail, highest priority).
                if claimed[tail_step, column] < STATE_LN_TAIL:
                    claimed[tail_step, column] = STATE_LN_TAIL
                    states[tail_step, column] = STATE_LN_TAIL
                    snap_error[tail_step, column] = np.float32(tail_error)
                ln_spans.append((head_step, tail_step, column))
            # head_step == tail_step (or a nonsensical reversed snap) keeps the
            # head state only.
        else:
            if claimed[head_step, column] < STATE_TAP:
                claimed[head_step, column] = STATE_TAP
                states[head_step, column] = STATE_TAP
                snap_error[head_step, column] = np.float32(head_error)

    # Fill LN bodies (state 3) into cells that no endpoint/onset occupies.
    for head_step, tail_step, column in ln_spans:
        body_start = head_step + 1
        body_stop = tail_step            # exclusive: tail itself stays state 4
        if body_stop <= body_start:
            continue
        free = states[body_start:body_stop, column] == STATE_EMPTY
        if free.any():
            body_indices = np.flatnonzero(free) + body_start
            states[body_indices, column] = STATE_LN_BODY

    onset_mask = (states == STATE_TAP) | (states == STATE_LN_HEAD)   # [T,4] bool
    release_mask = states == STATE_LN_TAIL                           # [T,4] bool
    presence_mask = states != STATE_EMPTY                            # [T,4] bool

    if compute_kinematics:
        kin = compute_kinematic_features(grid, states, subdivision=GRID_SUBDIVISION)
    else:
        kin = np.zeros((count, 24), dtype=np.float32)

    return ChartGrid(
        grid=grid,
        states=states,
        onset_mask=onset_mask,
        release_mask=release_mask,
        presence_mask=presence_mask,
        snap_error_ms=snap_error,
        kin=kin,
    )


# ---------------------------------------------------------------------------
# 24-dimensional kinematic features (CONTRACTS.md section 1.1)
# ---------------------------------------------------------------------------
def compute_kinematic_features(
    grid: BeatGrid, states: np.ndarray, subdivision: int = GRID_SUBDIVISION
) -> np.ndarray:
    """Compute the exact [T,24] kinematic layout of CONTRACTS.md section 1.1.

    Layout (all float32, finite, clipped to [0,1]):

    ====== ============================================================
    slice  meaning
    ====== ============================================================
    0:4    column IOI: time since previous onset in that column, clipped
           to [0,1000] / 1000 (continuous in time; 0 before first onset)
    4:8    jack tension at active onsets: 1[S in {1,2}] * exp(-gap/90)
    8:12   LN release collision risk at LN tails:
           max(0, 1 - gap_to_next_same_column_onset / 1000); 0 elsewhere
    12     cross-hand load:
           (min(left_press,right_press) + min(left_release,right_release)) / 4
    13:17  chord size one-hot for sizes 1,2,3,4 (all zero for size 0)
    17     trill / alternating single-note topology flag
    18     roll / staircase topology flag
    19     handstream / two-hand synchronised-chord flag
    20     LN tail followed quickly (<=250 ms) by another note in the column
    21     BPM / 300 clipped to [0,1]
    22     SV multiplier / 10 clipped to [0,1]
    23     BPM * SV / 3000 clipped to [0,1]
    ====== ============================================================

    Args:
        grid: Beat grid supplying times / bpm / sv.
        states: [T,4] integer state array (as produced by align_chart_to_grid).
        subdivision: Grid steps per beat (validated; kept for API symmetry).

    Returns:
        [T,24] float32 array.
    """
    state_array = np.asarray(states)
    if state_array.ndim != 2 or state_array.shape[1] != NUM_COLUMNS:
        raise ValueError(
            f"states must have shape [T,{NUM_COLUMNS}], got {state_array.shape}"
        )
    count = int(state_array.shape[0])
    times_ms = np.asarray(grid.times_ms, dtype=np.float64).reshape(-1)  # [T]
    if times_ms.shape[0] != count:
        raise ValueError(
            f"grid/states length mismatch: {times_ms.shape[0]} vs {count}"
        )
    features = np.zeros((count, 24), dtype=np.float32)                 # [T,24] f32
    if count == 0:
        return features
    if int(subdivision) < 1:
        raise ValueError(f"subdivision must be >= 1, got {subdivision}")

    press = (state_array == STATE_TAP) | (state_array == STATE_LN_HEAD)  # [T,4]
    release = state_array == STATE_LN_TAIL                               # [T,4]
    step_positions = np.arange(count, dtype=np.int64)                    # [T]

    # --- [0:4] column inter-onset intervals (continuous in time) ----------
    for column in range(NUM_COLUMNS):
        press_rows = np.flatnonzero(press[:, column])                    # [n_press]
        if press_rows.size == 0:
            continue
        # For every step, index of the last onset row at or before it.
        previous_pos = np.searchsorted(press_rows, step_positions, side="left") - 1
        has_previous = previous_pos >= 0
        safe_prev = np.clip(previous_pos, 0, press_rows.size - 1)
        previous_rows = press_rows[safe_prev]                            # [T]
        gaps_ms = times_ms - times_ms[previous_rows]                     # [T]
        ioi = np.clip(gaps_ms, 0.0, 1000.0) / 1000.0                     # [T] [0,1]
        features[:, column] = np.where(has_previous, ioi, 0.0).astype(np.float32)

    # --- [4:8] jack tension at active onsets ------------------------------
    for column in range(NUM_COLUMNS):
        press_rows = np.flatnonzero(press[:, column])
        if press_rows.size == 0:
            continue
        gaps = np.full(press_rows.size, np.inf, dtype=np.float64)        # [n_press]
        if press_rows.size > 1:
            gaps[1:] = times_ms[press_rows[1:]] - times_ms[press_rows[:-1]]
        jack = np.clip(np.exp(-gaps / 90.0), 0.0, 1.0)                   # [n_press]
        features[press_rows, 4 + column] = jack.astype(np.float32)

    # --- [8:12] LN release collision risk at tails ------------------------
    for column in range(NUM_COLUMNS):
        release_rows = np.flatnonzero(release[:, column])                # [n_tail]
        press_rows = np.flatnonzero(press[:, column])                    # [n_press]
        if release_rows.size == 0 or press_rows.size == 0:
            continue
        next_pos = np.searchsorted(press_rows, release_rows, side="right")  # [n_tail]
        has_next = next_pos < press_rows.size
        risk = np.zeros(release_rows.size, dtype=np.float64)             # [n_tail]
        if has_next.any():
            gaps = (
                times_ms[press_rows[next_pos[has_next]]]
                - times_ms[release_rows[has_next]]
            )
            risk[has_next] = np.clip(1.0 - np.clip(gaps, 0.0, None) / 1000.0, 0.0, 1.0)
        features[release_rows, 8 + column] = risk.astype(np.float32)

    # --- [12] cross-hand load, [13:17] chord size one-hot -----------------
    press_left = press[:, :2].sum(axis=1, dtype=np.int64)        # [T] counts 0..2
    press_right = press[:, 2:].sum(axis=1, dtype=np.int64)       # [T]
    release_left = release[:, :2].sum(axis=1, dtype=np.int64)    # [T]
    release_right = release[:, 2:].sum(axis=1, dtype=np.int64)   # [T]
    cross_hand = (
        np.minimum(press_left, press_right) + np.minimum(release_left, release_right)
    ) / 4.0
    features[:, 12] = np.clip(cross_hand, 0.0, 1.0).astype(np.float32)
    chord_size = press_left + press_right                        # [T] 0..4
    for size in range(1, 5):
        features[:, 12 + size] = (chord_size == size).astype(np.float32)

    # --- [17:20] topology flags ------------------------------------------
    event_steps = np.flatnonzero(chord_size > 0)                 # [n_events]
    event_columns = [
        tuple(int(column) for column in np.flatnonzero(press[step]))
        for step in event_steps
    ]
    for event_index, step in enumerate(event_steps):
        columns = event_columns[event_index]
        # [19] handstream: simultaneous press covering both hands.
        if len(columns) >= 2:
            has_left = any(column < 2 for column in columns)
            has_right = any(column >= 2 for column in columns)
            if has_left and has_right:
                features[step, 19] = 1.0
        # [17]/[18] need three consecutive single-note onsets.
        if len(columns) != 1 or event_index < 2:
            continue
        current_column = columns[0]
        if len(event_columns[event_index - 1]) != 1:
            continue
        if len(event_columns[event_index - 2]) != 1:
            continue
        previous_column = event_columns[event_index - 1][0]
        older_column = event_columns[event_index - 2][0]
        if current_column != previous_column and current_column == older_column:
            features[step, 17] = 1.0          # trill / alternating hand pattern
        delta_recent = current_column - previous_column
        delta_older = previous_column - older_column
        if abs(delta_recent) == 1 and delta_recent == delta_older:
            features[step, 18] = 1.0          # roll / staircase in one direction

    # --- [20] LN tail followed quickly by another note in the column ------
    for column in range(NUM_COLUMNS):
        release_rows = np.flatnonzero(release[:, column])                # [n_tail]
        press_rows = np.flatnonzero(press[:, column])                    # [n_press]
        if release_rows.size == 0 or press_rows.size == 0:
            continue
        next_pos = np.searchsorted(press_rows, release_rows, side="right")  # [n_tail]
        has_next = next_pos < press_rows.size
        if not has_next.any():
            continue
        tail_rows = release_rows[has_next]                               # [n_tail_valid]
        gaps = times_ms[press_rows[next_pos[has_next]]] - times_ms[tail_rows]
        fast_tails = tail_rows[gaps <= 250.0]
        if fast_tails.size:
            features[fast_tails, 20] = 1.0

    # --- [21:24] tempo / SV descriptors ----------------------------------
    bpm = np.asarray(grid.bpm, dtype=np.float64).reshape(-1)             # [T]
    sv = np.asarray(grid.sv, dtype=np.float64).reshape(-1)               # [T]
    features[:, 21] = np.clip(bpm / 300.0, 0.0, 1.0).astype(np.float32)
    features[:, 22] = np.clip(sv / 10.0, 0.0, 1.0).astype(np.float32)
    features[:, 23] = np.clip(bpm * sv / 3000.0, 0.0, 1.0).astype(np.float32)

    # --- finite / range guard --------------------------------------------
    features = np.nan_to_num(features, nan=0.0, posinf=1.0, neginf=0.0)
    np.clip(features, 0.0, 1.0, out=features)
    return features.astype(np.float32, copy=False)


# ---------------------------------------------------------------------------
# Convenience pipeline
# ---------------------------------------------------------------------------
def build_chart_representation(
    chart: OsuManiaChart,
    subdivision: int = GRID_SUBDIVISION,
    beats_per_bar: int = BEATS_PER_BAR,
    max_seq_len: int | None = None,
) -> tuple[BeatGrid, ChartGrid]:
    """Build (BeatGrid, ChartGrid) in one call.

    When max_seq_len is given and the grid is longer, a centered crop aligned to
    a bar boundary (when one is available) is returned.  Bar indices are
    absolute (they keep the original timeline); only the step arrays are
    cropped.
    """
    grid = build_beat_grid(
        chart, subdivision=subdivision, beats_per_bar=beats_per_bar
    )
    chart_grid = align_chart_to_grid(chart, grid)
    total = len(grid)
    if max_seq_len is not None:
        limit = int(max_seq_len)
        if limit > 0 and total > limit:
            crop_start = max(0, (total - limit) // 2)
            # Prefer a bar-aligned crop start so bar-level features stay clean.
            aligned = max(0, crop_start - int(grid.subdivision_index[crop_start]))
            if aligned + limit <= total:
                crop_start = aligned
            crop_start = int(min(max(crop_start, 0), total - limit))
            return grid.slice(crop_start, crop_start + limit), chart_grid.slice(
                crop_start, crop_start + limit
            )
    return grid, chart_grid
