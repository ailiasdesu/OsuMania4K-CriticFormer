"""Dual-stream (percussive / harmonic) audio feature extraction.

Implements CONTRACTS.md section 2.

Pipeline
--------
1. Load + downmix + resample every input to 22050 Hz mono (float32).
2. HPSS with librosa.effects.hpss(y, margin=(1.0, 5.0)) -> percussive / harmonic
   waveforms.  The analysis region is trimmed to the last grid step + 250 ms so
   long intros/outros do not slow extraction down.
3. 64-band log-mel (n_fft=1024, hop=128) of the percussive stream with a
   per-track relative-dB normalisation and max-pooling into each grid window.
4. 8-band percussive onset envelope (positive log-mel flux, 8 mel groups),
   4 first-difference dims and 4 second-difference dims -> perc [T,80].
5. Harmonic stream: 64-band log-mel mean-pooled + 12-bin CQT chroma mean-pooled
   + 8 energy dims (RMS mean, RMS max, spectral centroid, spectral flux, ZCR,
   spectral rolloff, spectral flatness, is_break) -> harm [T,84].
6. audio [T,164] = concatenate(perc, harm) exactly.

Frame -> grid aggregation
-------------------------
Every frame-based feature has its own frame rate (mel/energy at hop=128,
chroma at hop=512) and its own frame timestamps.  A grid step t owns the
window [times_ms[t], times_ms[t+1]) (the final step uses the median step as its
width).  Frames whose centre falls inside the window are pooled (percussive
mel/onset: max-pool, harmonic mel/chroma/energy: mean-pool).  When a window is
empty because the grid step is shorter than the hop (common above ~260 BPM) the
nearest frame is used if the window lies inside the analysed audio; windows
outside the analysed audio are zero and marked as breaks.

Fallbacks (finite-safe)
-----------------------
* missing/undecodable file -> deterministic zero features, is_break=True,
  rms_db=DB_FLOOR, unless config strict_audio=True (then raise).
* empty waveform / empty grid -> zero arrays with the correct trailing dims.
* any stage failure (HPSS, mel, CQT) -> that stage falls back to zeros / the
  other stream instead of raising; all outputs are clipped to [0,1] and
  nan/inf-free.
"""

from __future__ import annotations

import math
import warnings
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np

try:  # torchaudio drives the (GPU accelerated) mel extraction
    import torch
    import torchaudio
    import torchaudio.functional as TAF
    import torchaudio.transforms as TAT

    _TORCH_AVAILABLE = True
except Exception:  # pragma: no cover - torch/torchaudio are required deps
    torch = None
    torchaudio = None
    TAF = None
    TAT = None
    _TORCH_AVAILABLE = False

import librosa

# ---------------------------------------------------------------------------
# Contract constants (CONTRACTS.md section 2 / configs/default_config.yaml)
# ---------------------------------------------------------------------------
SAMPLE_RATE: int = 22050
N_MELS: int = 64
N_FFT: int = 1024
HOP_LENGTH: int = 128
FMIN: float = 20.0
FMAX: float = 11025.0
PERC_DIM: int = 80
HARM_DIM: int = 84
AUDIO_DIM: int = 164
ONSET_BANDS: int = 8
CHROMA_BINS: int = 12
CHROMA_HOP: int = 512
ENERGY_DIM: int = 8
HPSS_MARGIN: tuple[float, float] = (1.0, 5.0)
SILENCE_RMS_DB: float = -40.0
BREAK_ONSET_THRESHOLD: float = 0.05
MEL_TOP_DB: float = 80.0
DB_FLOOR: float = -100.0
ANALYSIS_TAIL_MS: float = 250.0
_MEL_TRANSFORM_CACHE: dict[tuple[Any, ...], Any] = {}


# ---------------------------------------------------------------------------
# Dataclass
# ---------------------------------------------------------------------------
@dataclass
class AudioFeatureBundle:
    """Aligned audio feature tensors for one chart.

    perc / harm / audio are the dual-stream features consumed by the encoders,
    onset_env / rms_db / is_break are the low-level signals consumed by the
    accent / gate / anomaly losses.
    """

    perc: np.ndarray        # [T,80] float32
    harm: np.ndarray        # [T,84] float32
    audio: np.ndarray       # [T,164] float32 == concatenate(perc, harm)
    onset_env: np.ndarray   # [T] float32 normalized [0,1]
    rms_db: np.ndarray      # [T] float32 (mean RMS dB per grid window)
    is_break: np.ndarray    # [T] bool
    sample_rate: int
    duration_ms: float

    def __len__(self) -> int:
        """Number of grid steps T."""
        return int(self.perc.shape[0])

    @property
    def num_steps(self) -> int:
        """Number of grid steps T."""
        return int(self.perc.shape[0])

    def as_dict(self) -> dict[str, np.ndarray | float | int]:
        """Plain-dict view, convenient for caching / collation."""
        return {
            "perc": self.perc,
            "harm": self.harm,
            "audio": self.audio,
            "onset_env": self.onset_env,
            "rms_db": self.rms_db,
            "is_break": self.is_break,
            "sample_rate": np.int64(self.sample_rate),
            "duration_ms": np.float64(self.duration_ms),
        }

    def to_npz(self, path: str | Path) -> str:
        """Persist the bundle to a compressed .npz cache file."""
        target = Path(path)
        target.parent.mkdir(parents=True, exist_ok=True)
        np.savez_compressed(target, **self.as_dict())
        return str(target)

    @classmethod
    def from_npz(cls, path: str | Path) -> "AudioFeatureBundle":
        """Load a bundle previously written by to_npz()."""
        with np.load(Path(path), allow_pickle=False) as data:
            return cls(
                perc=np.ascontiguousarray(data["perc"], dtype=np.float32),
                harm=np.ascontiguousarray(data["harm"], dtype=np.float32),
                audio=np.ascontiguousarray(data["audio"], dtype=np.float32),
                onset_env=np.ascontiguousarray(data["onset_env"], dtype=np.float32),
                rms_db=np.ascontiguousarray(data["rms_db"], dtype=np.float32),
                is_break=np.ascontiguousarray(data["is_break"], dtype=bool),
                sample_rate=int(data["sample_rate"]),
                duration_ms=float(data["duration_ms"]),
            )


# ---------------------------------------------------------------------------
# Config / device / input helpers
# ---------------------------------------------------------------------------
def _cfg(config: dict | None, key: str, default: Any) -> Any:
    """Look up a config key in the whole config, its 'data' block or 'audio'."""
    if config is None:
        return default
    if not isinstance(config, dict):
        return default
    if config.get(key) is not None:
        return config[key]
    for section_name in ("data", "audio", "audio_extractor"):
        section = config.get(section_name)
        if isinstance(section, dict) and section.get(key) is not None:
            return section[key]
    return default


def _resolve_device(device: str | None, config: dict | None) -> str:
    """Resolve the mel-extraction device ('cuda' when available)."""
    requested = device if device is not None else _cfg(config, "audio_device", "auto")
    if requested is None:
        requested = "auto"
    requested = str(requested)
    if requested == "auto":
        if _TORCH_AVAILABLE and torch.cuda.is_available():
            return "cuda"
        return "cpu"
    if requested.startswith("cuda") and not (
        _TORCH_AVAILABLE and torch.cuda.is_available()
    ):
        return "cpu"
    return requested


def _resolve_times_ms(grid_or_times_ms: Any) -> np.ndarray:
    """Convert a BeatGrid / time array into a 1-D float64 array [T]."""
    if grid_or_times_ms is None:
        return np.zeros((0,), dtype=np.float64)
    times = getattr(grid_or_times_ms, "times_ms", grid_or_times_ms)
    try:
        array = np.asarray(times, dtype=np.float64).reshape(-1)
    except (TypeError, ValueError):
        return np.zeros((0,), dtype=np.float64)
    if array.size == 0:
        return np.zeros((0,), dtype=np.float64)
    array = np.nan_to_num(array, nan=0.0, posinf=0.0, neginf=0.0)
    return array.astype(np.float64, copy=False)


def _to_mono_numpy(waveform: Any) -> np.ndarray:
    """Normalise [N], [C,N] or [N,C] waveforms (torch/numpy) to mono float32 [N]."""
    if _TORCH_AVAILABLE and torch is not None and isinstance(waveform, torch.Tensor):
        tensor = waveform.detach().to("cpu")
        tensor = tensor.to(torch.float32)
        if not waveform.dtype.is_floating_point:
            tensor = tensor / 32768.0
        array = tensor.numpy()
    else:
        array = np.asarray(waveform)
        if array.dtype == np.int16 or array.dtype == np.int32:
            array = array.astype(np.float32) / 32768.0
        else:
            array = np.asarray(array, dtype=np.float32)
    if array.ndim == 0:
        array = array.reshape(1)
    if array.ndim == 2:
        # [C,N] when the first axis is small, otherwise [N,C].
        if array.shape[0] <= 8 and array.shape[0] < array.shape[1]:
            array = array.mean(axis=0)
        else:
            array = array.mean(axis=1)
    elif array.ndim > 2:
        array = array.reshape(-1)
    mono = np.asarray(array, dtype=np.float32).reshape(-1)
    mono = np.nan_to_num(mono, nan=0.0, posinf=0.0, neginf=0.0)
    return np.ascontiguousarray(mono, dtype=np.float32)


def _resample_mono(mono: np.ndarray, source_sr: int, target_sr: int) -> np.ndarray:
    """Resample a mono float32 waveform to target_sr."""
    if source_sr == target_sr or mono.size == 0:
        return mono
    try:
        resampled = librosa.resample(
            np.asarray(mono, dtype=np.float32),
            orig_sr=float(source_sr),
            target_sr=float(target_sr),
            res_type="soxr_hq",
        )
    except Exception:
        # Deterministic linear-interpolation fallback if soxr is unavailable.
        duration = mono.size / float(source_sr)
        target_length = max(int(round(duration * float(target_sr))), 1)
        source_positions = np.arange(target_length, dtype=np.float64) * (
            float(source_sr) / float(target_sr)
        )
        resampled = np.interp(
            source_positions, np.arange(mono.size, dtype=np.float64), mono
        )
    resampled = np.nan_to_num(
        np.asarray(resampled, dtype=np.float32), nan=0.0, posinf=0.0, neginf=0.0
    )
    return np.ascontiguousarray(resampled, dtype=np.float32)


def _load_audio_mono(audio_path: str | Path, target_sr: int) -> tuple[np.ndarray, float]:
    """Load an audio file as mono float32 at target_sr.

    Returns:
        (mono waveform [N] float32, duration in ms after resampling).

    Raises:
        RuntimeError: when every available decoder fails.
    """
    path = Path(audio_path)
    errors: list[str] = []

    if _TORCH_AVAILABLE and torchaudio is not None:
        try:
            wav, file_sr = torchaudio.load(str(path))
            mono = _to_mono_numpy(wav)
            mono = _resample_mono(mono, int(file_sr), int(target_sr))
            duration_ms = mono.size / float(target_sr) * 1000.0
            return mono, float(duration_ms)
        except Exception as exc:  # fall through to the next decoder
            errors.append(f"torchaudio: {exc}")

    try:
        import soundfile as sf

        data, file_sr = sf.read(str(path), dtype="float32", always_2d=True)
        mono = _to_mono_numpy(np.asarray(data, dtype=np.float32).T)
        mono = _resample_mono(mono, int(file_sr), int(target_sr))
        duration_ms = mono.size / float(target_sr) * 1000.0
        return mono, float(duration_ms)
    except Exception as exc:
        errors.append(f"soundfile: {exc}")

    try:
        y, file_sr = librosa.load(str(path), sr=int(target_sr), mono=True)
        mono = _to_mono_numpy(y)
        mono = _resample_mono(mono, int(file_sr), int(target_sr))
        duration_ms = mono.size / float(target_sr) * 1000.0
        return mono, float(duration_ms)
    except Exception as exc:
        errors.append(f"librosa: {exc}")

    raise RuntimeError(f"unable to decode audio file {path}: {'; '.join(errors)}")


# ---------------------------------------------------------------------------
# Frame-level feature primitives
# ---------------------------------------------------------------------------
def _mel_transform(sr: int, device: str) -> Any:
    """Build (and cache) a torchaudio MelSpectrogram transform on device."""
    key = (int(sr), N_FFT, HOP_LENGTH, N_MELS, float(FMIN), float(FMAX), str(device))
    cached = _MEL_TRANSFORM_CACHE.get(key)
    if cached is not None:
        return cached
    transform = TAT.MelSpectrogram(
        sample_rate=int(sr),
        n_fft=int(N_FFT),
        win_length=int(N_FFT),
        hop_length=int(HOP_LENGTH),
        f_min=float(FMIN),
        f_max=float(min(FMAX, sr / 2.0)),
        n_mels=int(N_MELS),
        power=2.0,
        center=True,
        pad_mode="reflect",
        norm="slaney",
        mel_scale="slaney",
    )
    transform = transform.to(device)
    transform.eval()
    _MEL_TRANSFORM_CACHE[key] = transform
    return transform


def _librosa_mel_power(waveform: np.ndarray, sr: int) -> np.ndarray:
    """CPU fallback mel power spectrogram (librosa). Returns [F, N_MELS]."""
    try:
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            mel = librosa.feature.melspectrogram(
                y=np.asarray(waveform, dtype=np.float32),
                sr=int(sr),
                n_fft=N_FFT,
                hop_length=HOP_LENGTH,
                win_length=N_FFT,
                n_mels=N_MELS,
                fmin=FMIN,
                fmax=float(min(FMAX, sr / 2.0)),
                power=2.0,
                center=True,
                norm="slaney",
                mel_scale="slaney",
            )
        # [N_MELS, F] -> [F, N_MELS]
        return np.ascontiguousarray(mel.T.astype(np.float32))
    except Exception:
        return np.zeros((0, N_MELS), dtype=np.float32)


def _torch_mel_power(waveform: np.ndarray, sr: int, device: str) -> np.ndarray:
    """Mel power spectrogram via torchaudio (GPU when available).

    Falls back to the librosa implementation if the torchaudio path fails for
    any reason (unknown device, unsupported OOM, etc.).

    Returns:
        [F, N_MELS] float32 power spectrogram.
    """
    if waveform.size == 0:
        return np.zeros((0, N_MELS), dtype=np.float32)
    if _TORCH_AVAILABLE and torch is not None and TAT is not None:
        try:
            transform = _mel_transform(sr, device)
            with torch.no_grad():
                tensor = torch.from_numpy(np.ascontiguousarray(waveform)).to(device)
                mel = transform(tensor)                       # [N_MELS, F] on device
                mel = mel.clamp_min_(0.0)                     # power >= 0
                array = mel.detach().to("cpu").to(torch.float32).numpy()
            # [N_MELS, F] -> [F, N_MELS]
            return np.ascontiguousarray(array.T, dtype=np.float32)
        except Exception:
            return _librosa_mel_power(waveform, sr)
    return _librosa_mel_power(waveform, sr)


def _mel_relative_db(mel_power: np.ndarray) -> np.ndarray:
    """Per-track relative log-mel in dB, peak-normalised. [F,64] -> [F,64]."""
    if mel_power.size == 0:
        return np.zeros_like(mel_power, dtype=np.float32)
    power = np.maximum(np.asarray(mel_power, dtype=np.float64), 1e-10)
    db = 10.0 * np.log10(power)                    # [F,64] absolute dB (ref 1.0)
    peak = float(db.max())
    if not math.isfinite(peak) or peak <= DB_FLOOR + 1e-6:
        return np.zeros_like(db, dtype=np.float32)
    relative = np.clip(db - peak, -MEL_TOP_DB, 0.0)  # [F,64] relative dB
    return np.ascontiguousarray(relative, dtype=np.float32)


def _mel_to_unit(relative_db: np.ndarray) -> np.ndarray:
    """Map relative dB in [-MEL_TOP_DB, 0] to [0,1]. [F,64] -> [F,64]."""
    if relative_db.size == 0:
        return np.zeros_like(relative_db, dtype=np.float32)
    normalised = (np.asarray(relative_db, dtype=np.float64) + MEL_TOP_DB) / MEL_TOP_DB
    return np.ascontiguousarray(np.clip(normalised, 0.0, 1.0), dtype=np.float32)


def _cqt_chroma(waveform: np.ndarray, sr: int) -> np.ndarray:
    """12-bin CQT chroma of the harmonic stream. Returns [Fc,12] float32 [0,1].

    Uses librosa.feature.chroma_cqt with bins_per_octave=12 (hop = CHROMA_HOP)
    so the result is a genuine CQT chroma rather than a plain STFT chroma.
    """
    if waveform.size < N_FFT:
        return np.zeros((0, CHROMA_BINS), dtype=np.float32)
    try:
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            chroma = librosa.feature.chroma_cqt(
                y=np.asarray(waveform, dtype=np.float32),
                sr=int(sr),
                hop_length=CHROMA_HOP,
                fmin=float(librosa.note_to_hz("C1")),
                bins_per_octave=CHROMA_BINS,
                n_chroma=CHROMA_BINS,
                n_octaves=7,
                norm=np.inf,
                threshold=0.0,
            )
        chroma = np.nan_to_num(
            np.asarray(chroma, dtype=np.float32), nan=0.0, posinf=0.0, neginf=0.0
        )
        # librosa returns [12, Fc] -> [Fc, 12]
        return np.ascontiguousarray(chroma.T)
    except Exception:
        return np.zeros((0, CHROMA_BINS), dtype=np.float32)


def _energy_features(
    waveform: np.ndarray, sr: int
) -> tuple[np.ndarray, np.ndarray]:
    """Frame-level energy descriptors.

    Returns:
        rms_db  [F] float32 absolute RMS dB (floor DB_FLOOR)
        extra   [F,7] float32: rms dB (for max pooling), centroid, rolloff,
                flatness, zcr, flux (all normalised to [0,1] later)
    """
    n_samples = int(waveform.size)
    if n_samples == 0:
        return np.zeros((0,), np.float32), np.zeros((0, 7), np.float32)
    try:
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            stft_mag = np.abs(
                librosa.stft(
                    y=np.asarray(waveform, dtype=np.float32),
                    n_fft=N_FFT,
                    hop_length=HOP_LENGTH,
                    win_length=N_FFT,
                    window="hann",
                    center=True,
                )
            )                                            # [513, F] float32
            rms = librosa.feature.rms(
                y=np.asarray(waveform, dtype=np.float32),
                frame_length=N_FFT,
                hop_length=HOP_LENGTH,
                center=True,
            )[0]                                         # [F]
            centroid = librosa.feature.spectral_centroid(
                S=stft_mag, sr=int(sr), n_fft=N_FFT, hop_length=HOP_LENGTH
            )[0]
            rolloff = librosa.feature.spectral_rolloff(
                S=stft_mag, sr=int(sr), n_fft=N_FFT, hop_length=HOP_LENGTH
            )[0]
            flatness = librosa.feature.spectral_flatness(S=stft_mag)[0]
            zcr = librosa.feature.zero_crossing_rate(
                np.asarray(waveform, dtype=np.float32),
                frame_length=N_FFT,
                hop_length=HOP_LENGTH,
                center=True,
            )[0]
    except Exception:
        return np.zeros((0,), np.float32), np.zeros((0, 7), np.float32)

    count = min(
        int(rms.size),
        int(centroid.size),
        int(rolloff.size),
        int(flatness.size),
        int(zcr.size),
        int(stft_mag.shape[1]),
    )
    if count <= 0:
        return np.zeros((0,), np.float32), np.zeros((0, 7), np.float32)
    rms = rms[:count]
    centroid = centroid[:count]
    rolloff = rolloff[:count]
    flatness = flatness[:count]
    zcr = zcr[:count]
    stft_mag = stft_mag[:, :count]                       # [513, F]

    rms_db = 20.0 * np.log10(np.maximum(np.asarray(rms, np.float64), 1e-6))
    rms_db = np.clip(rms_db, DB_FLOOR, 0.0)              # [F]

    # Spectral flux: positive flux of the log-magnitude spectrogram, averaged
    # over frequency and peak-normalised to [0,1].
    log_mag = 20.0 * np.log10(np.maximum(stft_mag, 1e-6))       # [513, F]
    flux = np.diff(log_mag, axis=1, prepend=log_mag[:, :1])     # [513, F]
    flux = np.maximum(flux, 0.0).mean(axis=0)                   # [F]
    flux_max = float(flux.max())
    flux = flux / flux_max if flux_max > 1e-8 else np.zeros_like(flux)

    nyquist = float(sr) / 2.0
    extra = np.stack(
        [
            rms_db,                                        # raw dB, max-pool later
            np.clip(np.asarray(centroid, np.float64) / max(nyquist, 1.0), 0.0, 1.0),
            np.clip(np.asarray(rolloff, np.float64) / max(nyquist, 1.0), 0.0, 1.0),
            np.clip(np.asarray(flatness, np.float64), 0.0, 1.0),
            np.clip(np.asarray(zcr, np.float64), 0.0, 1.0),
            np.clip(flux, 0.0, 1.0),
            np.zeros(count, dtype=np.float64),             # is_break flag (set after pooling)
        ],
        axis=1,
    )                                                   # [F,7] float64
    extra = np.nan_to_num(extra, nan=0.0, posinf=1.0, neginf=0.0)
    return (
        np.ascontiguousarray(rms_db, dtype=np.float32),
        np.ascontiguousarray(extra, dtype=np.float32),
    )


def _onset_band_strength(relative_db: np.ndarray, n_bands: int = ONSET_BANDS) -> np.ndarray:
    """8-band percussive onset envelope from positive log-mel flux.

    Args:
        relative_db: [F,64] relative log-mel dB.
        n_bands: number of mel-band groups (CONTRACT: 8).

    Returns:
        [F,8] float32 in [0,1] (peak normalised).
    """
    frames = int(relative_db.shape[0])
    if frames == 0:
        return np.zeros((0, n_bands), dtype=np.float32)
    bands = int(relative_db.shape[1])
    flux = np.diff(relative_db, axis=0, prepend=relative_db[:1, :])   # [F,64] dB
    flux = np.maximum(flux, 0.0)                                      # [F,64]
    edges = np.linspace(0, bands, n_bands + 1).astype(np.int64)       # [9]
    grouped = np.stack(
        [flux[:, edges[i]:edges[i + 1]].mean(axis=1) for i in range(n_bands)],
        axis=1,
    )                                                                 # [F,8]
    peak = float(grouped.max())
    if peak > 1e-8:
        grouped = grouped / peak
    return np.ascontiguousarray(np.clip(grouped, 0.0, 1.0), dtype=np.float32)


def _first_second_differences(onset_bands: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """4 first-difference and 4 second-difference dims of the onset bands.

    The 8 onset bands are paired ((0,1),(2,3),(4,5),(6,7)) and averaged, so each
    returned array is [F,4] float32 in [0,1].
    """
    frames = int(onset_bands.shape[0])
    if frames == 0:
        return (
            np.zeros((0, 4), dtype=np.float32),
            np.zeros((0, 4), dtype=np.float32),
        )
    first = np.diff(onset_bands, axis=0, prepend=onset_bands[:1, :])   # [F,8]
    first = np.clip(np.maximum(first, 0.0), 0.0, 1.0)                  # [F,8]
    second = np.diff(
        onset_bands,
        n=2,
        axis=0,
        prepend=onset_bands[:1, :],
        append=onset_bands[-1:, :],
    )                                                                 # [F,8]
    second = second[:frames]                                           # [F,8]
    second = np.clip((np.clip(second, -1.0, 1.0) + 1.0) / 2.0, 0.0, 1.0)  # [F,8]
    first_paired = 0.5 * (first[:, 0::2] + first[:, 1::2])             # [F,4]
    second_paired = 0.5 * (second[:, 0::2] + second[:, 1::2])          # [F,4]
    return (
        np.ascontiguousarray(np.clip(first_paired, 0.0, 1.0), dtype=np.float32),
        np.ascontiguousarray(np.clip(second_paired, 0.0, 1.0), dtype=np.float32),
    )


# ---------------------------------------------------------------------------
# Frame -> grid window aggregation
# ---------------------------------------------------------------------------
def _grid_window_bounds(grid_times_ms: np.ndarray) -> np.ndarray:
    """Window boundaries [T+1] for each grid step (strictly increasing)."""
    count = int(grid_times_ms.shape[0])
    bounds = np.empty(count + 1, dtype=np.float64)
    if count == 0:
        return bounds
    bounds[:count] = grid_times_ms
    if count >= 2:
        diffs = np.diff(grid_times_ms)
        positive = diffs[diffs > 0.0]
        step = float(np.median(positive)) if positive.size else 10.0
    else:
        step = 10.0
    if not math.isfinite(step) or step <= 0.0:
        step = 10.0
    bounds[count] = grid_times_ms[-1] + step
    bounds = np.maximum.accumulate(bounds)
    for index in range(1, count + 1):
        if bounds[index] <= bounds[index - 1]:
            bounds[index] = bounds[index - 1] + 1e-6
    return bounds


def _aggregate_frames(
    frame_times_ms: np.ndarray,
    features: np.ndarray,
    bounds: np.ndarray,
    pool: str,
    duration_ms: float,
) -> tuple[np.ndarray, np.ndarray]:
    """Pool frame-level features into grid windows.

    Args:
        frame_times_ms: [F] frame centre timestamps (ms, sorted).
        features: [F,K] frame features.
        bounds: [T+1] window boundaries from _grid_window_bounds.
        pool: 'max' or 'mean'.
        duration_ms: analysed audio duration; windows outside it become zero.

    Returns:
        (pooled [T,K] float32, covered [T] bool)
    """
    count = int(bounds.shape[0] - 1)
    width = int(features.shape[1]) if features.ndim == 2 else 0
    pooled = np.zeros((count, width), dtype=np.float32)
    covered = np.zeros(count, dtype=bool)
    if count == 0 or width == 0 or features.shape[0] == 0:
        return pooled, covered
    frame_count = int(features.shape[0])
    frame_times = np.asarray(frame_times_ms, dtype=np.float64).reshape(-1)
    if frame_times.size != frame_count:
        return pooled, covered
    left = np.searchsorted(frame_times, bounds[:-1], side="left")
    right = np.searchsorted(frame_times, bounds[1:], side="left")
    left = np.clip(left, 0, frame_count)
    right = np.clip(right, 0, frame_count)
    counts = right - left

    if pool == "mean" and bool(np.all(counts > 0)):
        cumulative = np.concatenate(
            [
                np.zeros((1, width), dtype=np.float64),
                np.cumsum(np.asarray(features, dtype=np.float64), axis=0),
            ],
            axis=0,
        )                                            # [F+1,K] float64
        means = (cumulative[right] - cumulative[left]) / counts[:, None].astype(np.float64)
        pooled = np.ascontiguousarray(means.astype(np.float32))
        covered[:] = True
        return pooled, covered

    frame_period = (
        float(np.median(np.diff(frame_times))) if frame_count > 1 else 10.0
    )
    if not math.isfinite(frame_period) or frame_period <= 0.0:
        frame_period = 10.0
    span_min = float(frame_times[0] - frame_period)
    span_max = float(frame_times[-1] + frame_period)

    for step in range(count):
        begin = int(left[step])
        end = int(right[step])
        if end > begin:
            chunk = features[begin:end]                # [n,K]
            if pool == "max":
                pooled[step] = chunk.max(axis=0)
            else:
                pooled[step] = chunk.mean(axis=0)
            covered[step] = True
            continue
        window_start = float(bounds[step])
        window_end = float(bounds[step + 1])
        # Require a strictly positive overlap with the analysed audio so that
        # windows entirely before t=0 (or after the audio end) stay zero.
        overlap = min(window_end, duration_ms) - max(window_start, 0.0)
        in_range = (
            overlap > 0.0 and window_end > span_min and window_start < span_max
        )
        if not in_range:
            continue
        centre = 0.5 * (window_start + window_end)
        nearest = int(round(centre / frame_period))
        nearest = min(max(nearest, 0), frame_count - 1)
        pooled[step] = features[nearest]
        covered[step] = True
    return pooled, covered


# ---------------------------------------------------------------------------
# Empty / fallback bundle
# ---------------------------------------------------------------------------
def _empty_bundle(
    times_ms: np.ndarray, sample_rate: int, duration_ms: float = 0.0
) -> AudioFeatureBundle:
    """Deterministic all-zero bundle with the exact contract shapes."""
    count = int(times_ms.shape[0])
    return AudioFeatureBundle(
        perc=np.zeros((count, PERC_DIM), dtype=np.float32),
        harm=np.zeros((count, HARM_DIM), dtype=np.float32),
        audio=np.zeros((count, AUDIO_DIM), dtype=np.float32),
        onset_env=np.zeros((count,), dtype=np.float32),
        rms_db=np.full((count,), DB_FLOOR, dtype=np.float32),
        is_break=np.ones((count,), dtype=bool),
        sample_rate=int(sample_rate),
        duration_ms=float(duration_ms),
    )


# ---------------------------------------------------------------------------
# Core extraction from a mono waveform
# ---------------------------------------------------------------------------
def _extract_from_mono(
    mono: np.ndarray,
    sr: int,
    times_ms: np.ndarray,
    config: dict | None,
    device: str,
    duration_ms: float,
    strict_audio: bool,
) -> AudioFeatureBundle:
    """Compute the full 164-dim feature bundle for an already mono waveform."""
    count = int(times_ms.shape[0])
    if count == 0:
        return _empty_bundle(times_ms, sr, duration_ms)
    if mono.size == 0:
        return _empty_bundle(times_ms, sr, 0.0)

    silence_db = float(_cfg(config, "silence_rms_db", SILENCE_RMS_DB))
    break_threshold = float(_cfg(config, "break_onset_threshold", BREAK_ONSET_THRESHOLD))
    hpss_margin_cfg = _cfg(config, "hpss_margin", HPSS_MARGIN)
    try:
        hpss_margin = (float(hpss_margin_cfg[0]), float(hpss_margin_cfg[1]))
    except (TypeError, ValueError, IndexError):
        hpss_margin = HPSS_MARGIN

    # ---- trim the analysis region to the last grid step + 250 ms ---------
    grid_max_ms = float(np.max(times_ms)) if times_ms.size else 0.0
    if not math.isfinite(grid_max_ms):
        grid_max_ms = 0.0
    analysis_end_ms = max(grid_max_ms, 0.0) + ANALYSIS_TAIL_MS
    max_samples = int(math.ceil(analysis_end_ms / 1000.0 * float(sr)))
    sample_count = int(min(mono.size, max(max_samples, N_FFT)))
    analysis = np.ascontiguousarray(mono[:sample_count], dtype=np.float32)
    analysis_duration_ms = float(analysis.size) / float(sr) * 1000.0
    if analysis.size < N_FFT:
        # Pad short audio so the STFT / HPSS primitives always succeed.
        analysis = np.pad(analysis, (0, N_FFT - analysis.size))
    analysis = np.nan_to_num(analysis, nan=0.0, posinf=0.0, neginf=0.0)

    # ---- HPSS (librosa, CPU) ---------------------------------------------
    percussive = analysis
    harmonic = analysis
    try:
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            harmonic, percussive = librosa.effects.hpss(analysis, margin=hpss_margin)
        percussive = np.nan_to_num(
            np.asarray(percussive, dtype=np.float32), nan=0.0, posinf=0.0, neginf=0.0
        )
        harmonic = np.nan_to_num(
            np.asarray(harmonic, dtype=np.float32), nan=0.0, posinf=0.0, neginf=0.0
        )
        if percussive.size != analysis.size or harmonic.size != analysis.size:
            percussive = analysis.copy()
            harmonic = analysis.copy()
    except Exception:
        percussive = analysis.copy()
        harmonic = analysis.copy()

    # ---- mel spectrograms (torchaudio, GPU when available) ---------------
    perc_mel = _torch_mel_power(percussive, sr, device)      # [F,64] power
    harm_mel = _torch_mel_power(harmonic, sr, device)        # [F,64] power
    mix_mel = _torch_mel_power(analysis, sr, device)         # [F,64] power

    perc_db = _mel_relative_db(perc_mel)                     # [F,64] rel dB
    harm_db = _mel_relative_db(harm_mel)                     # [F,64] rel dB
    mix_db = _mel_relative_db(mix_mel)                       # [F,64] rel dB

    perc_unit = _mel_to_unit(perc_db)                        # [F,64] [0,1]
    harm_unit = _mel_to_unit(harm_db)                        # [F,64] [0,1]

    # ---- percussive onset envelope / differences -------------------------
    onset_bands = _onset_band_strength(perc_db, ONSET_BANDS)  # [F,8] [0,1]
    onset_first, onset_second = _first_second_differences(onset_bands)  # [F,4] x2

    # ---- global onset envelope from the full mix -------------------------
    if mix_db.shape[0] > 0:
        mix_flux = np.diff(mix_db, axis=0, prepend=mix_db[:1, :])   # [F,64]
        onset_env_frames = np.maximum(mix_flux, 0.0).mean(axis=1)    # [F]
        env_peak = float(onset_env_frames.max())
        if env_peak > 1e-8:
            onset_env_frames = onset_env_frames / env_peak
        onset_env_frames = np.clip(onset_env_frames, 0.0, 1.0)
    else:
        onset_env_frames = np.zeros((0,), dtype=np.float32)          # [0]

    # ---- harmonic CQT chroma ---------------------------------------------
    chroma = _cqt_chroma(harmonic, sr)                        # [Fc,12] [0,1]

    # ---- energy descriptors ----------------------------------------------
    rms_db_frames, energy_frames = _energy_features(analysis, sr)  # [F], [F,7]

    # ---- align frame counts ---------------------------------------------
    mel_frames = min(
        int(perc_unit.shape[0]),
        int(harm_unit.shape[0]),
        int(onset_bands.shape[0]),
        int(onset_first.shape[0]),
        int(onset_second.shape[0]),
        int(rms_db_frames.shape[0]),
        int(energy_frames.shape[0]),
    )
    if mel_frames <= 0:
        return _empty_bundle(times_ms, sr, duration_ms)
    frame_times = (
        np.arange(mel_frames, dtype=np.float64) * (float(HOP_LENGTH) / float(sr)) * 1000.0
    )                                                         # [F] frame centres ms
    pac = mel_frames
    perc_unit = perc_unit[:pac]                               # [pac,64]
    harm_unit = harm_unit[:pac]
    onset_bands = onset_bands[:pac]                           # [pac,8]
    onset_first = onset_first[:pac]                           # [pac,4]
    onset_second = onset_second[:pac]                         # [pac,4]
    onset_env_frames = onset_env_frames[:pac]                 # [pac]
    rms_db_frames = rms_db_frames[:pac]                       # [pac]
    energy_frames = energy_frames[:pac]                       # [pac,7]

    chroma_frames = int(chroma.shape[0])
    chroma_times = (
        np.arange(chroma_frames, dtype=np.float64)
        * (float(CHROMA_HOP) / float(sr))
        * 1000.0
    )                                                         # [Fc] centre ms

    # ---- pool frames into grid windows ----------------------------------
    bounds = _grid_window_bounds(times_ms)                    # [T+1]
    perc_mel_win, covered_perc = _aggregate_frames(
        frame_times, perc_unit, bounds, "max", analysis_duration_ms
    )                                                         # [T,64]
    onset_win, _ = _aggregate_frames(
        frame_times, onset_bands, bounds, "max", analysis_duration_ms
    )                                                         # [T,8]
    first_win, _ = _aggregate_frames(
        frame_times, onset_first, bounds, "max", analysis_duration_ms
    )                                                         # [T,4]
    second_win, _ = _aggregate_frames(
        frame_times, onset_second, bounds, "max", analysis_duration_ms
    )                                                         # [T,4]
    harm_mel_win, _ = _aggregate_frames(
        frame_times, harm_unit, bounds, "mean", analysis_duration_ms
    )                                                         # [T,64]
    if chroma_frames > 0:
        chroma_win, covered_chroma = _aggregate_frames(
            chroma_times, chroma, bounds, "mean", analysis_duration_ms
        )                                                     # [T,12]
    else:
        chroma_win = np.zeros((count, CHROMA_BINS), dtype=np.float32)
        covered_chroma = np.zeros(count, dtype=bool)
    onset_env_win, covered_env = _aggregate_frames(
        frame_times, onset_env_frames.reshape(-1, 1), bounds, "max", analysis_duration_ms
    )                                                         # [T,1]
    rms_db_win, covered_rms = _aggregate_frames(
        frame_times, rms_db_frames.reshape(-1, 1), bounds, "mean", analysis_duration_ms
    )                                                         # [T,1]
    rms_max_win, covered_rms_max = _aggregate_frames(
        frame_times, rms_db_frames.reshape(-1, 1), bounds, "max", analysis_duration_ms
    )                                                         # [T,1]
    energy_win, covered_energy = _aggregate_frames(
        frame_times, energy_frames, bounds, "mean", analysis_duration_ms
    )                                                         # [T,7]

    covered_rms_any = covered_rms | covered_rms_max
    covered = (
        covered_perc | covered_env | covered_rms_any | covered_energy | covered_chroma
    )                                                         # [T] bool
    # Uncovered windows are silence for the RMS dims; the aggregator leaves raw
    # zeros there, which would otherwise map to 0 dB (full scale).
    rms_db_mean = np.where(covered_rms, rms_db_win[:, 0], DB_FLOOR).astype(np.float64)
    rms_db_peak = np.where(covered_rms_max, rms_max_win[:, 0], DB_FLOOR).astype(
        np.float64
    )

    # ---- assemble perc [T,80] and harm [T,84] ---------------------------
    perc = np.zeros((count, PERC_DIM), dtype=np.float32)
    perc[:, 0:64] = perc_mel_win                             # 64 perc log-mel
    perc[:, 64:72] = onset_win                               # 8 band onset env
    perc[:, 72:76] = first_win                               # 4 first differences
    perc[:, 76:80] = second_win                              # 4 second differences

    harm = np.zeros((count, HARM_DIM), dtype=np.float32)
    harm[:, 0:64] = harm_mel_win                             # 64 harm log-mel
    harm[:, 64:76] = chroma_win                              # 12 CQT chroma
    # 8 energy dims: RMS mean, RMS max, centroid, flux, ZCR, rolloff,
    # flatness, is_break -- see _energy_features for the frame layout.
    harm[:, 76] = np.clip(
        (np.clip(rms_db_mean, -MEL_TOP_DB, 0.0) + MEL_TOP_DB) / MEL_TOP_DB,
        0.0,
        1.0,
    )
    harm[:, 77] = np.clip(
        (np.clip(rms_db_peak, -MEL_TOP_DB, 0.0) + MEL_TOP_DB) / MEL_TOP_DB,
        0.0,
        1.0,
    )
    harm[:, 78:82] = np.clip(energy_win[:, 1:5], 0.0, 1.0)
    harm[:, 82] = np.clip(energy_win[:, 5], 0.0, 1.0)         # spectral rolloff
    harm[:, 83] = 0.0                                         # is_break filled below

    # ---- break detection -------------------------------------------------
    rms_db = rms_db_mean.astype(np.float32)
    onset_env = np.zeros((count,), dtype=np.float32)
    onset_env[covered_env] = onset_env_win[covered_env, 0]
    onset_env = np.clip(onset_env, 0.0, 1.0)
    is_break = (~covered) | (
        (rms_db < float(silence_db)) & (onset_env < float(break_threshold))
    )
    harm[:, 83] = is_break.astype(np.float32)

    # ---- final finite / range guard -------------------------------------
    perc = np.nan_to_num(perc, nan=0.0, posinf=1.0, neginf=0.0)
    harm = np.nan_to_num(harm, nan=0.0, posinf=1.0, neginf=0.0)
    np.clip(perc, 0.0, 1.0, out=perc)
    np.clip(harm, 0.0, 1.0, out=harm)
    perc = np.ascontiguousarray(perc, dtype=np.float32)
    harm = np.ascontiguousarray(harm, dtype=np.float32)
    audio = np.concatenate([perc, harm], axis=1)             # [T,164] float32

    if strict_audio and not bool(np.isfinite(audio).all()):
        raise RuntimeError("audio feature extraction produced non-finite values")

    return AudioFeatureBundle(
        perc=perc,
        harm=harm,
        audio=audio,
        onset_env=np.ascontiguousarray(onset_env, dtype=np.float32),
        rms_db=np.ascontiguousarray(rms_db, dtype=np.float32),
        is_break=np.ascontiguousarray(is_break, dtype=bool),
        sample_rate=int(sr),
        duration_ms=float(duration_ms),
    )


# ---------------------------------------------------------------------------
# Public API
# ---------------------------------------------------------------------------
def extract_audio_features(
    audio_path: str | Path | None,
    grid_or_times_ms: Any,
    config: dict | None = None,
    device: str | None = None,
) -> AudioFeatureBundle:
    """Extract the 164-dim dual-stream features for an audio file.

    Args:
        audio_path: Path to the audio file referenced by the chart.
        grid_or_times_ms: A BeatGrid (its times_ms is used) or a 1-D array of
            absolute grid timestamps in milliseconds.
        config: Optional config dict (whole config or its 'data' block).
            Recognised keys: sample_rate, strict_audio, audio_device,
            silence_rms_db, break_onset_threshold, hpss_margin.
        device: Optional torch device override for mel extraction.

    Returns:
        AudioFeatureBundle with the exact shapes of CONTRACTS.md section 2.
        When the file is missing and strict_audio is False, the bundle is the
        deterministic zero bundle (is_break all True) instead of an exception.
    """
    times_ms = _resolve_times_ms(grid_or_times_ms)
    sr = int(_cfg(config, "sample_rate", SAMPLE_RATE))
    strict_audio = bool(_cfg(config, "strict_audio", False))
    resolved_device = _resolve_device(device, config)

    if audio_path is None:
        if strict_audio:
            raise FileNotFoundError("audio_path is None and strict_audio=True")
        return _empty_bundle(times_ms, sr, 0.0)
    path = Path(audio_path)
    if not path.exists():
        if strict_audio:
            raise FileNotFoundError(f"audio file not found: {path}")
        return _empty_bundle(times_ms, sr, 0.0)

    try:
        mono, duration_ms = _load_audio_mono(path, sr)
    except Exception:
        if strict_audio:
            raise
        return _empty_bundle(times_ms, sr, 0.0)

    if mono.size == 0:
        return _empty_bundle(times_ms, sr, float(duration_ms))

    try:
        return _extract_from_mono(
            mono=mono,
            sr=sr,
            times_ms=times_ms,
            config=config,
            device=resolved_device,
            duration_ms=float(duration_ms),
            strict_audio=strict_audio,
        )
    except Exception:
        if strict_audio:
            raise
        # Finite-safe fallback: deterministic zero audio for this item.
        return _empty_bundle(times_ms, sr, float(duration_ms))


def extract_audio_features_from_waveform(
    waveform: Any,
    sample_rate: int,
    grid_or_times_ms: Any,
    config: dict | None = None,
    device: str | None = None,
) -> AudioFeatureBundle:
    """Extract the 164-dim dual-stream features from an in-memory waveform.

    Args:
        waveform: [N], [C,N] or [N,C] tensor / numpy array (int16 or float).
        sample_rate: Sample rate of the provided waveform.
        grid_or_times_ms: BeatGrid or 1-D array of grid timestamps (ms).
        config: Optional config dict (see extract_audio_features).
        device: Optional torch device override for mel extraction.

    Returns:
        AudioFeatureBundle; empty input yields the deterministic zero bundle.
    """
    times_ms = _resolve_times_ms(grid_or_times_ms)
    target_sr = int(_cfg(config, "sample_rate", SAMPLE_RATE))
    strict_audio = bool(_cfg(config, "strict_audio", False))
    resolved_device = _resolve_device(device, config)

    source_sr = int(sample_rate) if sample_rate else target_sr
    if source_sr <= 0:
        source_sr = target_sr
    mono = _to_mono_numpy(waveform)
    if mono.size == 0:
        return _empty_bundle(times_ms, target_sr, 0.0)
    mono = _resample_mono(mono, source_sr, target_sr)
    duration_ms = mono.size / float(target_sr) * 1000.0
    try:
        return _extract_from_mono(
            mono=mono,
            sr=target_sr,
            times_ms=times_ms,
            config=config,
            device=resolved_device,
            duration_ms=float(duration_ms),
            strict_audio=strict_audio,
        )
    except Exception:
        if strict_audio:
            raise
        return _empty_bundle(times_ms, target_sr, float(duration_ms))
