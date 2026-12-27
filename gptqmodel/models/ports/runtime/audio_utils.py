# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0
"""Audio helpers used by the ports.

These replace the framework's ``transformers.audio_utils`` module so modeling
and processing code owns its feature-extraction math and audio loading.
"""

from __future__ import annotations

import base64
import io
import math
import os
import warnings
from collections.abc import Sequence
from typing import TYPE_CHECKING, Any, Union
from urllib.parse import urlparse

import numpy as np

from .generic import is_numpy_array, is_torch_tensor


if TYPE_CHECKING:
    import torch


AudioInput = Union[np.ndarray, "torch.Tensor", Sequence[np.ndarray], Sequence["torch.Tensor"]]

_TORCHCODEC_ONLY_FILETYPES = frozenset(
    {
        "3gp",
        "aac",
        "ac3",
        "amr",
        "avi",
        "flv",
        "m4a",
        "m4v",
        "mkv",
        "mov",
        "mp4",
        "mpg",
        "ogv",
        "sox",
        "ts",
        "webm",
        "wma",
        "wmv",
        "wv",
    }
)


def _optional_import(module: str, extra: str):
    try:
        return __import__(module)
    except ImportError as error:
        raise ImportError(
            f"Loading audio requires the `{module}` package. Install it with `pip install {extra}`."
        ) from error


def _audio_source_format(source: str) -> str | None:
    if source.startswith("data:"):
        media_type = source[len("data:") :].split(",", 1)[0].split(";", 1)[0]
        return media_type.rpartition("/")[2].removeprefix("x-") or None
    path = urlparse(source).path if source.startswith(("http://", "https://")) else source
    return os.path.splitext(path)[1].lstrip(".").lower() or None


def _fetch_audio_bytes(url: str, timeout: float | None = 10.0) -> bytes:
    from huggingface_hub.utils import httpx

    response = httpx.get(url, follow_redirects=True, timeout=timeout)
    response.raise_for_status()
    return response.content


def _resolve_audio_source(audio: str, timeout: float | None = None) -> str | bytes:
    if audio.startswith(("http://", "https://")):
        return _fetch_audio_bytes(audio, timeout=timeout)
    if os.path.isfile(audio):
        return audio
    if audio.startswith("data:"):
        audio = audio.split(",", 1)[1]
    try:
        return base64.b64decode(audio)
    except Exception as error:
        raise ValueError(
            "Incorrect audio source. Must be a valid URL starting with `http://` or `https://`, "
            f"a valid path to an audio file, or a base64 encoded string. Got {audio}. Failed with {error}"
        ) from error


def _decode_audio_soundfile(source: str | bytes, sampling_rate: int) -> np.ndarray:
    sf = _optional_import("soundfile", "soundfile")
    with sf.SoundFile(io.BytesIO(source) if isinstance(source, bytes) else source) as handle:
        source_rate = handle.samplerate
        waveform = handle.read(dtype="float32", always_2d=True).T
    waveform = waveform.mean(axis=0) if waveform.shape[0] > 1 else waveform[0]
    if source_rate != sampling_rate:
        soxr = _optional_import("soxr", "soxr")
        num_samples = math.ceil(waveform.shape[-1] * sampling_rate / source_rate)
        waveform = soxr.resample(waveform, source_rate, sampling_rate, quality="soxr_hq")
        waveform = np.pad(waveform, (0, max(0, num_samples - len(waveform))))[:num_samples]
    return np.ascontiguousarray(waveform, dtype=np.float32)


def load_audio(
    audio: str | np.ndarray,
    sampling_rate: int = 16000,
    timeout: float | None = None,
    backend: str = "auto",
) -> np.ndarray:
    """Load an audio source (path, URL, base64 payload, or array) as a mono float32 waveform."""
    if isinstance(audio, np.ndarray):
        return audio
    if not isinstance(audio, str):
        raise TypeError(
            "Incorrect format used for `audio`. Should be a numpy array or a `str`: an `http(s)://` URL, "
            f"a local file path, or a base64-encoded string (optionally wrapped as a `data:...` URI) but got {type(audio)}."
        )

    if backend == "librosa":
        warnings.warn(
            '`backend="librosa"` is deprecated; it decodes with soundfile and resamples with soxr.',
            FutureWarning,
        )
        backend = "soundfile"
    if backend not in {"auto", "torchcodec", "soundfile", "torchaudio"}:
        raise ValueError(f"Unknown backend {backend!r}; expected 'auto', 'torchcodec', 'soundfile', or 'torchaudio'.")
    resolved = "soundfile" if backend == "auto" else backend

    filetype = _audio_source_format(audio)
    if resolved != "torchcodec" and filetype in _TORCHCODEC_ONLY_FILETYPES:
        raise RuntimeError(f"The audio source is a '{filetype}' file, which soundfile cannot decode.")

    source = _resolve_audio_source(audio, timeout=timeout)

    if resolved == "torchcodec":
        torchcodec = _optional_import("torchcodec", "torchcodec")
        decoder = torchcodec.decoders.AudioDecoder(source, sample_rate=sampling_rate, num_channels=1)
        return decoder.get_all_samples().data[0].numpy()

    if resolved == "torchaudio":
        torchaudio = _optional_import("torchaudio", "torchaudio")
        waveform, source_rate = torchaudio.load(io.BytesIO(source) if isinstance(source, bytes) else source)
        waveform = waveform.mean(dim=0)
        if source_rate != sampling_rate:
            waveform = torchaudio.functional.resample(waveform, orig_freq=source_rate, new_freq=sampling_rate)
        return waveform.numpy().astype(np.float32)

    return _decode_audio_soundfile(source, sampling_rate)


def load_audio_as(
    audio: str,
    return_format: str,
    timeout: int | None = None,
    force_mono: bool = False,
    sampling_rate: int | None = None,
) -> str | dict[str, Any] | io.BytesIO:
    """Load audio from a path or URL into a base64 string, dict, or BytesIO buffer."""
    sf = _optional_import("soundfile", "soundfile")
    if sampling_rate is not None:
        soxr = _optional_import("soxr", "soxr")
    if return_format not in ["base64", "dict", "buffer"]:
        raise ValueError(f"Invalid return_format: {return_format}. Must be 'base64', 'dict', or 'buffer'")

    try:
        if audio.startswith(("http://", "https://")):
            audio_bytes = _fetch_audio_bytes(audio, timeout=timeout)
        elif os.path.isfile(audio):
            with open(audio, "rb") as audio_file:
                audio_bytes = audio_file.read()
        else:
            raise ValueError(f"File not found: {audio}")

        with io.BytesIO(audio_bytes) as audio_file:
            with sf.SoundFile(audio_file) as handle:
                audio_array = handle.read(dtype="float32")
                original_sr = handle.samplerate
                audio_format = handle.format
                if sampling_rate is not None and sampling_rate != original_sr:
                    audio_array = soxr.resample(audio_array, original_sr, sampling_rate, quality="HQ")
                else:
                    sampling_rate = original_sr

        if force_mono and audio_array.ndim != 1:
            audio_array = audio_array.mean(axis=1)

        buffer = io.BytesIO()
        sf.write(buffer, audio_array, sampling_rate, format=audio_format.upper())
        buffer.seek(0)

        if return_format == "buffer":
            return buffer
        encoded = base64.b64encode(buffer.read()).decode("utf-8")
        if return_format == "base64":
            return encoded
        return {"data": encoded, "format": audio_format.lower()}
    except Exception as error:
        raise ValueError(f"Error loading audio: {error}") from error


def is_valid_audio(audio) -> bool:
    return (
        is_numpy_array(audio)
        or is_torch_tensor(audio)
        or (isinstance(audio, (list, tuple)) and isinstance(audio[0], float))
    )


def is_valid_list_of_audio(audio) -> bool:
    return bool(audio) and all(is_valid_audio(item) for item in audio)


def make_list_of_audio(audio: list[AudioInput] | AudioInput) -> AudioInput:
    """Flatten nested audio lists into a flat list of audio inputs."""
    if (
        isinstance(audio, (list, tuple))
        and all(isinstance(item, (list, tuple)) for item in audio)
        and all(is_valid_list_of_audio(item) or not item for item in audio)
    ):
        return [item for audio_list in audio for item in audio_list]
    if isinstance(audio, (list, tuple)) and is_valid_list_of_audio(audio):
        return audio
    if is_valid_audio(audio):
        return [audio]
    raise ValueError("Invalid input type. Must be a single audio, a list of audio, or a nested list of audio")


def make_list_of_audio_chat_template(audio: list[AudioInput] | AudioInput | str | list[str]) -> AudioInput:
    """Like ``make_list_of_audio`` but also accepts URL/path strings."""
    if isinstance(audio, str):
        return [audio]
    if isinstance(audio, (list, tuple)) and audio and all(isinstance(item, str) for item in audio):
        return list(audio)
    return make_list_of_audio(audio)


def make_audio_chat_template_content(audio_item) -> dict:
    if isinstance(audio_item, str):
        return {"type": "audio", "path": audio_item}
    return {"type": "audio", "audio": audio_item}


def hertz_to_mel(freq: float | np.ndarray, mel_scale: str = "htk") -> float | np.ndarray:
    if mel_scale not in ["slaney", "htk", "kaldi"]:
        raise ValueError('mel_scale should be one of "htk", "slaney" or "kaldi".')
    if mel_scale == "htk":
        return 2595.0 * np.log10(1.0 + (freq / 700.0))
    if mel_scale == "kaldi":
        return 1127.0 * np.log(1.0 + (freq / 700.0))

    min_log_hertz = 1000.0
    min_log_mel = 15.0
    logstep = 27.0 / np.log(6.4)
    mels = 3.0 * freq / 200.0
    if isinstance(freq, np.ndarray):
        log_region = freq >= min_log_hertz
        mels[log_region] = min_log_mel + np.log(freq[log_region] / min_log_hertz) * logstep
    elif freq >= min_log_hertz:
        mels = min_log_mel + np.log(freq / min_log_hertz) * logstep
    return mels


def mel_to_hertz(mels: float | np.ndarray, mel_scale: str = "htk") -> float | np.ndarray:
    if mel_scale not in ["slaney", "htk", "kaldi"]:
        raise ValueError('mel_scale should be one of "htk", "slaney" or "kaldi".')
    if mel_scale == "htk":
        return 700.0 * (np.power(10, mels / 2595.0) - 1.0)
    if mel_scale == "kaldi":
        return 700.0 * (np.exp(mels / 1127.0) - 1.0)

    min_log_hertz = 1000.0
    min_log_mel = 15.0
    logstep = np.log(6.4) / 27.0
    freq = 200.0 * mels / 3.0
    if isinstance(mels, np.ndarray):
        log_region = mels >= min_log_mel
        freq[log_region] = min_log_hertz * np.exp(logstep * (mels[log_region] - min_log_mel))
    elif mels >= min_log_mel:
        freq = min_log_hertz * np.exp(logstep * (mels - min_log_mel))
    return freq


def _create_triangular_filter_bank(fft_freqs: np.ndarray, filter_freqs: np.ndarray) -> np.ndarray:
    filter_diff = np.diff(filter_freqs)
    slopes = np.expand_dims(filter_freqs, 0) - np.expand_dims(fft_freqs, 1)
    down_slopes = -slopes[:, :-2] / filter_diff[:-1]
    up_slopes = slopes[:, 2:] / filter_diff[1:]
    return np.maximum(np.zeros(1), np.minimum(down_slopes, up_slopes))


def mel_filter_bank(
    num_frequency_bins: int,
    num_mel_filters: int,
    min_frequency: float,
    max_frequency: float,
    sampling_rate: int,
    norm: str | None = None,
    mel_scale: str = "htk",
    triangularize_in_mel_space: bool = False,
    dtype: str | np.dtype = np.float64,
) -> np.ndarray:
    """Create a triangular mel filter bank projection matrix."""
    if norm is not None and norm != "slaney":
        raise ValueError('norm must be one of None or "slaney"')
    if num_frequency_bins < 2:
        raise ValueError(f"Require num_frequency_bins: {num_frequency_bins} >= 2")
    if min_frequency > max_frequency:
        raise ValueError(f"Require min_frequency: {min_frequency} <= max_frequency: {max_frequency}")

    mel_min = hertz_to_mel(min_frequency, mel_scale=mel_scale)
    mel_max = hertz_to_mel(max_frequency, mel_scale=mel_scale)
    mel_freqs = np.linspace(mel_min, mel_max, num_mel_filters + 2)
    filter_freqs = mel_to_hertz(mel_freqs, mel_scale=mel_scale)

    if triangularize_in_mel_space:
        fft_bin_width = sampling_rate / ((num_frequency_bins - 1) * 2)
        fft_freqs = hertz_to_mel(fft_bin_width * np.arange(num_frequency_bins), mel_scale=mel_scale)
        filter_freqs = mel_freqs
    else:
        fft_freqs = np.linspace(0, sampling_rate // 2, num_frequency_bins)

    mel_filters = _create_triangular_filter_bank(fft_freqs, filter_freqs).astype(dtype, copy=False)

    if norm == "slaney":
        enorm = 2.0 / (filter_freqs[2 : num_mel_filters + 2] - filter_freqs[:num_mel_filters])
        mel_filters *= np.expand_dims(enorm, 0)

    if (mel_filters.max(axis=0) == 0.0).any():
        warnings.warn(
            "At least one mel filter has all zero values. "
            f"The value for `num_mel_filters` ({num_mel_filters}) may be set too high. "
            f"Or, the value for `num_frequency_bins` ({num_frequency_bins}) may be set too low."
        )
    return mel_filters


def window_function(
    window_length: int,
    name: str = "hann",
    periodic: bool = True,
    frame_length: int | None = None,
    center: bool = True,
) -> np.ndarray:
    """Return a window of ``window_length`` samples, optionally zero-padded to ``frame_length``."""
    length = window_length + 1 if periodic else window_length
    if name == "boxcar":
        window = np.ones(length)
    elif name in ["hamming", "hamming_window"]:
        window = np.hamming(length)
    elif name in ["hann", "hann_window"]:
        window = np.hanning(length)
    elif name == "povey":
        window = np.power(np.hanning(length), 0.85)
    else:
        raise ValueError(f"Unknown window function '{name}'")

    if periodic:
        window = window[:-1]
    if frame_length is None:
        return window
    if window_length > frame_length:
        raise ValueError(
            f"Length of the window ({window_length}) may not be larger than frame_length ({frame_length})"
        )
    padded_window = np.zeros(frame_length)
    offset = (frame_length - window_length) // 2 if center else 0
    padded_window[offset : offset + window_length] = window
    return padded_window


def power_to_db(
    spectrogram: np.ndarray,
    reference: float = 1.0,
    min_value: float = 1e-10,
    db_range: float | None = None,
) -> np.ndarray:
    if reference <= 0.0:
        raise ValueError("reference must be greater than zero")
    if min_value <= 0.0:
        raise ValueError("min_value must be greater than zero")
    reference = max(min_value, reference)
    spectrogram = np.clip(spectrogram, a_min=min_value, a_max=None)
    spectrogram = 10.0 * (np.log10(spectrogram) - np.log10(reference))
    if db_range is not None:
        if db_range <= 0.0:
            raise ValueError("db_range must be greater than zero")
        spectrogram = np.clip(spectrogram, a_min=spectrogram.max() - db_range, a_max=None)
    return spectrogram


def amplitude_to_db(
    spectrogram: np.ndarray,
    reference: float = 1.0,
    min_value: float = 1e-5,
    db_range: float | None = None,
) -> np.ndarray:
    if reference <= 0.0:
        raise ValueError("reference must be greater than zero")
    if min_value <= 0.0:
        raise ValueError("min_value must be greater than zero")
    reference = max(min_value, reference)
    spectrogram = np.clip(spectrogram, a_min=min_value, a_max=None)
    spectrogram = 20.0 * (np.log10(spectrogram) - np.log10(reference))
    if db_range is not None:
        if db_range <= 0.0:
            raise ValueError("db_range must be greater than zero")
        spectrogram = np.clip(spectrogram, a_min=spectrogram.max() - db_range, a_max=None)
    return spectrogram


def spectrogram(
    waveform: np.ndarray,
    window: np.ndarray,
    frame_length: int,
    hop_length: int,
    fft_length: int | None = None,
    power: float | None = 1.0,
    center: bool = True,
    pad_mode: str = "reflect",
    onesided: bool = True,
    dither: float = 0.0,
    preemphasis: float | None = None,
    mel_filters: np.ndarray | None = None,
    mel_floor: float = 1e-10,
    log_mel: str | None = None,
    reference: float = 1.0,
    min_value: float = 1e-10,
    db_range: float | None = None,
    remove_dc_offset: bool = False,
    dtype: np.dtype = np.float32,
) -> np.ndarray:
    """Compute an STFT spectrogram (optionally mel-scaled and log-scaled) for one waveform."""
    window_length = len(window)
    if fft_length is None:
        fft_length = frame_length
    if frame_length > fft_length:
        raise ValueError(f"frame_length ({frame_length}) may not be larger than fft_length ({fft_length})")
    if window_length != frame_length:
        raise ValueError(f"Length of the window ({window_length}) must equal frame_length ({frame_length})")
    if hop_length <= 0:
        raise ValueError("hop_length must be greater than zero")
    if waveform.ndim != 1:
        raise ValueError(f"Input waveform must have only one dimension, shape is {waveform.shape}")
    if np.iscomplexobj(waveform):
        raise ValueError("Complex-valued input waveforms are not currently supported")
    if power is None and mel_filters is not None:
        raise ValueError(
            "You have provided `mel_filters` but `power` is `None`. Mel spectrogram computation is not yet supported for complex-valued spectrogram."
            "Specify `power` to fix this issue."
        )

    if center:
        padding = [(int(frame_length // 2), int(frame_length // 2))]
        waveform = np.pad(waveform, padding, mode=pad_mode)

    waveform = waveform.astype(np.float64)
    window = window.astype(np.float64)

    num_frames = int(1 + np.floor((waveform.size - frame_length) / hop_length))
    num_frequency_bins = (fft_length // 2) + 1 if onesided else fft_length
    spectrogram = np.empty((num_frames, num_frequency_bins), dtype=np.complex64)

    fft_func = np.fft.rfft if onesided else np.fft.fft
    buffer = np.zeros(fft_length)

    timestep = 0
    for frame_idx in range(num_frames):
        buffer[:frame_length] = waveform[timestep : timestep + frame_length]

        if dither != 0.0:
            buffer[:frame_length] += dither * np.random.randn(frame_length)
        if remove_dc_offset:
            buffer[:frame_length] = buffer[:frame_length] - buffer[:frame_length].mean()
        if preemphasis is not None:
            buffer[1:frame_length] -= preemphasis * buffer[: frame_length - 1]
            buffer[0] *= 1 - preemphasis

        buffer[:frame_length] *= window
        spectrogram[frame_idx] = fft_func(buffer)
        timestep += hop_length

    if power is not None:
        spectrogram = np.abs(spectrogram, dtype=np.float64) ** power

    spectrogram = spectrogram.T

    if mel_filters is not None:
        spectrogram = np.maximum(mel_floor, np.dot(mel_filters.T, spectrogram))

    if power is not None and log_mel is not None:
        if log_mel == "log":
            spectrogram = np.log(spectrogram)
        elif log_mel == "log10":
            spectrogram = np.log10(spectrogram)
        elif log_mel == "dB":
            if power == 1.0:
                spectrogram = amplitude_to_db(spectrogram, reference, min_value, db_range)
            elif power == 2.0:
                spectrogram = power_to_db(spectrogram, reference, min_value, db_range)
            else:
                raise ValueError(f"Cannot use log_mel option '{log_mel}' with power {power}")
        else:
            raise ValueError(f"Unknown log_mel option: {log_mel}")
        spectrogram = np.asarray(spectrogram, dtype)

    return spectrogram


__all__ = [
    "AudioInput",
    "amplitude_to_db",
    "hertz_to_mel",
    "is_valid_audio",
    "is_valid_list_of_audio",
    "load_audio",
    "load_audio_as",
    "make_audio_chat_template_content",
    "make_list_of_audio",
    "make_list_of_audio_chat_template",
    "mel_filter_bank",
    "mel_to_hertz",
    "power_to_db",
    "spectrogram",
    "window_function",
]
