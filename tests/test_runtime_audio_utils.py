# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0
"""The package-owned audio helpers match the framework behavior."""

import ast
from pathlib import Path

import numpy as np
import pytest
from transformers import audio_utils as framework

from gptqmodel.models.ports.runtime import (
    amplitude_to_db,
    hertz_to_mel,
    is_valid_audio,
    is_valid_list_of_audio,
    make_audio_chat_template_content,
    make_list_of_audio,
    make_list_of_audio_chat_template,
    mel_filter_bank,
    mel_to_hertz,
    power_to_db,
    spectrogram,
    window_function,
)


@pytest.mark.parametrize("mel_scale", ["htk", "kaldi", "slaney"])
@pytest.mark.parametrize("norm", [None, "slaney"])
@pytest.mark.parametrize("triangularize", [False, True])
def test_mel_filter_bank_matches_the_framework(mel_scale, norm, triangularize):
    kwargs = {
        "num_frequency_bins": 201,
        "num_mel_filters": 80,
        "min_frequency": 0.0,
        "max_frequency": 8000.0,
        "sampling_rate": 16000,
        "norm": norm,
        "mel_scale": mel_scale,
        "triangularize_in_mel_space": triangularize,
    }
    ours = mel_filter_bank(**kwargs)
    theirs = framework.mel_filter_bank(**kwargs)
    assert np.array_equal(ours, theirs)


def test_mel_scale_conversions_match_the_framework():
    values = np.array([0.0, 100.0, 1000.0, 4000.0, 8000.0])
    for mel_scale in ("htk", "kaldi", "slaney"):
        assert np.allclose(hertz_to_mel(values, mel_scale), framework.hertz_to_mel(values, mel_scale))
        assert np.allclose(mel_to_hertz(values, mel_scale), framework.mel_to_hertz(values, mel_scale))


@pytest.mark.parametrize("name", ["boxcar", "hamming", "hann", "povey"])
@pytest.mark.parametrize("periodic", [True, False])
def test_window_function_matches_the_framework(name, periodic):
    assert np.array_equal(
        window_function(400, name, periodic=periodic),
        framework.window_function(400, name, periodic=periodic),
    )
    assert np.array_equal(
        window_function(300, name, periodic=periodic, frame_length=400),
        framework.window_function(300, name, periodic=periodic, frame_length=400),
    )


def test_spectrogram_matches_the_framework():
    rng = np.random.default_rng(0)
    waveform = rng.standard_normal(1600).astype(np.float32)
    mel = mel_filter_bank(201, 80, 0.0, 8000.0, 16000, norm="slaney", mel_scale="slaney")
    for kwargs in (
        {"power": 1.0},
        {"power": 2.0},
        {"power": 2.0, "mel_filters": mel, "log_mel": "log10"},
        {"power": 2.0, "mel_filters": mel, "log_mel": "dB"},
    ):
        ours = spectrogram(
            waveform,
            window_function(400, "hann"),
            400,
            160,
            **kwargs,
        )
        theirs = framework.spectrogram(
            waveform,
            framework.window_function(400, "hann"),
            400,
            160,
            **kwargs,
        )
        assert np.array_equal(ours, theirs)


def test_db_conversions_match_the_framework():
    values = np.array([[1e-8, 1e-4, 1.0, 2.0]])
    assert np.array_equal(power_to_db(values, db_range=40.0), framework.power_to_db(values, db_range=40.0))
    assert np.array_equal(amplitude_to_db(values, db_range=40.0), framework.amplitude_to_db(values, db_range=40.0))


def test_audio_list_helpers_match_the_framework():
    first = np.zeros(16, dtype=np.float32)
    second = np.ones(8, dtype=np.float32)
    for value in (first, [first], [first, second], [[first], [second]], [[first], []]):
        ours = make_list_of_audio(value)
        theirs = framework.make_list_of_audio(value)
        assert len(ours) == len(theirs)
    assert is_valid_audio(first) == bool(framework.is_valid_audio(first))
    assert is_valid_list_of_audio([first, second]) == bool(framework.is_valid_list_of_audio([first, second]))

    for value in ("path.wav", ["a.wav", "b.wav"], [first]):
        assert make_list_of_audio_chat_template(value) == framework.make_list_of_audio_chat_template(value)
    assert make_audio_chat_template_content("path.wav") == framework.make_audio_chat_template_content("path.wav")
    assert make_audio_chat_template_content(first) == framework.make_audio_chat_template_content(first)


def test_ports_do_not_import_audio_helpers_from_transformers():
    offenders = []
    for path in sorted(Path("gptqmodel/models/ports").rglob("*.py")):
        tree = ast.parse(path.read_text())
        for node in ast.walk(tree):
            if isinstance(node, ast.ImportFrom) and node.module == "transformers.audio_utils":
                offenders.append(f"{path}:{node.lineno}")
    assert offenders == []
