# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0
"""Resolve the published JEV slot head and D3 code readout layouts."""

from math import isfinite

from .checkpoint_metadata import checkpoint_config


QUESTION_TYPES = ("noul", "choice", "score")
BACKBONES = ("qwen3_5_text", "qwen3_5", "gemma4")
JEV_ARCHITECTURE = "JevForDecision"


def _positive_number(value):
    return type(value) in (int, float) and isfinite(value) and value > 0


def decision_settings(settings, *, hidden_size):
    """Validate canonical metadata before creating a head or indexing its columns."""
    if not isinstance(settings, dict):
        raise ValueError("Missing JEV decision settings")
    labels = settings.get("labels")
    if not isinstance(labels, list) or not labels or any(not isinstance(label, str) for label in labels):
        raise ValueError("JEV decision labels must be a nonempty string list")
    ranges = settings.get("ranges")
    if not isinstance(ranges, dict) or ranges.keys() != set(QUESTION_TYPES):
        raise ValueError("JEV decision ranges must cover all question types")
    for interval in ranges.values():
        if (
            not isinstance(interval, list) or len(interval) != 2
            or any(type(value) is not int for value in interval)
            or not 0 <= interval[0] < interval[1] <= len(labels)
        ):
            raise ValueError("JEV decision range exceeds the readout width")
    temperatures = settings.get("temperatures")
    if (
        not isinstance(temperatures, dict) or temperatures.keys() != set(QUESTION_TYPES)
        or any(not _positive_number(value) for value in temperatures.values())
    ):
        raise ValueError("JEV decision temperatures must be positive finite values for each question type")
    if settings.get("attention_mode") not in ("causal", "noncausal_full_attention"):
        raise ValueError("Unsupported JEV decision attention mode")
    softcap = settings.get("softcap")
    if softcap is not None and not _positive_number(softcap):
        raise ValueError("JEV decision softcap must be positive and finite")
    if type(hidden_size) is not int or hidden_size <= 0 or settings.get("hidden_size") != hidden_size:
        raise ValueError("JEV decision head width must match the backbone hidden size")
    if type(settings.get("bias")) is not bool:
        raise ValueError("JEV decision head needs a boolean bias flag")
    return settings


def published_decision_config(directory, backbone):
    judge = checkpoint_config(directory, "judge_config.json", optional=True)
    readout = checkpoint_config(directory, "decision_config.json", optional=True)
    if judge is None and readout is None:
        return None
    if judge is not None and readout is not None:
        raise ValueError("Ambiguous JEV slot and code readout metadata")
    family = backbone["model_type"]
    text = backbone if family == "qwen3_5_text" else backbone.get("text_config")
    hidden = text.get("hidden_size") if isinstance(text, dict) else None
    source = {}
    if judge is not None:
        if family not in ("qwen3_5_text", "gemma4"):
            raise ValueError("The native slot head requires a Qwen3.5 text or Gemma 4 backbone")
        slots = judge.get("slots")
        if not isinstance(slots, dict):
            raise ValueError("Missing JEV decision slot metadata")
        labels = slots.get("verbalizers")
        if not isinstance(labels, list) or slots.get("num_slots") != len(labels):
            raise ValueError("JEV slot count must match its verbalizers")
        calibration = checkpoint_config(directory, "calibration.json", optional=True) or {}
        temperatures = calibration.get("per_kind", {})
        if not isinstance(temperatures, dict):
            raise ValueError("Expected JEV per-kind calibration temperatures")
        adapter = judge.get("adapter_subfolder")
        mode = judge.get("weights_mode", "unmerged" if adapter else "merged")
        if mode not in ("merged", "unmerged", "dual"):
            raise ValueError(f"Unsupported JEV weights mode {mode!r}")
        if mode in ("unmerged", "dual") and (not isinstance(adapter, str) or not adapter):
            raise ValueError("Unmerged JEV weights require an adapter subfolder")
        source.update(head="head.safetensors", adapter=adapter if mode != "merged" else None)
        settings = {
            "labels": labels,
            "ranges": slots.get("ranges"),
            "temperatures": {kind: temperatures.get(kind, 1.0) for kind in QUESTION_TYPES},
            "attention_mode": "causal",
            "softcap": judge.get("softcap"),
            "hidden_size": judge.get("hidden_size"),
            "bias": True,
        }
    else:
        if family == "gemma4":
            raise ValueError("The native Gemma 4 decision runtime requires a JEV slot head")
        labels = readout.get("codes")
        if not isinstance(labels, list) or readout.get("pooling", "last") != "last":
            raise ValueError("Expected JEV code readout with last-token pooling")
        # Each question uses the first N rows of the same code matrix.
        settings = {
            "labels": labels,
            "ranges": {kind: [0, len(labels)] for kind in QUESTION_TYPES},
            "temperatures": dict.fromkeys(QUESTION_TYPES, readout.get("temperature", 1.0)),
            "attention_mode": readout.get("attention_mode", "causal"),
            "softcap": None,
            "hidden_size": hidden,
            "bias": False,
        }
        source["head"] = "readout.safetensors"
    decision_settings(settings, hidden_size=hidden)
    canonical = {
        "model_type": "jev",
        "architectures": [JEV_ARCHITECTURE],
        "text_config": {key: value for key, value in backbone.items() if key not in ("auto_map", "quantization_config")},
        "decision_settings": settings,
        "decision_source": source,
    }
    if "quantization_config" in backbone:
        canonical["quantization_config"] = backbone["quantization_config"]
    return canonical
