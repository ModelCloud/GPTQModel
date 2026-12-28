# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0
"""Standalone processor tokenizer loads normalize through Tokenicer."""

from types import SimpleNamespace

import pytest

from gptqmodel_torch.tokenization import Tokenicer


class _Wrapped:
    def __init__(self, tokenizer):
        self.tokenizer = tokenizer


def _record_tokenicer(monkeypatch):
    calls = []

    def load(tokenizer, **kwargs):
        calls.append((tokenizer, kwargs))
        return _Wrapped(tokenizer)

    monkeypatch.setattr(Tokenicer, "load", staticmethod(load))
    return calls


def test_git_processor_tokenizer_uses_tokenicer(monkeypatch):
    pytest.importorskip("PIL")
    from gptqmodel.models.ports.git import processing as mod
    from gptqmodel.models.ports.native.clip.image_processing_pil_clip import CLIPImageProcessorPil

    tokenizer = object()
    config = object()
    calls = _record_tokenicer(monkeypatch)

    def load_tokenizer(src, **kwargs):
        assert "backend" not in kwargs
        return tokenizer

    monkeypatch.setattr(mod.NativeTokenizer, "load", staticmethod(load_tokenizer))

    image = object()
    monkeypatch.setattr(CLIPImageProcessorPil, "load", staticmethod(lambda *a, **k: image))
    processor_dict, _ = mod.GitProcessor._resolve_subprocessors("checkpoint", {}, config=config, backend="pil")
    assert processor_dict["image_processor"] is image

    assert processor_dict["tokenizer"] is tokenizer
    assert calls == [(tokenizer, {"model_config": config, "trust_remote_code": False})]


def test_inkling2_processor_tokenizer_uses_tokenicer(monkeypatch):
    pytest.importorskip("PIL")
    pytest.importorskip("torchvision")
    from gptqmodel.models.ports.inkling2_loop import image_processing
    from gptqmodel.models.ports.inkling2_loop import processing as mod

    tokenizer = object()
    config = object()
    calls = _record_tokenicer(monkeypatch)
    monkeypatch.setattr(mod.NativeTokenizer, "load", staticmethod(lambda *a, **k: tokenizer))
    monkeypatch.setattr(image_processing.Inkling2ImageProcessor, "load", staticmethod(lambda *a, **k: object()))

    processor_dict, _ = mod.Inkling2Processor._resolve_subprocessors("checkpoint", {}, config=config)

    assert processor_dict["tokenizer"] is tokenizer
    assert calls == [(tokenizer, {"model_config": config, "trust_remote_code": False})]


def test_moss_transcribe_processor_tokenizer_uses_tokenicer(monkeypatch):
    pytest.importorskip("PIL")
    from gptqmodel.models.ports.moss_transcribe_diarize import processing as mod

    tokenizer = object()
    config = object()
    calls = _record_tokenicer(monkeypatch)
    monkeypatch.setattr(mod.NativeTokenizer, "load", staticmethod(lambda *a, **k: tokenizer))
    monkeypatch.setattr(
        mod.MossTranscribeDiarizeFeatureExtractor, "load", staticmethod(lambda *a, **k: object())
    )

    processor_dict, _ = mod.MossTranscribeDiarizeProcessor._resolve_subprocessors(
        "checkpoint", {}, config=config
    )

    assert processor_dict["tokenizer"] is tokenizer
    assert calls == [(tokenizer, {"model_config": config, "trust_remote_code": False})]


def test_fuyu_processor_tokenizer_uses_tokenicer(monkeypatch):
    pytest.importorskip("PIL")
    from gptqmodel.models.ports.fuyu import processing as mod

    tokenizer = object()
    config = object()
    calls = _record_tokenicer(monkeypatch)
    monkeypatch.setattr(mod.FuyuTokenizer, "load", staticmethod(lambda *a, **k: tokenizer))
    monkeypatch.setattr(mod.FuyuImageProcessor, "load", classmethod(lambda cls, *a, **k: object()))

    processor_dict, _ = mod.FuyuProcessor._resolve_subprocessors("checkpoint", {}, config=config)

    assert processor_dict["tokenizer"] is tokenizer
    assert calls == [(tokenizer, {"model_config": config, "trust_remote_code": False})]


def test_nemotron_omni_processor_tokenizer_uses_central_loader(monkeypatch):
    pytest.importorskip("PIL")
    pytest.importorskip("torchvision")
    from gptqmodel.models.ports.native.nemotron_h_omni import image_processing_nemotron_h_omni as image_mod
    from gptqmodel.models.ports.native.nemotron_h_omni import video_processing_nemotron_h_omni as video_mod
    from gptqmodel.models.ports.nemotron_omni import processing as mod
    from gptqmodel.utils import loading

    config = SimpleNamespace(
        vision_config=SimpleNamespace(video_target_num_patches=1024),
        downsample_ratio=2,
        video_temporal_patch_size=2,
        audio_config=None,
    )
    tokenizer = SimpleNamespace(chat_template=None)
    calls = []

    def load(path, **kwargs):
        calls.append((path, kwargs))
        return tokenizer

    monkeypatch.setattr(mod.NemotronOmniConfig, "load", classmethod(lambda cls, *a, **k: config))
    monkeypatch.setattr(loading, "load_tokenizer", load)
    monkeypatch.setattr(
        image_mod.NemotronH_Omni_Reasoning_V3ImageProcessor,
        "load",
        classmethod(lambda cls, *a, **k: SimpleNamespace(image_mean=[0], image_std=[1], patch_size=2)),
    )
    monkeypatch.setattr(
        video_mod.NemotronH_Omni_Reasoning_V3VideoProcessor,
        "load",
        classmethod(lambda cls, *a, **k: object()),
    )
    captured = {}
    monkeypatch.setattr(
        mod.NemotronOmniProcessor, "__init__", lambda self, **kwargs: captured.update(kwargs)
    )

    mod.NemotronOmniProcessor.load(src="checkpoint")

    assert calls == [
        (
            "checkpoint",
            {"model_config": config, "trust_remote_code": False},
        )
    ]
    assert captured["tokenizer"] is tokenizer


@pytest.mark.parametrize(
    "definition",
    [
        "gptqmodel.models.definitions.cohere_compass.CohereCompassQModel",
        "gptqmodel.models.definitions.exaone4.Exaone4_5QModel",
        "gptqmodel.models.definitions.internvl.InternVLQModel",
        "gptqmodel.models.definitions.ovis2.Ovis2QModel",
        "gptqmodel.models.definitions.qwen2_audio.Qwen2AudioGPTQ",
        "gptqmodel.models.definitions.qwen3_omni_moe.Qwen3OmniMoeGPTQ",
    ],
)
def test_definition_load_processor_reuses_normalized_tokenizer(definition, monkeypatch):
    import importlib

    from gptqmodel.models.local import LocalModelLoader

    module_name, _, class_name = definition.rpartition(".")
    model_cls = getattr(importlib.import_module(module_name), class_name)
    calls = []

    def load_processor(self, path, **kwargs):
        calls.append((path, kwargs))
        return "processor"

    monkeypatch.setattr(LocalModelLoader, "load_processor", load_processor)
    model = object.__new__(model_cls)
    model.model = SimpleNamespace(config="config")
    model.tokenizer = SimpleNamespace(tokenizer="normalized")
    model.model_local_path = "checkpoint"

    assert model.load_processor() == "processor"
    assert calls == [("checkpoint", {"config": "config", "tokenizer": "normalized"})]
