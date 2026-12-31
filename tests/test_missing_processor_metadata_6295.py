# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0
"""A checkpoint without processor metadata must still load (#6295).

#6236 set ``require_load_processor`` on seven multimodal definitions so that
``save()`` writes the processor. ``BaseQModel.__init__`` then loaded that
processor unconditionally, so every checkpoint GPT-QModel wrote before #6236
— none of which ships ``processor_config.json``/``preprocessor_config.json`` —
started failing with ``OSError: Can't load image processor`` before any weight
was used, including for text-only generation.

``_resolve_processor`` now degrades to ``processor = None`` (with a warning)
only when the directory provably declares no processor, and keeps raising when
it does, so a genuinely broken processor is still a hard error.
"""

import shutil

import pytest
import torch
from transformers import Qwen2Config, Qwen2ForCausalLM

from gptqmodel import BACKEND, CalibrationConfig, DtypeConfig, GPTQModel, OffloadConfig, PlacementConfig
from gptqmodel.models.base import PROCESSOR_METADATA_FILES, BaseQModel
from gptqmodel.models.definitions.qwen2 import Qwen2QModel
from gptqmodel.models.local import LocalModelLoader
from gptqmodel.quantization.config import GPTQConfig
from tests.tiny_tokenizer import write_tiny_tokenizer


_VOCAB = 128
_HIDDEN = 64
_INTERMEDIATE = 128
_LAYERS = 2
_GROUP_SIZE = 32

# The seven definitions #6236 marked as processor-requiring. They must keep the
# flag, otherwise `save()` silently stops writing the processor again (#6186).
_PROCESSOR_REQUIRING_MODEL_TYPES = (
    "glm4v",
    "glm4v_moe",
    "mistral3",
    "mllama",
    "llama4",
    "voxtral",
    "minimax_m3_vl",
)


def _bare_model(**attrs):
    """A BaseQModel with the attributes `_resolve_processor` reads, no __init__."""

    model = object.__new__(BaseQModel)
    model.require_load_processor = True
    model.load_quantized_model = True
    model._processor_load_kwargs = {}
    model.trust_remote_code = False
    model.model = None
    model.tokenizer = None
    for name, value in attrs.items():
        setattr(model, name, value)
    return model


def test_checkpoint_declares_processor_only_for_real_metadata(tmp_path):
    model = _bare_model()
    (tmp_path / "config.json").write_text("{}", encoding="utf-8")
    (tmp_path / "tokenizer_config.json").write_text("{}", encoding="utf-8")
    assert model._checkpoint_declares_processor(str(tmp_path)) is False

    for name in PROCESSOR_METADATA_FILES:
        directory = tmp_path / name.replace(".", "_")
        directory.mkdir()
        (directory / name).write_text("{}", encoding="utf-8")
        assert model._checkpoint_declares_processor(str(directory)) is True

    # Unknown locations must not be guessed as "no processor".
    assert model._checkpoint_declares_processor(str(tmp_path / "absent")) is True
    assert model._checkpoint_declares_processor(None) is True


def test_checkpoint_declares_processor_follows_the_subfolder(tmp_path):
    """The processor is loaded from root + subfolder, so look there too."""

    nested = tmp_path / "nested"
    nested.mkdir()
    (nested / "processor_config.json").write_text("{}", encoding="utf-8")

    model = _bare_model()
    assert model._checkpoint_declares_processor(str(tmp_path)) is False

    model._processor_load_kwargs = {"subfolder": "nested"}
    assert model._checkpoint_declares_processor(str(tmp_path)) is True


def test_missing_processor_metadata_degrades_with_a_warning(tmp_path, capsys):
    model = _bare_model()

    def _raise(_path):
        raise OSError("Can't load image processor")

    model._load_required_processor = _raise

    assert model._resolve_processor(str(tmp_path)) is None
    assert "ships no processor metadata" in capsys.readouterr().out


def test_quantize_load_keeps_the_missing_processor_failure(tmp_path):
    """A source repo must ship the processor: text-only calibration is wrong."""

    model = _bare_model(load_quantized_model=False)

    def _raise(_path):
        raise OSError("Can't load image processor")

    model._load_required_processor = _raise

    with pytest.raises(OSError, match="image processor"):
        model._resolve_processor(str(tmp_path))


def test_declared_processor_failure_is_not_swallowed(tmp_path):
    (tmp_path / "preprocessor_config.json").write_text("{}", encoding="utf-8")
    model = _bare_model()

    def _raise(_path):
        raise OSError("Can't load image processor")

    model._load_required_processor = _raise

    with pytest.raises(OSError, match="image processor"):
        model._resolve_processor(str(tmp_path))


def test_resolve_processor_returns_what_the_loader_built(tmp_path):
    sentinel = object()
    model = _bare_model()
    model._load_required_processor = lambda _path: sentinel

    assert model._resolve_processor(str(tmp_path)) is sentinel


def test_resolve_processor_does_nothing_when_not_required(tmp_path):
    model = _bare_model(require_load_processor=False)

    def _unexpected(_path):  # pragma: no cover - must not run
        raise AssertionError("processor must not be loaded")

    model._load_required_processor = _unexpected

    assert model._resolve_processor(str(tmp_path)) is None


def test_processor_requiring_definitions_keep_the_flag():
    from gptqmodel.models.auto import MODEL_MAP

    missing = [name for name in _PROCESSOR_REQUIRING_MODEL_TYPES if not MODEL_MAP[name].require_load_processor]
    assert missing == []


@pytest.fixture(scope="module")
def quantized_checkpoint(tmp_path_factory):
    root = tmp_path_factory.mktemp("missing-processor-checkpoint")
    source = root / "source"
    checkpoint = root / "checkpoint"

    torch.manual_seed(0)
    Qwen2ForCausalLM(
        Qwen2Config(
            vocab_size=_VOCAB,
            hidden_size=_HIDDEN,
            intermediate_size=_INTERMEDIATE,
            num_hidden_layers=_LAYERS,
            num_attention_heads=4,
            num_key_value_heads=2,
            max_position_embeddings=64,
            tie_word_embeddings=True,
        )
    ).to(torch.float16).save_pretrained(source)
    write_tiny_tokenizer(source, vocab_size=_VOCAB)

    generator = torch.Generator().manual_seed(1)
    calibration = [
        {"input_ids": torch.randint(0, _VOCAB, (1, 32), generator=generator)}
        for _ in range(4)
    ]
    model = GPTQModel.load(
        str(source),
        quantization=GPTQConfig(bits=4, group_size=_GROUP_SIZE, offload=OffloadConfig(enabled=False)),
        backend=BACKEND.TORCH,
        placement=PlacementConfig(device="cpu"),
        dtypes=DtypeConfig(compute=torch.float16),
    )
    model.quantize(
        CalibrationConfig(dataset=calibration, batch_size=1, min_length=1),
        backend=BACKEND.TORCH,
    )
    model.save(str(checkpoint))
    del model
    assert not any((checkpoint / name).exists() for name in PROCESSOR_METADATA_FILES)
    return checkpoint


def _processor_requiring_qwen2():
    """Qwen2 with the vendored native processor declared, as the #6236 families."""

    class _ProcessorRequiringQwen2(Qwen2QModel):
        require_load_processor = True
        loader = LocalModelLoader(
            config_class=Qwen2QModel.loader.config_class,
            model_class=Qwen2QModel.loader.model_class,
            processor_class="gptqmodel.models.ports.native.auto.NativeProcessor",
        )

    return _ProcessorRequiringQwen2


def test_checkpoint_without_processor_files_loads(quantized_checkpoint, monkeypatch):
    """The reported regression, end to end through GPTQModel.load."""

    from gptqmodel.models import auto

    definition = _processor_requiring_qwen2()
    monkeypatch.setitem(auto.MODEL_MAP, "qwen2", definition)
    monkeypatch.setitem(auto.MODEL_MAP_CASEFOLD, "qwen2", definition)

    model = GPTQModel.load(
        str(quantized_checkpoint), backend=BACKEND.TORCH, placement=PlacementConfig(device="cpu"), dtypes=DtypeConfig(compute=torch.float16)
    )

    assert model.processor is None
    with torch.inference_mode():
        logits = model.model(input_ids=torch.tensor([[1, 2, 3, 4]])).logits
    assert torch.isfinite(logits).all()


def test_checkpoint_with_broken_processor_files_still_fails(quantized_checkpoint, tmp_path, monkeypatch):
    """The fallback must not hide a processor that is declared but unloadable."""

    from gptqmodel.models import auto

    broken = tmp_path / "broken"
    shutil.copytree(quantized_checkpoint, broken)
    (broken / "processor_config.json").write_text("{not json", encoding="utf-8")
    definition = _processor_requiring_qwen2()
    monkeypatch.setitem(auto.MODEL_MAP, "qwen2", definition)
    monkeypatch.setitem(auto.MODEL_MAP_CASEFOLD, "qwen2", definition)

    with pytest.raises((OSError, ValueError)):
        GPTQModel.load(str(broken), backend=BACKEND.TORCH, placement=PlacementConfig(device="cpu"), dtypes=DtypeConfig(compute=torch.float16))



def test_declared_processor_cannot_resolve_to_tokenizer(quantized_checkpoint, tmp_path, monkeypatch):
    from gptqmodel.models import auto

    broken = tmp_path / "tokenizer-fallback"
    shutil.copytree(quantized_checkpoint, broken)
    (broken / "processor_config.json").write_text("{}", encoding="utf-8")
    definition = _processor_requiring_qwen2()
    monkeypatch.setitem(auto.MODEL_MAP, "qwen2", definition)
    monkeypatch.setitem(auto.MODEL_MAP_CASEFOLD, "qwen2", definition)

    with pytest.raises(OSError, match="resolved to a tokenizer"):
        GPTQModel.load(str(broken), backend=BACKEND.TORCH, placement=PlacementConfig(device="cpu"), dtypes=DtypeConfig(compute=torch.float16))
