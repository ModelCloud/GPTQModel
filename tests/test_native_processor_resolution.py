# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0
"""NativeProcessor resolves sub-processors from the checkpoint's declared types.

Real checkpoints name their sub-processor classes (``image_processor_type`` /
``video_processor_type`` / ``feature_extractor_type`` in
``processor_config.json`` or the legacy per-processor files). Those names must
resolve to vendored (or framework) classes; the ``model_type`` table is only a
fallback, and nothing may come from ``transformers.models``.
"""

import json
import os
import subprocess
import sys
from importlib import import_module
from pathlib import Path

import pytest
import torch
from tokenizers import Tokenizer, models, pre_tokenizers

from gptqmodel.models.auto import MODEL_MAP
from gptqmodel.models.ports.native.auto import NativeProcessor, _registry
from gptqmodel.models.ports.runtime import TokenizersBackend
from gptqmodel.utils.load_policy import PlacementConfig


NATIVE = "gptqmodel.models.ports.native."
REPO = Path(__file__).resolve().parents[1]
SPECIAL = [
    "<pad>", "<s>", "</s>", "<|image_pad|>", "<|video_pad|>", "<|vision_start|>", "<|vision_end|>",
    "<|image|>", "<|boi|>", "<|eoi|>", "<|audio|>", "<|boa|>", "<|eoa|>", "<|video|>",
]


def _tokenizer(extra_special_tokens=None):
    vocab = {token: index for index, token in enumerate(SPECIAL + ["a", "b", "[UNK]"])}
    backend = Tokenizer(models.WordLevel(vocab, unk_token="[UNK]"))
    backend.pre_tokenizer = pre_tokenizers.Whitespace()
    return TokenizersBackend(
        tokenizer_object=backend,
        pad_token="<pad>",
        bos_token="<s>",
        eos_token="</s>",
        extra_special_tokens=extra_special_tokens or {},
    )


def _write_config(path, model_type):
    (path / "config.json").write_text(json.dumps({"model_type": model_type}))


def _vendored(module):
    return module.startswith(NATIVE)


def _load_through_definition(model_type, path):
    loader = MODEL_MAP[model_type].loader
    assert loader.processor_class == f"{NATIVE}auto.NativeProcessor"
    return loader.load_processor(str(path))


def test_qwen3_vl_moe_processor_uses_declared_image_processor(tmp_path):
    pytest.importorskip("torchvision")
    from gptqmodel.models.ports.native.qwen2_vl.image_processing_qwen2_vl import Qwen2VLImageProcessor
    from gptqmodel.models.ports.native.qwen3_vl.processing_qwen3_vl import Qwen3VLProcessor
    from gptqmodel.models.ports.native.qwen3_vl.video_processing_qwen3_vl import Qwen3VLVideoProcessor

    # qwen3_vl_moe has no IMAGE_PROCESSOR registry entry (Transformers has none
    # either); real checkpoints declare Qwen2VLImageProcessor[Fast].
    assert "qwen3_vl_moe" not in _registry.IMAGE_PROCESSOR
    Qwen3VLProcessor(
        image_processor=Qwen2VLImageProcessor(),
        tokenizer=_tokenizer(),
        video_processor=Qwen3VLVideoProcessor(),
    ).save(tmp_path)
    _write_config(tmp_path, "qwen3_vl_moe")

    processor = _load_through_definition("qwen3_vl_moe", tmp_path)

    assert type(processor) is Qwen3VLProcessor
    assert type(processor.image_processor) is Qwen2VLImageProcessor
    assert type(processor.video_processor) is Qwen3VLVideoProcessor


@pytest.mark.parametrize("backend", ["pil", "torchvision"])
def test_processor_backend_selects_only_image_component(tmp_path, backend, monkeypatch):
    pytest.importorskip("torchvision")
    from gptqmodel import Processor
    from gptqmodel.models.ports.native.qwen2_vl.image_processing_pil_qwen2_vl import Qwen2VLImageProcessorPil
    from gptqmodel.models.ports.native.qwen2_vl.image_processing_qwen2_vl import Qwen2VLImageProcessor
    from gptqmodel.models.ports.native.qwen3_vl.processing_qwen3_vl import Qwen3VLProcessor
    from gptqmodel.models.ports.native.qwen3_vl.video_processing_qwen3_vl import Qwen3VLVideoProcessor

    Qwen3VLProcessor(
        image_processor=Qwen2VLImageProcessor(),
        tokenizer=_tokenizer(),
        video_processor=Qwen3VLVideoProcessor(),
    ).save(tmp_path)
    _write_config(tmp_path, "qwen3_vl_moe")
    monkeypatch.setattr(Qwen3VLProcessor, "image_processor_class", "Qwen2VLImageProcessor", raising=False)
    expected = Qwen2VLImageProcessorPil if backend == "pil" else Qwen2VLImageProcessor
    for loader in (Processor, Qwen3VLProcessor):
        processor = loader.load(src=tmp_path, backend=backend, tokenizer=_tokenizer())
        assert type(processor.image_processor) is expected
        assert type(processor.video_processor) is Qwen3VLVideoProcessor


def test_processor_backend_validation_precedes_checkpoint_lookup(tmp_path):
    with pytest.raises(ValueError, match="backend"):
        NativeProcessor.load(src=tmp_path / "missing", backend="unknown")


def test_qwen3_vl_moe_legacy_fast_declaration(tmp_path):
    pytest.importorskip("torchvision")
    from gptqmodel.models.ports.native.qwen2_vl.image_processing_qwen2_vl import Qwen2VLImageProcessor
    from gptqmodel.models.ports.native.qwen3_vl.processing_qwen3_vl import Qwen3VLProcessor
    from gptqmodel.models.ports.native.qwen3_vl.video_processing_qwen3_vl import Qwen3VLVideoProcessor

    Qwen3VLProcessor(
        image_processor=Qwen2VLImageProcessor(),
        tokenizer=_tokenizer(),
        video_processor=Qwen3VLVideoProcessor(),
    ).save(tmp_path)
    _write_config(tmp_path, "qwen3_vl_moe")
    # Released Qwen3-VL-MoE checkpoints: legacy per-file layout naming the Fast class.
    nested = json.loads((tmp_path / "processor_config.json").read_text())
    image = dict(nested.pop("image_processor"), image_processor_type="Qwen2VLImageProcessorFast")
    (tmp_path / "preprocessor_config.json").write_text(json.dumps(image))
    (tmp_path / "processor_config.json").write_text(json.dumps(nested))

    processor = _load_through_definition("qwen3_vl_moe", tmp_path)
    assert type(processor.image_processor) is Qwen2VLImageProcessor
    pil = NativeProcessor.load(str(tmp_path), backend="pil")
    assert type(pil.image_processor).__name__ == "Qwen2VLImageProcessorPil"
    assert _vendored(type(pil.image_processor).__module__)


def test_diffusion_gemma_processor_uses_declared_feature_extractor(tmp_path):
    pytest.importorskip("torchvision")
    from gptqmodel.models.ports.native.gemma4.feature_extraction_gemma4 import Gemma4AudioFeatureExtractor
    from gptqmodel.models.ports.native.gemma4.image_processing_gemma4 import Gemma4ImageProcessor
    from gptqmodel.models.ports.native.gemma4.processing_gemma4 import Gemma4Processor
    from gptqmodel.models.ports.native.gemma4.video_processing_gemma4 import Gemma4VideoProcessor

    for table in (_registry.IMAGE_PROCESSOR, _registry.VIDEO_PROCESSOR, _registry.FEATURE_EXTRACTOR):
        assert "diffusion_gemma" not in table
    tokenizer = _tokenizer(
        {"image_token": "<|image|>", "boi_token": "<|boi|>", "eoi_token": "<|eoi|>",
         "audio_token": "<|audio|>", "boa_token": "<|boa|>", "eoa_token": "<|eoa|>"}
    )
    Gemma4Processor(
        feature_extractor=Gemma4AudioFeatureExtractor(),
        image_processor=Gemma4ImageProcessor(),
        tokenizer=tokenizer,
        video_processor=Gemma4VideoProcessor(),
    ).save(tmp_path)
    _write_config(tmp_path, "diffusion_gemma")

    processor = _load_through_definition("diffusion_gemma", tmp_path)

    assert type(processor) is Gemma4Processor
    assert type(processor.feature_extractor) is Gemma4AudioFeatureExtractor
    assert type(processor.image_processor) is Gemma4ImageProcessor
    assert type(processor.video_processor) is Gemma4VideoProcessor


@pytest.mark.parametrize("layout", ["preprocessor_config", "feature_extractor", "audio_processor"])
def test_phi4_audio_processor_roundtrip(tmp_path, layout):
    pytest.importorskip("torchvision")
    from gptqmodel.models.ports.native.phi4_multimodal.feature_extraction_phi4_multimodal import (
        Phi4MultimodalFeatureExtractor,
    )
    from gptqmodel.models.ports.native.phi4_multimodal.image_processing_phi4_multimodal import (
        Phi4MultimodalImageProcessor,
    )
    from gptqmodel.models.ports.native.phi4_multimodal.processing_phi4_multimodal import Phi4MultimodalProcessor

    processor = Phi4MultimodalProcessor(
        image_processor=Phi4MultimodalImageProcessor(),
        audio_processor=Phi4MultimodalFeatureExtractor(audio_compression_rate=4),
        tokenizer=_tokenizer({"image_token": "<|image|>", "audio_token": "<|audio|>"}),
    )
    processor.save(tmp_path)
    _write_config(tmp_path, "phi4_multimodal")
    config_path = tmp_path / "processor_config.json"
    nested = json.loads(config_path.read_text())
    audio = nested.pop("audio_processor")
    if layout == "preprocessor_config":
        # JacobLinCool/phi-4-audio stores the extractor in the legacy shared file.
        (tmp_path / "preprocessor_config.json").write_text(json.dumps(audio))
    else:
        nested[layout] = audio
    config_path.write_text(json.dumps(nested))

    loaded = _load_through_definition("phi4_multimodal", tmp_path)
    assert type(loaded.audio_processor) is Phi4MultimodalFeatureExtractor
    assert loaded.audio_processor.audio_compression_rate == 4
    inputs = {"text": ["a <|audio|> b"], "audio": [torch.linspace(-1, 1, 16000).numpy()],
                  "sampling_rate": 16000, "return_tensors": "pt"}
    expected = processor(**inputs)
    actual = loaded(**inputs)
    assert actual.keys() == expected.keys()
    assert actual["audio_input_features"].shape[-1] == 80
    for key, tensor in expected.items():
        torch.testing.assert_close(actual[key], tensor, rtol=0, atol=0)


def test_declared_model_family_class_is_never_selected(tmp_path):
    """A declared name outside the package resolves to nothing, not to Transformers."""

    from gptqmodel.models.ports.native.auto import _declared_sub_processor_class

    (tmp_path / "preprocessor_config.json").write_text(json.dumps({"image_processor_type": "CLIPImageProcessor"}))
    (tmp_path / "video_preprocessor_config.json").write_text(json.dumps({"video_processor_type": "LlavaOnevisionVideoProcessor"}))
    for attribute in ("image_processor", "video_processor", "feature_extractor"):
        found = _declared_sub_processor_class(attribute, str(tmp_path), None, "torchvision")
        assert found is None or _vendored(found.__module__), (attribute, found)


_PIL_FALLBACK_SCRIPT = r"""
import sys

sys.modules["torchvision"] = None
import transformers.utils.import_utils as import_utils

_is_package_available = import_utils._is_package_available
import_utils._is_package_available = (
    lambda name, *args, **kwargs: (False, None)
    if str(name).split(".")[0] == "torchvision"
    else _is_package_available(name, *args, **kwargs)
)

from gptqmodel.models.ports.native.auto import _by_name, _image_processor_by_name

pil = _by_name("Qwen2VLImageProcessorPil")
assert pil is not None, "PIL sibling was not indexed"
assert pil.__name__ == "Qwen2VLImageProcessorPil", pil
assert pil.__module__.startswith("gptqmodel.models.ports.native."), pil
assert _image_processor_by_name("Qwen2VLImageProcessor", "pil") is pil
assert _image_processor_by_name("Qwen2VLImageProcessor", "torchvision") is pil
assert _by_name("Qwen2VLImageProcessor") is None
print("RESULT ok")
"""


def test_pil_fallback_resolves_without_torchvision():
    """A missing torchvision backend must not abort the vendored PIL fallback."""

    env = dict(os.environ)
    env["PYTHONPATH"] = os.pathsep.join(filter(None, (str(REPO), env.get("PYTHONPATH"))))
    completed = subprocess.run(
        [sys.executable, "-c", _PIL_FALLBACK_SCRIPT],
        cwd=REPO,
        env=env,
        capture_output=True,
        text=True,
        timeout=120,
    )
    assert completed.returncode == 0, completed.stdout[-2000:] + completed.stderr[-4000:]
    assert "RESULT ok" in completed.stdout


def _native_processor_definitions():
    return sorted(
        model_type
        for model_type, definition in MODEL_MAP.items()
        if getattr(definition.loader, "processor_class", None) == f"{NATIVE}auto.NativeProcessor"
    )


@pytest.mark.parametrize("model_type", _native_processor_definitions())
def test_sub_processor_classes_resolve_package_locally(model_type, tmp_path):
    """Every NativeProcessor definition: each sub-processor resolves to a vendored
    or framework class with the checkpoint declaring nothing, or (for families
    without a model_type entry) with the declaration a released checkpoint makes."""

    entry = _registry.PROCESSOR.get(model_type)
    if entry is None:
        pytest.skip(f"{model_type}: processor is declared by the checkpoint (no model_type entry)")
    try:
        processor_class = getattr(import_module(entry[0]), entry[1])
    except ModuleNotFoundError as exc:
        if str(exc.name).split(".")[0] == "torchvision":
            pytest.skip(f"{model_type}: processor module requires torchvision")
        raise
    _write_config(tmp_path, model_type)
    for attribute in processor_class.get_attributes():
        if "tokenizer" in attribute:
            continue
        table = {
            "image_processor": _registry.IMAGE_PROCESSOR,
            "video_processor": _registry.VIDEO_PROCESSOR,
            "feature_extractor": _registry.FEATURE_EXTRACTOR,
            "audio_processor": _registry.FEATURE_EXTRACTOR,
        }[attribute]
        if model_type not in table and getattr(processor_class, f"{attribute}_class", None) is None:
            # Resolved only from the checkpoint's declared type; prove the
            # declaration made by a family sharing this processor class (or
            # this processor's own family) resolves package-locally.
            family = processor_class.__module__.split(".")[-2]
            sharing = [key for key, value in _registry.PROCESSOR.items() if tuple(value) == tuple(entry)]
            sibling = next((table[key][1] for key in sharing if key in table), None) or next(
                (name for module, name in table.values() if module.split(".")[-2] == family), None
            )
            assert sibling is not None, f"{model_type}.{attribute}: no vendored class to declare"
            key = {"image_processor": "image_processor_type", "video_processor": "video_processor_type",
                   "feature_extractor": "feature_extractor_type", "audio_processor": "feature_extractor_type"}[attribute]
            (tmp_path / "processor_config.json").write_text(json.dumps({attribute: {key: sibling}}))
        try:
            resolved = NativeProcessor.sub_processor_class(
                processor_class, attribute, str(tmp_path), model_type=model_type
            )
        except ModuleNotFoundError as exc:
            if str(exc.name).split(".")[0] == "torchvision":
                pytest.skip(f"{model_type}.{attribute}: requires torchvision")
            raise
        except ValueError as exc:
            from transformers.utils import is_torchvision_available

            if not is_torchvision_available() and "has no vendored" in str(exc):
                pytest.skip(f"{model_type}.{attribute}: requires torchvision")
            raise
        assert not resolved.__module__.startswith("transformers.models."), (model_type, attribute, resolved)
        assert resolved.__module__.startswith((NATIVE, "transformers.")), (model_type, attribute, resolved)
        (tmp_path / "processor_config.json").unlink(missing_ok=True)


# --------------------------------------------------------------------------- #
# Quantized multimodal checkpoints must keep the processor they were loaded
# from (#6186): a text-only tokenizer is not enough for AutoProcessor.
# --------------------------------------------------------------------------- #

_FIXTURES = Path(__file__).resolve().parent / "fixtures" / "ports" / "native_parity"

_MULTIMODAL_PROCESSOR_DEFINITIONS = (
    "glm4v",
    "glm4v_moe",
    "mistral3",
    "mllama",
    "llama4",
    "voxtral",
    "minimax_m3_vl",
)

# Text-only checkpoints reuse the multimodal class but must not require the
# vision/audio processor files, which they do not ship.
_TEXT_ONLY_SIBLINGS = ("glm4v_moe_text", "llama4_text", "mllama_text_model")


def _glm4v_processor(tokenizer):
    from gptqmodel.models.ports.native.glm4v.image_processing_glm4v import Glm4vImageProcessor
    from gptqmodel.models.ports.native.glm4v.processing_glm4v import Glm4vProcessor
    from gptqmodel.models.ports.native.glm4v.video_processing_glm4v import Glm4vVideoProcessor

    return Glm4vProcessor(
        image_processor=Glm4vImageProcessor(),
        tokenizer=tokenizer,
        video_processor=Glm4vVideoProcessor(),
    )


def _mistral3_processor(tokenizer):
    from gptqmodel.models.ports.native.pixtral.image_processing_pixtral import PixtralImageProcessor
    from gptqmodel.models.ports.native.pixtral.processing_pixtral import PixtralProcessor

    return PixtralProcessor(image_processor=PixtralImageProcessor(), tokenizer=tokenizer)


_SAVE_CASES = {
    "glm4v": (_glm4v_processor, "Glm4vProcessor"),
    "mistral3": (_mistral3_processor, "PixtralProcessor"),
}


def _write_quantizable_multimodal_checkpoint(model_type, directory, processor_factory):
    import transformers

    payload = json.loads((_FIXTURES / f"{model_type}.json").read_text())["config"]
    config = transformers.CONFIG_MAPPING[model_type].from_dict(payload)
    config._attn_implementation = "eager"
    torch.manual_seed(0)
    transformers.AutoModelForImageTextToText.from_config(config).save_pretrained(directory)
    tokenizer = _tokenizer()
    tokenizer.save(directory)
    processor_factory(tokenizer).save(directory)
    assert (directory / "processor_config.json").is_file()


@pytest.mark.parametrize("model_type", sorted(_MULTIMODAL_PROCESSOR_DEFINITIONS))
def test_multimodal_definitions_declare_native_processor(model_type):
    definition = MODEL_MAP[model_type]
    assert definition.require_load_processor is True
    assert definition.loader.processor_class == f"{NATIVE}auto.NativeProcessor"


@pytest.mark.parametrize("model_type", _TEXT_ONLY_SIBLINGS)
def test_text_only_siblings_do_not_require_a_processor(model_type):
    definition = MODEL_MAP[model_type]
    assert definition.require_load_processor is False
    assert definition.loader.processor_class is None


@pytest.mark.parametrize("model_type", sorted(_SAVE_CASES))
def test_quantize_save_keeps_the_multimodal_processor(model_type, tmp_path):
    pytest.importorskip("torchvision")
    from transformers import AutoProcessor

    from gptqmodel import BACKEND, CalibrationConfig, GPTQModel, QuantizeConfig

    source = tmp_path / "source"
    quantized = tmp_path / "quantized"
    processor_factory, expected_processor_name = _SAVE_CASES[model_type]
    _write_quantizable_multimodal_checkpoint(model_type, source, processor_factory)

    wrapped = GPTQModel.load(
        str(source),
        quantization=QuantizeConfig(
            bits=4, group_size=-1, desc_act=False, sym=True, placement=PlacementConfig(device="cpu")
        ),
        backend=BACKEND.GPTQ_TORCH,
    )
    wrapped.quantize(
        CalibrationConfig(
            dataset=[
                {
                    "input_ids": torch.tensor([[1, 2, 3, 4, 5, 6, 7, 8]], dtype=torch.long),
                    "attention_mask": torch.ones((1, 8), dtype=torch.long),
                }
            ],
            batch_size=1,
            min_length=1,
        ),
        backend=BACKEND.GPTQ_TORCH,
    )
    wrapped.save(quantized)

    # The quantized checkpoint must carry the processor, not only its tokenizer.
    assert (quantized / "processor_config.json").is_file()
    reloaded = AutoProcessor.from_pretrained(quantized)
    assert type(reloaded).__name__ == expected_processor_name
    assert getattr(reloaded, "image_processor", None) is not None
