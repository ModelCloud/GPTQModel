# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0
"""Native processor controls and shared modality validators."""

import ast
from pathlib import Path

import numpy as np
import pytest
from transformers import processing_utils as framework
from transformers.utils import type_validators as framework_validators

from gptqmodel.models.ports.runtime import (
    _UNMARKED,
    AudioKwargs,
    BatchFeature,
    FeatureExtractionMixin,
    ImageProcessingMixin,
    ImagesKwargs,
    MultiModalData,
    OmniModalProcessingKwargs,
    OmniModalProcessorMixin,
    ProcessingKwargs,
    ProcessorMixin,
    TextKwargs,
    VideosKwargs,
    is_processor,
)
from gptqmodel.models.ports.runtime import type_validators as ours_validators
from gptqmodel.models.ports.runtime.chat_templates import _CONTROL_TOKEN_END, _CONTROL_TOKEN_START


def test_processor_and_modality_keyword_schemas():
    pairs = (
        (ImagesKwargs, framework.ImagesKwargs),
        (VideosKwargs, framework.VideosKwargs),
        (AudioKwargs, framework.AudioKwargs),
        (ProcessingKwargs, framework.ProcessingKwargs),
        (OmniModalProcessingKwargs, framework.OmniModalProcessingKwargs),
    )
    for ours, theirs in pairs:
        assert list(ours.__annotations__) == list(theirs.__annotations__)
        assert set(ours.__required_keys__) == set(theirs.__required_keys__)
        assert set(ours.__optional_keys__) == set(theirs.__optional_keys__)
    processor_flags = {"return_mm_token_type_ids", "return_text_replacement_offsets"}
    assert processor_flags <= ProcessingKwargs.__optional_keys__
    assert TextKwargs.__optional_keys__ == framework.TextKwargs.__optional_keys__ - processor_flags
    assert TextKwargs.__required_keys__ == framework.TextKwargs.__required_keys__
    assert ProcessingKwargs._defaults == framework.ProcessingKwargs._defaults == {}
    assert _UNMARKED == framework._UNMARKED


def test_multimodal_data_matches_the_framework():
    for kwargs in (
        {},
        {"num_image_tokens": [2, 3]},
        {"num_image_tokens": [2], "num_video_tokens": [4], "num_audio_tokens": [1], "num_image_patches": [5]},
    ):
        ours = MultiModalData(**kwargs)
        theirs = framework.MultiModalData(**kwargs)
        assert vars(ours) == vars(theirs)
        for key in kwargs:
            assert (key in ours) == (key in theirs)
            assert ours[key] == theirs[key]


@pytest.mark.parametrize(
    ("name", "values"),
    (
        ("positive_any_number", [None, 0, 1, 2.5, -1, "x"]),
        ("positive_int", [None, 0, 1, -1, 1.5, "x"]),
        ("padding_validator", [None, True, False, "longest", "max_length", "do_not_pad", "bogus", 1]),
        (
            "truncation_validator",
            [None, True, False, "only_first", "only_second", "longest_first", "do_not_truncate", "bogus", 1],
        ),
        ("image_size_validator", [None, 10, {"height": 1, "width": 2}, {"bogus": 1}]),
        ("device_validator", [None, "cpu", "cuda:0", "bogus", -1, 0, 1.5]),
        ("resampling_validator", [None, 0, 5, 6, -1, "bilinear"]),
        ("tensor_type_validator", [None, "pt", "np", "mlx", "tf"]),
        ("video_metadata_validator", [None, {"fps": 2.0}, {"bogus": 1}]),
    ),
)
def test_validators_match_the_framework(name, values):
    ours = getattr(ours_validators, name)
    theirs = getattr(framework_validators, name)
    for value in values:
        try:
            ours(value)
            ours_error = None
        except ValueError as error:
            ours_error = str(error)
        try:
            theirs(value)
            theirs_error = None
        except ValueError as error:
            theirs_error = str(error)
        assert ours_error == theirs_error, (name, value)


def test_ports_do_not_import_processing_helpers_from_transformers():
    offenders = []
    for path in sorted(Path("gptqmodel").rglob("*.py")):
        if "gptqmodel/models/ports/runtime/" in path.as_posix():
            continue
        tree = ast.parse(path.read_text())
        for node in ast.walk(tree):
            if isinstance(node, ast.ImportFrom) and node.module == "transformers.processing_utils":
                offenders.append(f"{path}:{node.lineno}")
    assert offenders == []


def test_processor_mixin_save_load_round_trip(tmp_path):
    class TinyImageProcessor(ImageProcessingMixin):
        model_input_names = ["pixel_values"]

    class TinyFeatureExtractor(FeatureExtractionMixin):
        model_input_names = ["input_values"]

    class TinyProcessor(ProcessorMixin):
        def __init__(self, image_processor=None, feature_extractor=None, chat_template=None):
            super().__init__(image_processor, feature_extractor, chat_template=chat_template)

    image_processor = TinyImageProcessor(size={"height": 8, "width": 8})
    feature_extractor = TinyFeatureExtractor(feature_size=16, sampling_rate=16000)
    chat_template = "{{ messages[0]['content'] }}"
    processor = TinyProcessor(
        image_processor=image_processor,
        feature_extractor=feature_extractor,
        chat_template=chat_template,
    )

    files = processor.save(dst=tmp_path)
    assert files == [str(tmp_path / "processor_config.json")]
    assert (tmp_path / "processor_config.json").is_file()
    assert (tmp_path / "chat_template.jinja").read_text() == chat_template

    processor_dict, _ = TinyProcessor.get_processor_dict(tmp_path)
    assert processor_dict["processor_class"] == "TinyProcessor"
    assert processor_dict["image_processor"]["image_processor_type"] == "TinyImageProcessor"
    assert processor_dict["feature_extractor"]["feature_extractor_type"] == "TinyFeatureExtractor"
    assert processor_dict["chat_template"] == chat_template

    restored = TinyProcessor.load(
        tmp_path,
        image_processor=image_processor,
        feature_extractor=feature_extractor,
    )
    assert restored.image_processor is image_processor
    assert restored.feature_extractor is feature_extractor
    assert restored.chat_template == chat_template
    assert restored.to_dict()["processor_class"] == "TinyProcessor"


def test_processor_save_rejects_template_path_traversal(tmp_path):
    class TinyProcessor(ProcessorMixin):
        def __init__(self, image_processor=None, chat_template=None):
            super().__init__(image_processor, chat_template=chat_template)

    processor = TinyProcessor(
        image_processor=ImageProcessingMixin(),
        chat_template={"default": "default", "../escape": "bad"},
    )
    with pytest.raises(ValueError, match="Invalid chat template name"):
        processor.save(dst=tmp_path)


def _uninitialized(processor_cls):
    return object.__new__(processor_cls)


def test_processor_compatibility_rejects_framework_processors():
    class PackageProcessor(ProcessorMixin):
        pass

    package_processor = _uninitialized(PackageProcessor)
    framework_processor = _uninitialized(framework.ProcessorMixin)
    framework_omni = _uninitialized(framework.OmniModalProcessorMixin)

    assert isinstance(package_processor, ProcessorMixin)
    assert not isinstance(framework_processor, ProcessorMixin)
    assert not isinstance(framework_omni, ProcessorMixin)
    assert not isinstance(framework_omni, OmniModalProcessorMixin)
    assert not isinstance(framework_processor, OmniModalProcessorMixin)
    assert not issubclass(framework.ProcessorMixin, ProcessorMixin)
    assert not issubclass(framework.OmniModalProcessorMixin, OmniModalProcessorMixin)
    assert not isinstance(framework_processor, PackageProcessor)
    assert not issubclass(framework.ProcessorMixin, PackageProcessor)
    assert is_processor(package_processor)
    assert not is_processor(framework_processor)
    assert not is_processor(object())
    # The reverse direction is the documented framework seam.
    assert not isinstance(package_processor, framework.ProcessorMixin)
    assert not issubclass(ProcessorMixin, framework.ProcessorMixin)


def test_processor_argument_checks_reject_stock_framework_objects():
    from transformers.feature_extraction_utils import FeatureExtractionMixin as FrameworkFeatureExtractionMixin
    from transformers.image_processing_base import ImageProcessingMixin as FrameworkImageProcessingMixin
    from transformers.processing_utils import PreTrainedAudioTokenizerBase as FrameworkAudioTokenizerBase
    from transformers.tokenization_mistral_common import MistralCommonBackend
    from transformers.tokenization_utils_base import PreTrainedTokenizerBase as FrameworkTokenizerBase
    from transformers.video_processing_utils import VideoProcessorMixin as FrameworkVideoProcessorMixin

    from gptqmodel.models.ports.runtime import processor_mixin

    assert not processor_mixin._is_tokenizer(object.__new__(FrameworkTokenizerBase))
    assert not processor_mixin._is_tokenizer(object.__new__(MistralCommonBackend))
    assert not processor_mixin._is_audio_tokenizer(object.__new__(FrameworkAudioTokenizerBase))
    assert not processor_mixin._is_feature_extractor(object.__new__(FrameworkFeatureExtractionMixin))
    assert not processor_mixin._is_image_processor(object.__new__(FrameworkImageProcessingMixin))
    assert not processor_mixin._is_video_processor(object.__new__(FrameworkVideoProcessorMixin))
    assert not processor_mixin._is_tokenizer(object())


def test_multimodal_text_replacement_matches_the_framework():
    ours = _uninitialized(ProcessorMixin)
    theirs = _uninitialized(framework.ProcessorMixin)
    for processor in (ours, theirs):
        processor.image_token = "<image>"
        processor.video_token = "<video>"
        processor.audio_token = "<audio>"

    texts = [
        "<image> and <video> and <audio>",
        f"{_CONTROL_TOKEN_START}<image>{_CONTROL_TOKEN_END} <image>",
    ]
    kwargs = {
        "images_replacements": ["I0", "I1"],
        "videos_replacements": ["V0"],
        "audio_replacements": ["A0"],
    }
    ours_text, ours_offsets = ours.get_text_with_replacements(list(texts), **kwargs)
    theirs_text, theirs_offsets = theirs.get_text_with_replacements(list(texts), **kwargs)
    assert ours_text == theirs_text
    assert ours_offsets == theirs_offsets
    assert ours_text[1] == f"{_CONTROL_TOKEN_START}<image>{_CONTROL_TOKEN_END} I1"


def test_multimodal_token_type_ids_and_token_count_match_the_framework():
    ours = _uninitialized(ProcessorMixin)
    theirs = _uninitialized(framework.ProcessorMixin)
    for processor in (ours, theirs):
        processor.image_token = "<image>"
        processor.image_token_id = 1
        processor.video_token = "<video>"
        processor.video_token_id = 2
        processor.audio_token = "<audio>"
        processor.audio_token_id = 3

    input_ids = [[0, 1, 1, 2, 3], [1, 3]]
    assert ours.create_mm_token_type_ids(input_ids) == theirs.create_mm_token_type_ids(input_ids)

    text_inputs = {"input_ids": [[0, 1, 2, 3]]}
    text = ["<image> <video> <audio>"]
    ours._check_special_mm_tokens(text, text_inputs, modalities=["image", "video", "audio"])
    theirs._check_special_mm_tokens(text, text_inputs, modalities=["image", "video", "audio"])

    with pytest.raises(ValueError) as ours_error:
        ours._check_special_mm_tokens(["<image> <image>"], {"input_ids": [[1]]}, modalities=["image"])
    with pytest.raises(ValueError) as theirs_error:
        theirs._check_special_mm_tokens(["<image> <image>"], {"input_ids": [[1]]}, modalities=["image"])
    assert str(ours_error.value) == str(theirs_error.value)


def test_merge_kwargs_matches_the_framework():
    class OursKwargs(ProcessingKwargs, total=False):
        _defaults = {"common_kwargs": {"return_tensors": "pt"}}

    class TheirsKwargs(framework.ProcessingKwargs, total=False):
        _defaults = {"common_kwargs": {"return_tensors": "pt"}}

    class Ours(ProcessorMixin):
        valid_processor_kwargs = OursKwargs
        text_kwargs = {"padding": "max_length"}
        images_kwargs = {"do_resize": True}
        audio_kwargs = {"sampling_rate": 16000}
        videos_kwargs = {"fps": 2}

    class Theirs(framework.ProcessorMixin):
        valid_processor_kwargs = TheirsKwargs
        text_kwargs = {"padding": "max_length"}
        images_kwargs = {"do_resize": True}
        audio_kwargs = {"sampling_rate": 16000}
        videos_kwargs = {"fps": 2}

    ours = _uninitialized(Ours)
    theirs = _uninitialized(Theirs)
    for processor in (ours, theirs):
        processor.tokenizer = object()
        processor.image_processor = object()
        processor.feature_extractor = object()
        processor.video_processor = object()

    kwargs = {
        "tokenizer_init_kwargs": {"padding": "do_not_pad"},
        "text_kwargs": {"truncation": True},
        "images_kwargs": {"do_resize": False},
        "common_kwargs": {"return_tensors": "np"},
    }
    assert ours._merge_kwargs(**kwargs) == theirs._merge_kwargs(**kwargs)
    merged = ours._merge_kwargs(**kwargs, return_mm_token_type_ids=True, return_text_replacement_offsets=True)
    assert merged["return_mm_token_type_ids"] is True
    assert merged["return_text_replacement_offsets"] is True
    assert merged["text_kwargs"] == {"padding": "do_not_pad", "truncation": True, "return_tensors": "np"}


def test_omni_audio_window_controls_token_count():
    from gptqmodel.models.ports.native.qwen3_omni_moe.processing_qwen3_omni_moe import Qwen3OmniMoeProcessor

    class Extractor:
        hop_length = 160

        def __call__(self, audio, **kwargs):
            assert "n_window" not in kwargs
            return {"attention_mask": np.ones((len(audio), 20), dtype=np.int64)}

    processor = _uninitialized(Qwen3OmniMoeProcessor)
    processor.feature_extractor = Extractor()
    processor.audio_token = "<audio>"
    for window, count in ((5, 26), (50, 3)):
        result = processor._get_num_multimodal_tokens(audio_lengths=[3200], n_window=window)
        assert result.num_audio_tokens == [count]
        merged = processor._merge_kwargs(n_window=window)
        encoded, replacements = processor._process_audio([np.zeros(3200)], **merged["audio_kwargs"])
        assert encoded["num_audio_tokens"].tolist() == [count]
        assert replacements == ["<audio>" * count]


def test_processor_call_handles_multimodal_inputs():
    class StubTokenizer:
        init_kwargs = {}
        model_input_names = ["input_ids", "attention_mask"]

        def __call__(self, text, **kwargs):
            return BatchFeature(
                {
                    "input_ids": [[ord(char) % 97 for char in sample] for sample in text],
                    "attention_mask": [[1] * len(sample) for sample in text],
                }
            )

    class StubImageProcessor(ImageProcessingMixin):
        model_input_names = ["pixel_values"]
        valid_kwargs = ImagesKwargs

        def fetch_images(self, images):
            return images

        def __call__(self, images, **kwargs):
            return BatchFeature({"pixel_values": images})

    class TinyProcessor(ProcessorMixin):
        image_token = "<image>"

        def __init__(self, image_processor=None, tokenizer=None, chat_template=None):
            super().__init__(image_processor, tokenizer, chat_template=chat_template)

        def replace_image_token(self, image_inputs, image_idx, **kwargs):
            return "<image>"

    processor = _uninitialized(TinyProcessor)
    processor.image_processor = StubImageProcessor()
    processor.tokenizer = StubTokenizer()
    processor.chat_template = None
    images = [np.zeros((3, 8, 8), dtype=np.float32)]
    result = processor(text=["a <image> b"], images=images)
    assert isinstance(result, BatchFeature)
    assert result["pixel_values"] == images
    assert len(result["input_ids"]) == 1
    assert result["attention_mask"] == [[1] * len(result["input_ids"][0])]


def test_processor_load_forwards_config_and_backend(tmp_path, monkeypatch):
    from gptqmodel.models.ports.native.auto import NativeProcessor

    class TinyImageProcessor(ImageProcessingMixin):
        model_input_names = ["pixel_values"]
        valid_kwargs = ImagesKwargs

    class TinyProcessor(ProcessorMixin):
        def __init__(self, image_processor=None, chat_template=None):
            super().__init__(image_processor, chat_template=chat_template)

    class TinyConfig:
        model_type = "tiny"

    TinyImageProcessor().save(dst=tmp_path)
    config = TinyConfig()
    captured = {}

    def fake_sub_processor_class(
        native_cls, processor_cls, attribute, path, *, model_type, config=None, backend=None, **kwargs
    ):
        captured.update(
            processor_cls=processor_cls,
            attribute=attribute,
            model_type=model_type,
            config=config,
            backend=backend,
            kwargs=kwargs,
        )
        return TinyImageProcessor

    monkeypatch.setattr(NativeProcessor, "sub_processor_class", classmethod(fake_sub_processor_class))
    processor = TinyProcessor.load(src=tmp_path, config=config, backend="pil", model_type="tiny", auth="fixture-credential")

    assert isinstance(processor.image_processor, TinyImageProcessor)
    assert captured["processor_cls"] is TinyProcessor
    assert captured["attribute"] == "image_processor"
    assert captured["model_type"] == "tiny"
    assert captured["config"] is config
    assert captured["backend"] == "pil"
    assert captured["kwargs"]["token"] == "fixture-credential"
    assert "fixture-credential" not in processor.to_json_string()
    assert not {"config", "backend", "model_type"}.intersection(captured["kwargs"])


@pytest.mark.parametrize("auth", [True, False, " "])
def test_processor_rejects_invalid_auth_before_resolution(tmp_path, auth):
    error = TypeError if isinstance(auth, bool) else ValueError
    with pytest.raises(error, match="auth must be"):
        ProcessorMixin.load(src=tmp_path, auth=auth)


def test_processor_forwards_auth_to_nested_tokenizer(tmp_path, monkeypatch):
    from gptqmodel.models.ports.native.auto import NativeTokenizer

    calls = []

    def load(src, *, auth, subfolder, revision):
        calls.append((src, auth, subfolder, revision))
        return object()

    monkeypatch.setattr(NativeTokenizer, "load", staticmethod(load))
    ProcessorMixin._load_tokenizer(
        "tokenizer", tmp_path, token="fixture-credential", subfolder="speech", revision="fixture-revision"
    )
    assert calls == [(tmp_path, "fixture-credential", "speech", "fixture-revision")]


@pytest.mark.parametrize("kind", ["image", "video", "audio"])
def test_media_load_forwards_credentials_only_to_hub(tmp_path, monkeypatch, kind):
    from gptqmodel.models.ports.runtime import (
        BaseImageProcessor,
        BaseVideoProcessor,
        feature_extraction,
        image_processing_base,
        video_processing_utils,
    )

    loader, module = {
        "image": (BaseImageProcessor, image_processing_base),
        "video": (BaseVideoProcessor, video_processing_utils),
        "audio": (FeatureExtractionMixin, feature_extraction),
    }[kind]
    folder = tmp_path / "assets"
    folder.mkdir()
    loader().save(dst=folder)
    requests = []
    cached_file = module.cached_file

    def resolve(src, filename, **kwargs):
        requests.append((kwargs["token"], kwargs["revision"], kwargs["subfolder"]))
        return cached_file(src, filename, **kwargs)

    monkeypatch.setattr(module, "cached_file", resolve)
    for invalid in (True, False):
        with pytest.raises(TypeError, match="auth must be"):
            loader.load(src=tmp_path, auth=invalid)
    assert not requests
    loaded = loader.load(src=tmp_path, auth="fixture-credential", revision="fixture-rev", subfolder="assets")
    assert set(requests) == {("fixture-credential", "fixture-rev", "assets")}
    assert "fixture-credential" not in loaded.to_json_string()
