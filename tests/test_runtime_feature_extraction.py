# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0
"""Parity and identity tests for package-owned feature-extraction primitives."""

import ast
from pathlib import Path

import numpy as np
import pytest
import torch
from transformers import feature_extraction_sequence_utils as framework_sequence
from transformers import feature_extraction_utils as framework_features

from gptqmodel.models.ports.runtime import (
    BatchFeature,
    FeatureExtractionMixin,
    ProcessorMixin,
    PushToHubMixin,
    SequenceFeatureExtractor,
)
from gptqmodel.models.ports.runtime import tokenization as runtime_tokenization
from gptqmodel.models.ports.runtime.processing import _adopt_batch_feature, _OwnedProcessorSupport


def test_batch_feature_matches_framework_conversion():
    data = {
        "input_values": [[1.0, 2.0], [3.0, 4.0]],
        "labels": [1, 2],
        "metadata": "keep",
    }
    ours = BatchFeature(data, tensor_type="np")
    theirs = framework_features.BatchFeature(data, tensor_type="np")

    assert list(ours) == list(theirs)
    assert isinstance(ours.input_values, np.ndarray)
    np.testing.assert_array_equal(ours.input_values, theirs.input_values)
    np.testing.assert_array_equal(ours.labels, theirs.labels)
    assert ours.metadata == theirs.metadata == "keep"
    with pytest.raises(KeyError):
        ours[0]
    with pytest.raises(AttributeError):
        _ = ours.missing

    pt_ours = BatchFeature(data, tensor_type="pt")
    pt_theirs = framework_features.BatchFeature(data, tensor_type="pt")
    assert torch.equal(pt_ours.input_values, pt_theirs.input_values)
    assert torch.equal(pt_ours.labels, pt_theirs.labels)


def test_batch_feature_skip_and_to():
    batch = BatchFeature(
        {"input_values": [1, 2], "other": [3, 4]},
        tensor_type="pt",
        skip_tensor_conversion=["other"],
    )
    assert isinstance(batch.input_values, torch.Tensor)
    assert batch.other == [3, 4]

    batch["input_values"] = torch.tensor([1.0, 2.0])
    batch.to(dtype=torch.float16)
    assert batch.input_values.dtype == torch.float16


@pytest.mark.parametrize("return_tensors", [None, "np", "pt"])
@pytest.mark.parametrize("padding_side", ["right", "left"])
@pytest.mark.parametrize("padding", [True, False, "max_length"])
def test_sequence_feature_extractor_pad_matches_framework(return_tensors, padding_side, padding):
    class Ours(SequenceFeatureExtractor):
        model_input_names = ["input_values"]

    class Theirs(framework_sequence.SequenceFeatureExtractor):
        model_input_names = ["input_values"]

    kwargs = {"feature_size": 1, "sampling_rate": 16000, "padding_value": 0.0, "padding_side": padding_side}
    ours = Ours(**kwargs)
    theirs = Theirs(**kwargs)
    inputs = {
        "input_values": [
            np.array([1.0, 2.0, 3.0], dtype=np.float32),
            np.array([4.0, 5.0], dtype=np.float32),
        ]
    }
    pad_kwargs = {"padding": padding, "max_length": 4 if padding == "max_length" else None,
                  "return_tensors": return_tensors}
    try:
        ours_out = ours.pad(inputs, **pad_kwargs)
        ours_error = None
    except ValueError as error:
        ours_out, ours_error = None, str(error)
    try:
        theirs_out = theirs.pad(inputs, **pad_kwargs)
        theirs_error = None
    except ValueError as error:
        theirs_out, theirs_error = None, str(error)
    if ours_error is not None or theirs_error is not None:
        assert (ours_error is None) == (theirs_error is None)
        return

    assert list(ours_out) == list(theirs_out)
    for key in ours_out:
        ours_value = ours_out[key]
        theirs_value = theirs_out[key]
        if isinstance(ours_value, torch.Tensor):
            assert torch.equal(ours_value, theirs_value)
        elif isinstance(ours_value, np.ndarray):
            assert ours_value.dtype == theirs_value.dtype
            assert ours_value.shape == theirs_value.shape
            if ours_value.dtype == object:
                for ours_item, theirs_item in zip(ours_value, theirs_value):
                    np.testing.assert_array_equal(ours_item, theirs_item)
            else:
                np.testing.assert_array_equal(ours_value, theirs_value)
        elif isinstance(ours_value, list):
            assert len(ours_value) == len(theirs_value)
            for ours_item, theirs_item in zip(ours_value, theirs_value):
                np.testing.assert_array_equal(ours_item, theirs_item)
        else:
            assert ours_value == theirs_value


def test_feature_extraction_mixin_save_load_roundtrip(tmp_path):
    class OwnedFeatureExtractor(FeatureExtractionMixin):
        def __init__(self, feature_size=8, sampling_rate=16000, **kwargs):
            super().__init__(feature_size=feature_size, sampling_rate=sampling_rate, **kwargs)

    extractor = OwnedFeatureExtractor(feature_size=16, extra_flag=True)
    assert isinstance(extractor, PushToHubMixin)
    files = extractor.save_pretrained(tmp_path)
    assert files == [str(tmp_path / "preprocessor_config.json")]

    loaded = OwnedFeatureExtractor.from_pretrained(tmp_path)
    assert isinstance(loaded, OwnedFeatureExtractor)
    assert loaded.feature_size == 16
    assert loaded.sampling_rate == 16000
    assert loaded.extra_flag is True

    loaded_dict, unused = OwnedFeatureExtractor.from_pretrained(
        tmp_path, return_unused_kwargs=True, feature_size=32, unknown=1
    )
    assert loaded_dict.feature_size == 32
    assert unused == {"unknown": 1}


def test_processor_mixin_accepts_package_and_framework_feature_extractors():
    class PackageFeatureExtractor(SequenceFeatureExtractor):
        model_input_names = ["input_values"]

    class MinimalProcessor(ProcessorMixin):
        def __init__(self, feature_extractor):
            super().__init__(feature_extractor)

    ours = PackageFeatureExtractor(feature_size=1, sampling_rate=16000, padding_value=0.0)
    processor = MinimalProcessor(ours)
    assert processor.feature_extractor is ours

    framework = framework_sequence.SequenceFeatureExtractor(
        feature_size=1, sampling_rate=16000, padding_value=0.0
    )
    framework_processor = MinimalProcessor(framework)
    assert framework_processor.feature_extractor is framework


def test_processor_mixin_accepts_package_tokenizer_base():
    class MinimalProcessor(ProcessorMixin):
        attributes = ["tokenizer"]

        def __init__(self, tokenizer):
            super().__init__(tokenizer)

    tokenizer = object.__new__(runtime_tokenization.PythonBackend)
    processor = MinimalProcessor(tokenizer)
    assert processor.tokenizer is tokenizer


def test_processor_to_dict_serializes_package_feature_extractor():
    class PackageFeatureExtractor(SequenceFeatureExtractor):
        model_input_names = ["input_values"]

    class MinimalProcessor(ProcessorMixin):
        def __init__(self, feature_extractor):
            super().__init__(feature_extractor)

    processor = MinimalProcessor(
        PackageFeatureExtractor(feature_size=1, sampling_rate=16000, padding_value=0.0)
    )
    serialized = processor.to_dict()
    assert serialized["feature_extractor"]["feature_extractor_type"] == "PackageFeatureExtractor"
    assert serialized["processor_class"] == "MinimalProcessor"


def test_processor_call_adopts_framework_batch_feature():
    class FakeFrameworkProcessor:
        def __call__(self):
            return framework_features.BatchFeature({"input_values": [1.0, 2.0]}, tensor_type="np")

    class Adapted(_OwnedProcessorSupport, FakeFrameworkProcessor):
        pass

    result = Adapted()()
    assert isinstance(result, BatchFeature)
    np.testing.assert_array_equal(result.input_values, np.array([1.0, 2.0]))
    assert isinstance(_adopt_batch_feature(result), BatchFeature)


def test_runtime_feature_extraction_does_not_import_framework_feature_modules():
    runtime = Path("gptqmodel/models/ports/runtime")
    tree = ast.parse((runtime / "feature_extraction.py").read_text())
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            assert all(not alias.name.startswith("transformers") for alias in node.names)
        elif isinstance(node, ast.ImportFrom) and node.module:
            assert not node.module.startswith("transformers")

    for filename in ("image_processing.py", "processing.py"):
        tree = ast.parse((runtime / filename).read_text())
        for node in ast.walk(tree):
            if isinstance(node, ast.ImportFrom) and node.module:
                assert not node.module.startswith("transformers.feature_extraction")


def test_feature_extractor_register_for_auto_class():
    class Registered(FeatureExtractionMixin):
        pass

    Registered.register_for_auto_class()
    assert Registered._auto_class == "AutoFeatureExtractor"
