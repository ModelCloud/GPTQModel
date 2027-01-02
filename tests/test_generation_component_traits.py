# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0
"""Exercise bound input routing and the transition from compiled to eager decode."""

import ast
from pathlib import Path
from types import SimpleNamespace as NS

import pytest
import torch

from gptqmodel.models.ports.runtime.generation_mixin import GenerationMixin
from gptqmodel_torch.encoder_traits import EncoderInputTraits
from gptqmodel_torch.execution_traits import CompileTraits
from gptqmodel_torch.placement_traits import publish_targets, update_placement


def test_decode_decision_uses_execution_and_storage_separately():
    model = NS(device=NS(type="cuda"), compile_traits=CompileTraits())
    config = NS(disable_compile=False, compile_config=None)
    kwargs = {"cache": NS(is_compileable=True)}

    def eligible():
        return GenerationMixin._valid_auto_compile_criteria(model, kwargs, config)

    assert eligible()
    model.compile_traits = CompileTraits(decode=False)
    assert not eligible()
    model.compile_traits = CompileTraits()
    update_placement(model, tensor_parallel_size=2)
    targets = {"": NS(execution="cuda:1", storage="cpu", offloaded=True)}
    assert publish_targets(model, targets) == {"": "cpu"}
    assert not eligible()
    assert not model.placement_traits.single_device
    targets[""] = NS(execution="cuda:1", storage="cuda:1", offloaded=False)
    targets["layer"] = NS(execution="cuda:2", storage="cuda:2", offloaded=False)
    publish_targets(model, targets)
    assert eligible()
    assert model.placement_traits.tensor_parallel_size == 2
    assert not model.placement_traits.single_device
    update_placement(model, quantizer_compilable=False)
    assert not eligible()


def test_variadic_encoder_receives_mask_without_decoder_state():
    class Encoder:
        encoder_inputs = EncoderInputTraits("input_ids", ("attention_mask",))

        def __call__(self, **options):
            assert "decoder_input_ids" not in options
            return options["input_ids"] * options["attention_mask"]

    tokens = torch.tensor([[3, 7]])
    kwargs = {"attention_mask": torch.tensor([[1, 0]]), "decoder_input_ids": tokens}
    result = GenerationMixin._prepare_text_encoder_decoder_kwargs_for_generation(
        NS(get_encoder=Encoder), tokens, kwargs, "input_ids", NS(output_attentions=False, output_hidden_states=False)
    )
    assert result["encoder_outputs"].tolist() == [[3, 0]]


def test_variadic_media_encoders_share_metadata_and_consume_only_active_inputs():
    class Media(GenerationMixin):
        input_modalities = ("image", "video")
        image_inputs = EncoderInputTraits("pixels", ("scale",))
        video_inputs = EncoderInputTraits("frames", ("scale",))

        def get_image_features(self, **options):
            return options["pixels"] * options["scale"]

        def get_video_features(self, **options):
            return options["frames"] * options["scale"]

    model = Media()
    model.base_model = model
    encode = model._prepare_multimodal_encoder_kwargs_for_generation
    assert encode({"pixels": 3, "frames": 4, "scale": 5, "mask": 1}) == {
        "mm_encoder_outputs": {"image": 15, "video": 20}, "mask": 1,
    }
    assert encode({"scale": 2})["scale"] == 2
    with pytest.raises(ValueError, match="raw pixels"):
        encode({"pixels": 1, "mm_encoder_outputs": {"image": 3}})


def test_runtime_uses_owned_declarations():
    runtime = Path(__file__).resolve().parents[1] / "gptqmodel/models/ports/runtime"
    tree = ast.parse((runtime / "generation_mixin.py").read_text())
    forbidden = {"hf_quantizer", "hf_device_map", "_tp_size"}
    for node in ast.walk(tree):
        if isinstance(node, ast.Attribute):
            assert node.attr not in forbidden
        if isinstance(node, ast.Constant) and isinstance(node.value, str):
            assert node.value not in forbidden
        if isinstance(node, ast.FunctionDef) and node.name in (
            "_prepare_text_encoder_decoder_kwargs_for_generation", "_prepare_multimodal_encoder_kwargs_for_generation",
        ):
            assert not any(isinstance(n, ast.Attribute) and n.attr == "signature" for n in ast.walk(node))
