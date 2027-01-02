# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0

import json
from contextlib import nullcontext
from pathlib import Path

import pytest
import torch

from gptqmodel.models.ports.native.llava.configuration_llava import LlavaConfig
from gptqmodel.models.ports.native.llava.modeling_llava import LlavaForConditionalGeneration
from gptqmodel_torch import BatchConfig, KVCacheConfig, RadixConfig
from gptqmodel_torch.conditional_dispatch import ConditionalDispatchAdapter
from gptqmodel_torch.dispatch import ContinuousDispatch


FIXTURES = Path(__file__).parent / "fixtures/ports/native_parity"


def _dispatcher(model):
    return ContinuousDispatch(
        model,
        device=model.device,
        dtype=model.dtype,
        vocab_size=model.config.get_text_config(decoder=True).vocab_size,
        conditional=ConditionalDispatchAdapter(model, model.device),
        kv=KVCacheConfig(backend="paged", tokens_per_page=2, attn="gather", radix=RadixConfig(max_pages=16)),
        batching=BatchConfig(batch=2),

    )


@pytest.mark.parametrize(
    "device",
    ["cpu", pytest.param("cuda", marks=pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA unavailable"))],
)
@torch.inference_mode()
def test_same_text_different_images_prefill_and_decode_privately(device):
    torch.manual_seed(14)
    config = LlavaConfig.from_dict(json.loads((FIXTURES / "llava.json").read_text())["config"])
    model = LlavaForConditionalGeneration.build(config, attn_implementation="eager").to(device).eval()
    text = torch.tensor([[4] + [config.image_token_id] * config.image_seq_length], device=device)
    images = [torch.randn(1, 3, 8, 8).to(device) for _ in range(2)]
    expected = []
    for pixels in images:
        result = model.generate(
            input_ids=text,
            pixel_values=pixels,
            attention_mask=torch.ones_like(text),
            max_new_tokens=3,
            do_sample=False,
            eos_token_id=None,
        )
        expected.append(result[:, text.size(1) :].flatten().tolist())
    assert expected[0] != expected[1]
    encoded_image = model.get_image_features(images[1], return_dict=True)
    dispatcher = _dispatcher(model)
    seen = []
    handle = model.model.vision_tower.register_forward_hook(lambda *_: seen.append(True))
    generated = [[], []]
    try:
        submit_stream = nullcontext()
        if device == "cuda":
            producer = torch.cuda.Stream()
            producer.wait_stream(torch.cuda.current_stream())
            submit_stream = torch.cuda.stream(producer)
        with submit_stream:
            for i, pixels in enumerate(images):
                dispatcher.submit(
                    i, text[0], max_new_tokens=3, processor_inputs={"input_ids": text, "pixel_values": pixels}
                )
        for _ in range(3):
            for i, token, _ in dispatcher.step():
                generated[i].append(token)
        assert generated == expected
        assert len(seen) == 2
        dispatcher.submit(
            "encoded", text[0], max_new_tokens=3, processor_inputs={"mm_encoder_outputs": {"image": encoded_image}}
        )
        assert [dispatcher.step()[0][1] for _ in range(3)] == expected[1]
        assert len(seen) == 2
        assert not dispatcher._prefix
    finally:
        handle.remove()


@torch.inference_mode()
def test_qwen_visual_positions_are_restored_between_requests():
    from gptqmodel.models.ports.native.qwen2_vl.configuration_qwen2_vl import Qwen2VLConfig
    from gptqmodel.models.ports.native.qwen2_vl.modeling_qwen2_vl import Qwen2VLForConditionalGeneration

    torch.manual_seed(52)
    config = Qwen2VLConfig.from_dict(json.loads((FIXTURES / "qwen2_vl.json").read_text())["config"])
    model = Qwen2VLForConditionalGeneration.build(config, attn_implementation="eager").eval()
    tokens = torch.tensor([[3, 4, 4, 4, 4, 8]])
    types = torch.tensor([[0, 1, 1, 1, 1, 0]])
    pixels = torch.randn(4, 1176)
    dispatcher = _dispatcher(model)
    deltas = []
    for idx, shape in enumerate(([1, 2, 2], [1, 1, 4])):
        grid = torch.tensor([shape])
        expected = model.model.get_rope_index(tokens, types, grid)[1]
        deltas.append(expected)
        dispatcher.submit(
            idx,
            tokens[0],
            max_new_tokens=2,
            processor_inputs={
                "image_grid_thw": grid,
                "pixel_values": pixels,
                "mm_token_type_ids": types,
            },
        )
    assert not torch.equal(*deltas)
    original = torch.tensor([[39]])
    model.model.rope_deltas = original
    observed = []
    handle = model.model.register_forward_hook(lambda mod, *args: observed.append(mod.rope_deltas.clone()))
    try:
        dispatcher.step()
        assert model.model.rope_deltas is original
        dispatcher.step()
        assert model.model.rope_deltas is original
        assert all(torch.equal(a, b) for a, b in zip(observed, deltas * 2, strict=True))
    finally:
        handle.remove()


@torch.inference_mode()
def test_mllama_cached_image_cross_attention_matches_full_forward():
    from gptqmodel.models.ports.native.mllama.configuration_mllama import MllamaConfig
    from gptqmodel.models.ports.native.mllama.modeling_mllama import MllamaForConditionalGeneration

    torch.manual_seed(817)
    text_config = json.loads((FIXTURES / "mllama.json").read_text())["config"]
    text_config.update(cross_attention_layers=[1], num_hidden_layers=3)
    config = MllamaConfig(
        text_config=text_config,
        image_token_index=text_config["vocab_size"],
        vision_config={
            "image_size": 8,
            "patch_size": 4,
            "max_num_tiles": 1,
            "supported_aspect_ratios": [[1, 1]],
            "num_attention_heads": 4,
            "hidden_size": 32,
            "intermediate_size": 48,
            "vision_output_dim": 32,
            "num_hidden_layers": 1,
            "num_global_layers": 1,
            "intermediate_layers_indices": [],
        },
    )
    model = MllamaForConditionalGeneration.build(config, attn_implementation="eager").eval()
    model.config.model_type = "renamed_cross_attention_model"
    model.model.language_model.layers[1].cross_attn_attn_gate.fill_(1.0)
    tokens = torch.tensor([[config.image_token_index, 12, 13]])
    media = {
        "pixel_values": torch.randn(1, 1, 1, 3, 8, 8),
        "aspect_ratio_ids": torch.ones(1, 1, dtype=torch.long),
        "aspect_ratio_mask": torch.ones(1, 1, 1, dtype=torch.long),
    }
    mask = torch.ones(1, tokens.size(1), 1, 1, dtype=torch.long)
    expected = []
    for _ in range(3):
        next_logits = model(input_ids=tokens, **media, cross_attention_mask=mask, use_cache=False).logits[:, -1]
        expected.append(next_logits)
        tokens = torch.cat([tokens, next_logits.argmax(-1, keepdim=True)], dim=1)
        mask = torch.cat([mask, mask[:, -1:]], dim=1)
    dispatcher = _dispatcher(model)
    dispatcher.submit(
        "image", tokens[0, :3], max_new_tokens=3, processor_inputs={**media, "cross_attention_mask": mask[:, :3]}
    )
    seen = []
    handle = model.register_forward_hook(lambda mod, args, out: seen.append(out.logits[:, -1]))
    try:
        for _ in range(3):
            dispatcher.step()
        for actual, want in zip(seen, expected, strict=True):
            torch.testing.assert_close(actual, want, rtol=1e-5, atol=1e-6)
    finally:
        handle.remove()


def _processor_models():
    for fixture in sorted(FIXTURES.glob("*.json")):
        spec = json.loads(fixture.read_text())
        if not {"pixel_values", "input_features"}.intersection(spec["float_inputs"]):
            continue
        for module_name, class_name in spec["model_classes"]:
            if class_name.endswith("ForConditionalGeneration"):
                yield pytest.param(fixture.stem, spec, module_name, class_name, id=class_name)


@pytest.mark.parametrize(("family", "spec", "module_name", "class_name"), _processor_models())
@torch.inference_mode()
def test_processor_prompt_and_decode_matches_native_generation(family, spec, module_name, class_name):
    from importlib import import_module

    from eager_ssm_kernels import eager_torch_ssm_kernels

    from tests.test_native_port_parity import _inputs

    base = f"gptqmodel.models.ports.native.{family}."
    config_cls = getattr(import_module(base + spec["config_module"]), spec["config_class"])
    model_cls = getattr(import_module(base + module_name), class_name)
    config = config_cls.from_dict(spec["config"])
    torch.manual_seed(10)
    model = model_cls.build(config, attn_implementation="eager").eval()

    # These fixtures use equal media counts per row. Patch-packed families
    # concatenate their rows along a patch axis instead of a text batch axis.
    processor = _inputs(family, spec)
    batch = processor["input_ids"].size(0)
    processor = {
        key: value[: max(1, value.size(0) // batch)] if torch.is_tensor(value) and value.ndim else value
        for key, value in processor.items()
        if key != "labels"
    }
    if family == "minicpmv4_6":
        width = int(processor["target_sizes"].prod()) * config.vision_config.patch_size
        processor["pixel_values"] = processor["pixel_values"][..., :width]
    with eager_torch_ssm_kernels():
        expected = model.generate(**processor, max_new_tokens=2, do_sample=False, eos_token_id=None)
        dispatch = _dispatcher(model)
        dispatch.submit("media", processor["input_ids"][0], processor_inputs=processor, max_new_tokens=2)
        assert [dispatch.step()[0][1] for _ in range(2)] == expected[0, -2:].tolist()
