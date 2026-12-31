# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0
"""Standalone InternVL checkpoints, tiled image embeddings and paged continuation."""

import hashlib
import json
from copy import deepcopy

import pytest
import torch

from gptqmodel_torch import KVCacheConfig, RadixConfig
from tests.test_standalone_llama import _worker


def _published_key(name):
    aliases = (
        ("model.language_model.", "language_model.model."),
        ("lm_head.", "language_model.lm_head."),
        ("model.vision_tower.", "vision_tower."),
        ("model.multi_modal_projector.", "multi_modal_projector."),
    )
    for canonical, published in aliases:
        if name.startswith(canonical):
            tail = name.removeprefix(canonical)
            if canonical == "model.vision_tower.":
                tail = tail.replace(".self_attn.", ".attention.")
            return published + tail
    raise AssertionError(f"Unexpected InternVL tensor {name}")


@pytest.fixture(scope="module", params=["qwen2", "qwen3"])
def internvl(request, tmp_path_factory):
    from safetensors.torch import save_file

    from gptqmodel.models.ports.native.internvl.configuration_internvl import InternVLConfig
    from gptqmodel.models.ports.native.internvl.modeling_internvl import InternVLForConditionalGeneration

    text_type = request.param
    config = InternVLConfig(
        image_token_id=91, image_seq_length=4, tie_word_embeddings=False,
        vision_config={
            "hidden_size": 16, "intermediate_size": 32, "num_hidden_layers": 2, "num_attention_heads": 4,
            "image_size": 16, "patch_size": 4, "use_qk_norm": text_type == "qwen2",
        },
        text_config={
            "model_type": text_type, "hidden_size": 32, "intermediate_size": 64, "num_hidden_layers": 2,
            "num_attention_heads": 4, "num_key_value_heads": 2, "head_dim": 8, "vocab_size": 96,
        },
    )
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(3448)
        native = InternVLForConditionalGeneration.build(config, attn_implementation="sdpa").half().eval()
    root = tmp_path_factory.mktemp(f"internvl-{text_type}")
    source = root / "source"
    source.mkdir()
    payload = config.to_dict()
    payload.pop("tie_word_embeddings")
    payload["text_config"].pop("tie_word_embeddings", None)
    payload["auto_map"] = {"AutoModelForImageTextToText": "fail.Model"}
    (source / "config.json").write_text(json.dumps(payload))
    (source / "fail.py").write_text("raise AssertionError('checkpoint Python executed')\n")
    save_file({_published_key(name): value for name, value in native.state_dict().items()}, source / "model.safetensors")
    packed = {}
    for mode in ("convert", "convert_gptq_v2"):
        packed[mode] = root / mode
        _worker(mode, source, "cpu", packed[mode])
    return native, packed


@pytest.mark.parametrize("format_", ["convert", "convert_gptq_v2"])
@pytest.mark.parametrize("device", ["cpu", pytest.param("cuda", marks=pytest.mark.skipif(
    not torch.cuda.is_available(), reason="CUDA required",
))])
@torch.inference_mode()
def test_internvl_packed_tiles_and_interleaved_decode(internvl, format_, device):
    from gptqmodel_torch import load_checkpoint
    from gptqmodel_torch.gptq import GPTQLinear
    from gptqmodel_torch.llama import _AWQLinear

    native, paths = internvl
    model = load_checkpoint(paths[format_], device=device)
    oracle = deepcopy(native).to(device)
    assert model.lm_head.weight is not model.get_input_embeddings().weight
    for name, module in model.named_modules():
        if isinstance(module, (_AWQLinear, GPTQLinear)):
            assert name.startswith("model.language_model.layers.")
            identity = torch.eye(module.in_features, device=device, dtype=model.dtype)
            oracle.get_submodule(name).weight.copy_(module(identity).T)

    generator = torch.Generator().manual_seed(1294)
    tiles = torch.randn((2, 3, 16, 16), generator=generator).to(device, model.dtype)
    media = (tiles, tiles.flip(0))
    ids = torch.tensor([[3, *([91] * 4), 8, *([91] * 4), 6, 11]], device=device)
    interpolated = torch.randn((1, 3, 24, 24), generator=generator).to(device, model.dtype)
    projected = oracle.get_image_features(interpolated, vision_feature_layer=-2).pooler_output
    torch.testing.assert_close(model.get_image_features(interpolated, vision_feature_layer=-2), projected,
                               atol=1e-3, rtol=3e-3)
    expected = []
    for pixels in media:
        features = oracle.get_image_features(pixels).pooler_output
        torch.testing.assert_close(model.get_image_features(pixels), features, atol=1e-3, rtol=3e-3)
        native_output = oracle(ids, pixel_values=pixels, use_cache=True)
        direct = model(ids, pixel_values=pixels, use_cache=True)
        torch.testing.assert_close(direct.logits, native_output.logits, atol=1e-3, rtol=3e-3)
        prefix = model(ids[:, :-2], pixel_values=pixels, use_cache=True)
        suffix = model(ids[:, -2:], cache=prefix.cache, use_cache=True)
        torch.testing.assert_close(suffix.logits, direct.logits[:, -2:], atol=1e-3, rtol=3e-3)
        generated = []
        for _ in range(3):
            token = native_output.logits[0, -1].argmax().item()
            generated.append(token)
            native_output = oracle(ids.new_tensor([[token]]), cache=native_output.cache, use_cache=True)
        expected.append(generated)

    dispatcher = model.continuous_dispatch(kv=KVCacheConfig(backend="paged", tokens_per_page=2, attn="gather", radix=RadixConfig()))
    calls = []
    hook = model.model.vision_tower.register_forward_hook(lambda *_: calls.append(True))
    observed = [[], []]
    try:
        for step in range(12):
            if step in (0, 2):
                index = step // 2
                dispatcher.submit(index, ids[0], processor_inputs={"pixel_values": media[index]}, max_new_tokens=3)
            for index, token, _ in dispatcher.step():
                observed[index].append(token)
    finally:
        hook.remove()
    assert observed == expected and len(calls) == 2
    assert not dispatcher._prefix
    with pytest.raises(ValueError, match="image placeholder tokens"):
        model(ids, pixel_values=tiles[:1])


@pytest.mark.parametrize(("width", "intermediate", "heads", "layers", "count", "digest"), [
    (1024, 3072, 16, 28, 753, "5c105d7e1fee39e0f3da3465ef5233fe3a25a83a1ee2d1f668980d39e2935171"),
    (2048, 6144, 16, 28, 753, "7a4dd32f5556c0cbe496a72658f700946ed3f6b7108df917e7fc29c5c555b3af"),
    (2560, 9728, 32, 36, 841, "4fa5aa2578fa887dc9e70d562692491890664e9bfb95920f15b32d503ad6114c"),
])
def test_internvl_released_headers(width, intermediate, heads, layers, count, digest):
    from gptqmodel_torch.checkpoint import _source_shapes
    from gptqmodel_torch.llama import decoder_class

    config = {
        "model_type": "internvl", "architectures": ["InternVLForConditionalGeneration"], "image_seq_length": 256,
        "image_token_id": 151671, "downsample_ratio": 0.5,
        "text_config": {
            "model_type": "qwen3", "hidden_size": width, "intermediate_size": intermediate,
            "num_attention_heads": heads, "num_key_value_heads": 8, "head_dim": 128,
            "num_hidden_layers": layers, "vocab_size": 151936,
        },
        "quantization_config": {"quant_method": "awq", "bits": 4, "group_size": 128, "zero_point": True},
    }
    with torch.device("meta"):
        model = decoder_class(config)(config)
    shapes, projections = _source_shapes(model)
    assert len(shapes) == count and len(projections) == 7 * layers
    published = {_published_key(key): shape for key, shape in shapes.items()}
    assert hashlib.sha256(json.dumps(published, sort_keys=True, separators=(",", ":")).encode()).hexdigest() == digest
