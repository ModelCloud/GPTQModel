# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0
"""HunyuanOCR checkpoint aliases, XD-RoPE, and private image dispatch."""

import hashlib
import json
from collections import defaultdict

import pytest
import torch

from gptqmodel_torch import BatchingConfig, KVCacheConfig, RadixConfig
from tests.test_standalone_beam import unpack_weights
from tests.test_standalone_llama import _worker


def _release_key(name):
    if name.startswith("model.language_model."):
        return "model." + name.removeprefix("model.language_model.")
    if name.startswith("model.vision_tower."):
        key = "vit." + name.removeprefix("model.vision_tower.")
        for canonical, legacy in (
            (".layer_norm1.", ".input_layernorm."), (".layer_norm2.", ".post_attn_layernorm."),
            (".mlp.up.", ".mlp.dense_h_to_4h."), (".mlp.down.", ".mlp.dense_4h_to_h."),
            (".patch_merger.", ".perceive."), (".proj_conv.", ".proj.0."), (".proj_out.", ".proj.2."),
        ):
            key = key.replace(canonical, legacy)
        return key
    return name


@pytest.fixture(scope="module", params=("gemm", "gptq_v2"))
def hunyuan_ocr_checkpoint(request, tmp_path_factory):
    from safetensors.torch import save_file
    from transformers import HunYuanVLConfig, HunYuanVLForConditionalGeneration

    from gptqmodel_torch.checkpoint import checkpoint_tensors

    config = HunYuanVLConfig(
        image_token_id=63, tie_word_embeddings=True,
        text_config={
            "hidden_size": 32, "intermediate_size": 64, "num_hidden_layers": 2, "tie_word_embeddings": True,
            "num_attention_heads": 4, "num_key_value_heads": 2, "head_dim": 8, "vocab_size": 64,
            "rope_parameters": {
                "rope_type": "xdrope", "xdrope_section": [1, 1, 1, 1], "rope_theta": 10000.0,
                "alpha": 12.0, "factor": 1.0,
            },
        },
        vision_config={
            "hidden_size": 16, "intermediate_size": 32, "num_hidden_layers": 2, "num_attention_heads": 4,
            "patch_size": 2, "max_image_size": 16, "spatial_merge_size": 2, "out_hidden_size": 32,
        },
    )
    with torch.random.fork_rng(devices=[]), torch.no_grad():
        torch.manual_seed(885)
        oracle = HunYuanVLForConditionalGeneration(config).eval()
        for name, parameter in oracle.named_parameters():
            if "norm" not in name:
                parameter.normal_(std=0.08)
    kind = request.param
    source = tmp_path_factory.mktemp("hunyuan-ocr")
    payload = config.to_dict()
    if kind == "gemm":
        text = payload.pop("text_config")
        payload.update({key: text[key] for key in (
            "hidden_size", "intermediate_size", "num_hidden_layers", "num_attention_heads", "num_key_value_heads",
        )})
        payload.update(attention_head_dim=8, org_vocab_size=64, rope_scaling={
            "type": "xdrope", "xdrope_section": [1, 1, 1, 1], "alpha": 12.0, "factor": 1.0,
        })
    (source / "config.json").write_text(json.dumps(payload | {"architectures": ["HunYuanVLForConditionalGeneration"]}))
    save_file({_release_key(key): val for key, val in oracle.state_dict().items() if key != "lm_head.weight"},
              source / "model.safetensors")
    packed = source / "packed"
    _worker("convert" if kind == "gemm" else "convert_gptq_v2", source, "cpu", packed)
    tensors = dict(checkpoint_tensors(packed))
    packed_names = {name for name in tensors if name.endswith(".qweight")}
    assert len(packed_names) == 14
    assert all(name.startswith("model.language_model.layers.") for name in packed_names)
    for name, weights in oracle.state_dict().items():
        if name.startswith("model.vision_tower."):
            assert torch.equal(weights, tensors[name]), name
    dense = unpack_weights(tensors, kind, 32, torch.float32)
    dense["lm_head.weight"] = dense["model.language_model.embed_tokens.weight"]
    oracle.load_state_dict(dense, strict=True)
    return packed, oracle


@pytest.mark.parametrize("device", ["cpu", pytest.param("cuda", marks=pytest.mark.skipif(
    not torch.cuda.is_available(), reason="CUDA is required",
))])
@torch.inference_mode()
def test_hunyuan_ocr_patch_order_rotary_and_paged_generation(hunyuan_ocr_checkpoint, device):
    from gptqmodel_torch import load_checkpoint

    packed, reference = hunyuan_ocr_checkpoint
    model = load_checkpoint(packed, device=device)
    oracle = reference.to(device)
    assert model.get_input_embeddings().weight is model.lm_head.weight
    grids = torch.tensor([[1, 4, 6], [1, 4, 6]], device=device)
    rng = torch.Generator().manual_seed(874)
    pixels = torch.randn(48, 12, generator=rng).to(device)
    prompt = torch.tensor([[2] + [63] * 10 + [4, 3, 12]], device=device)
    typ = (prompt == 63).int()
    pair = torch.cat((prompt, prompt), dim=1)
    expected_position, _ = oracle.model.get_rope_index(pair, (pair == 63).int(), image_grid_thw=grids)
    actual_position = model._media_positions(pair == 63, [(4, 6)] * 2, torch.arange(pair.size(1), device=device)[None])
    assert torch.equal(actual_position, expected_position)
    assert tuple(actual_position[:, 0, 3].tolist()) == (3, 1, 0, 0)
    assert actual_position[3, 0, prompt.size(1) + 3].item() == 1
    with pytest.raises(ValueError, match="placeholder span"):
        model(prompt[:, 2:], pixel_values=pixels[:24], image_grid_thw=grids[:1])
    with pytest.raises(ValueError, match="whole spatial"):
        model(prompt, pixel_values=pixels[:24], image_grid_thw=torch.tensor([[1, 3, 8]], device=device))
    with pytest.raises(ValueError, match="mm_token_type_ids"):
        model(prompt, pixel_values=pixels[:24], image_grid_thw=grids[:1], mm_token_type_ids=torch.zeros_like(typ))

    features = model.get_image_features(pixels, grids)
    control_features = oracle.get_image_features(pixels, image_grid_thw=grids).pooler_output
    assert not torch.equal(*features)
    for candidate, expected in zip(features, control_features, strict=True):
        torch.testing.assert_close(candidate, expected, atol=8e-5, rtol=8e-5)

    requests = [
        {"pixel_values": patches, "image_grid_thw": grids[i:i + 1], "mm_token_type_ids": typ}
        for i, patches in enumerate(pixels.split(24))
    ]
    expected = defaultdict(list)
    for i, values in enumerate(requests):
        ref = oracle(prompt, **values, use_cache=True)
        run = model(prompt, **values, use_cache=True)
        for step in range(3):
            torch.testing.assert_close(run.logits, ref.logits, atol=8e-5, rtol=8e-5)
            token = ref.logits[:, -1:].argmax(-1)
            expected[i].append(token.item())
            if step < 2:
                ref = oracle(token, cache=ref.cache, use_cache=True)
                run = model(token, cache=run.cache, use_cache=True)
    engine = model.continuous_dispatch(kv=KVCacheConfig(backend="paged", tokens_per_page=2, attn="gather", radix=RadixConfig()), batching=BatchingConfig(max_batch_size=3))
    engine.submit("text", [2, 4, 3], max_new_tokens=1)
    while not engine.step():
        pass
    shared = tuple(engine._prefix.values())
    assert shared
    for i, values in enumerate(requests):
        engine.submit(i, prompt[0].tolist(), processor_inputs=values, max_new_tokens=3)
    pixels.zero_()
    events = engine.step()
    first, second = engine._active[0], engine._active[1]
    assert {id(page) for page in first.pages}.isdisjoint(map(id, second.pages))
    assert all(all(page is not old for old in shared) for req in (first, second) for page in req.pages)
    events += engine.step() + engine.step()
    actual = defaultdict(list)
    for key, token, done in events:
        actual[key].append(token)
        assert done == (len(actual[key]) == 3)
    assert actual == expected


def test_released_hunyuan_ocr_projection_inventory():
    from gptqmodel_torch.checkpoint import _source_shapes
    from gptqmodel_torch.hunyuan_vl import StandaloneHunyuanVL

    config = {
        "model_type": "hunyuan_vl", "vision_config": {},
        "rope_scaling": {"type": "xdrope", "xdrope_section": [16] * 4, "alpha": 1000.0},
        "quantization_config": {"quant_method": "awq", "bits": 4, "group_size": 128},
    }
    with torch.device("meta"):
        model = StandaloneHunyuanVL(config)
    shapes, projections = _source_shapes(model)
    assert (len(shapes), len(projections)) == (714, 168)
    digest = hashlib.sha256(json.dumps(shapes, sort_keys=True, separators=(",", ":")).encode()).hexdigest()
    assert digest == "4b946dab7843593855847d33bbfdfe8f36022e5696a46b95ed8f96bb3c75468b"


@pytest.mark.parametrize("hidden_act", ["gelu", "silu"])
def test_vision_patch_merger_uses_configured_activation(hidden_act):
    from transformers.models.hunyuan_vl.configuration_hunyuan_vl import HunYuanVLVisionConfig as RefConfig
    from transformers.models.hunyuan_vl.modeling_hunyuan_vl import HunYuanVLVisionPatchMerger as RefMerger

    from gptqmodel.models.ports.native.hunyuan_vl.configuration_hunyuan_vl import (
        HunYuanVLVisionConfig,
    )
    from gptqmodel.models.ports.native.hunyuan_vl.modeling_hunyuan_vl import (
        HunYuanVLVisionPatchMerger,
    )

    config = {
        "hidden_size": 16,
        "intermediate_size": 32,
        "num_hidden_layers": 1,
        "num_attention_heads": 4,
        "num_key_value_heads": 4,
        "patch_size": 2,
        "spatial_merge_size": 2,
        "temporal_patch_size": 1,
        "out_hidden_size": 32,
        "text_hidden_size": 32,
        "max_image_size": 16,
        "hidden_act": hidden_act,
    }
    torch.manual_seed(0)
    actual = HunYuanVLVisionPatchMerger(HunYuanVLVisionConfig(**config)).eval()
    expected = RefMerger(RefConfig(**config)).eval()
    expected.load_state_dict(actual.state_dict())

    # Rectangular grid: the merger's convolution, activation and newline column must agree.
    hidden_states = torch.randn(1, 4 * 6, 16)
    with torch.inference_mode():
        torch.testing.assert_close(actual(hidden_states, (4, 6)), expected(hidden_states, (4, 6)), rtol=0, atol=0)
