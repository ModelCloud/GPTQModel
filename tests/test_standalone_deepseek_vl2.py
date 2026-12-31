# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0
"""Packed DeepSeek-VL2 generation with both attention and routing layouts."""

import pytest
import torch
from safetensors.torch import save_file

from gptqmodel_torch import BatchingConfig, KVCacheConfig, RadixConfig, load_checkpoint
from gptqmodel_torch.checkpoint import checkpoint_tensors, quantize_checkpoint
from tests.test_standalone_beam import unpack_weights


def _reference_config(layout):
    pytest.importorskip("einops")
    pytest.importorskip("timm")
    from gptqmodel.models.ports.deepseek_vl_v2.configuration_deepseek_vl_v2 import DeepseekVLV2Config

    language = {
        "vocab_size": 64, "hidden_size": 32, "intermediate_size": 64, "moe_intermediate_size": 32,
        "num_hidden_layers": 2, "num_attention_heads": 4, "num_key_value_heads": 2,
        "first_k_dense_replace": 1, "n_routed_experts": 3, "n_shared_experts": 1,
        "num_experts_per_tok": 2, "q_lora_rank": None, "use_mla": layout != "gqa",
        "kv_lora_rank": 16, "qk_rope_head_dim": 8, "qk_nope_head_dim": 8, "v_head_dim": 8,
        "bos_token_id": None, "eos_token_id": None,
    }
    if layout == "corrected":
        language.update(scoring_func="sigmoid", topk_method="noaux_tc", n_group=1, topk_group=1, norm_topk_prob=True)
    config = DeepseekVLV2Config(
        vision_config={"image_size": 10, "patch_size": 2, "width": 16, "heads": 4, "layers": 2, "mlp_ratio": 2.0},
        projector_config={"input_dim": 16, "n_embed": 32, "depth": 3},
        language_config=language,
        global_view_pos="tail" if layout == "corrected" else "head",
    )
    config._attn_implementation = "sdpa"
    config.language_config._attn_implementation = "sdpa"
    return config


def _packed_name(name):
    if name.startswith("vision.blocks."):
        return (
            name.replace(".attn.qkv.", ".self_attn.fused_qkv.")
            .replace(".attn.", ".self_attn.")
            .replace(".norm1.", ".layer_norm1.")
            .replace(".norm2.", ".layer_norm2.")
        )
    return name


def _inputs(device):
    text = torch.tensor([[3, 4, 5, 6]], device=device)
    ids = torch.cat((text, text.new_full((1, 34), 11), text[:, :2]), dim=1)
    pixels = torch.randn(1, 3, 3, 10, 10, device=device)
    media = {
        "images": pixels, "images_seq_mask": ids == 11,
        "images_spatial_crop": torch.tensor([[[2, 1], [0, 0]]], device=device),
    }
    return text, ids, media


def _trace(model, ids, media):
    initial = model(ids, **media, use_cache=True)
    current = initial
    tokens = []
    for _ in range(3):
        token = current.logits[:, -1].argmax(-1, keepdim=True)
        tokens.append(token.item())
        current = model(token, cache=current.cache, use_cache=True)
    return initial.logits, current.logits, tokens


@pytest.mark.parametrize(("layout", "kind", "calibrated"), [
    ("gqa", "gemm", False), ("mla", "gptq_v2", False), ("corrected", "gemm", False),
    ("gqa", "gptq_v2", "text"), ("gqa", "gptq_v2", "image"), ("corrected", "gptq_v2", "image"),
])
@pytest.mark.parametrize("device", ["cpu", pytest.param("cuda", marks=pytest.mark.skipif(
    not torch.cuda.is_available(), reason="requires CUDA",
))])
@torch.inference_mode()
def test_deepseek_vl2_packed_images_cache_and_dispatch(tmp_path, layout, kind, calibrated, device):
    config = _reference_config(layout)
    from gptqmodel.models.ports.deepseek_vl_v2.modeling_deepseek_vl_v2 import DeepseekVLV2ForCausalLM

    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(416)
        source = DeepseekVLV2ForCausalLM(config).eval()
        if layout == "corrected":
            source.language.model.layers[1].mlp.router.e_score_correction_bias.copy_(torch.tensor([0.01, 0.09, -0.05]))
        text, ids, media = _inputs("cpu")

    dense = tmp_path / "dense"
    dense.mkdir()
    config.to_json_file(dense / "config.json")
    save_file(source.state_dict(), dense / "model.safetensors")
    packed = tmp_path / "packed"
    calibration = None
    if calibrated == "text":
        calibration = torch.arange(64).reshape(4, 16)
    if calibrated == "image":
        calibration = [text[0], {"input_ids": ids, "attention_mask": torch.ones_like(ids), **media}]
        projection = source.language.model.layers[0].self_attn.q
        observed = []
        with projection.register_forward_pre_hook(lambda module, args: observed.append(args[0].flatten(0, 1))):
            source(text, use_cache=False)
            source(ids, use_cache=False)
            source(ids, **media, use_cache=False)

        def group_order(rows):
            energy = torch.cat((observed[0], rows)).float().square().sum(0)
            order = energy.argsort(descending=True, stable=True)
            groups = torch.empty_like(order, dtype=torch.int32)
            groups[order] = torch.arange(order.numel(), dtype=torch.int32) // 16
            return groups

        expected_groups = group_order(observed[2])
        assert not expected_groups.equal(group_order(observed[1]))
        invalid = {**calibration[1], "images_seq_mask": torch.zeros_like(ids, dtype=torch.bool)}
        with pytest.raises(ValueError, match="match the projected tiles"):
            quantize_checkpoint(dense, packed, checkpoint_format=kind, group_size=16, calibration_data=[invalid])
        assert not packed.exists()
    quantize_checkpoint(
        dense, packed, checkpoint_format=kind, group_size=16, calibration_data=calibration, desc_act=bool(calibrated),
    )
    tensors = dict(checkpoint_tensors(packed))
    assert sum(name.endswith(".qweight") for name in tensors) == 23
    if calibrated:
        group_map = tensors["language.model.layers.0.self_attn.q.g_idx"]
        assert not torch.equal(group_map, torch.arange(32, dtype=torch.int32) // 16)
        if calibrated == "image":
            torch.testing.assert_close(group_map, expected_groups, atol=0, rtol=0)
    assert "vision.blocks.0.self_attn.fused_qkv.weight" in tensors
    for name, weight in source.state_dict().items():
        if not name.startswith("language."):
            torch.testing.assert_close(tensors[_packed_name(name)], weight, atol=0, rtol=0)
    unpacked = unpack_weights(tensors, kind, 16, torch.float32)
    source.load_state_dict({name: unpacked[_packed_name(name)] for name in source.state_dict()})
    source.to(device)
    actual = load_checkpoint(packed, device=device, dtype=torch.float32)
    text, ids = text.to(device), ids.to(device)
    media = {key: value.to(device) for key, value in media.items()}

    alternate = {**media, "images": media["images"].flip(-1)}
    expected = {}
    for key, tokens, inputs in (("first", ids, media), ("second", ids, alternate), ("text", text, {})):
        want, cached, generated = _trace(source, tokens, inputs)
        got, got_cached, _ = _trace(actual, tokens, inputs)
        torch.testing.assert_close(got, want, atol=1.5e-5, rtol=2e-4)
        torch.testing.assert_close(got_cached, cached, atol=1.5e-5, rtol=2e-4)
        if inputs:
            embeds = source.prepare_inputs_embeds(tokens, **inputs)
            torch.testing.assert_close(actual.media_embeddings(tokens, None, **inputs), embeds, atol=3e-6, rtol=3e-5)
        expected[key] = generated
    batch = {key: torch.cat((value, alternate[key])) for key, value in media.items()}
    batched = actual(ids.repeat(2, 1), **batch).logits
    torch.testing.assert_close(batched, source(ids.repeat(2, 1), **batch).logits, atol=1.5e-5, rtol=2e-4)
    assert (batched[0] - batched[1]).abs().max() > 1e-4
    wrong = batch["images_seq_mask"].clone()
    wrong[0, 3], wrong[1, 5] = True, False
    with pytest.raises(ValueError, match="for each prompt"):
        actual(ids.repeat(2, 1), **{**batch, "images_seq_mask": wrong})
    with pytest.raises(ValueError, match="exceeds the supplied"):
        actual(ids, **{**media, "images_spatial_crop": torch.tensor([[[2, 2]]])})

    engine = actual.continuous_dispatch(kv=KVCacheConfig(backend="paged", tokens_per_page=2, attn="gather", radix=RadixConfig()), batching=BatchingConfig(max_batch_size=3))
    engine.submit("warm", text[0].tolist(), max_new_tokens=1)
    for _ in range(text.size(1)):
        engine.step()
    assert len(engine._prefix) == 2
    engine.submit("first", ids[0].tolist(), processor_inputs=media, max_new_tokens=3)
    media["images"].zero_()
    engine.submit("second", ids[0].tolist(), processor_inputs=alternate, max_new_tokens=3)
    engine.submit("text", text[0].tolist(), max_new_tokens=3)
    generated = {key: [] for key in expected}
    for step in range(7):
        for key, token, done in engine.step():
            generated[key].append(token)
            assert done == (len(generated[key]) == 3)
        if step == 0:
            first, second = [engine._active[key].pages for key in ("first", "second")]
            assert set(map(id, first)).isdisjoint(map(id, second))
    assert generated == expected
