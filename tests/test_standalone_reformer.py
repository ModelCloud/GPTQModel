# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0
"""Reformer checkpoint layout, independent logits, and per-request hash state."""

import hashlib
import json

import pytest
import torch
from safetensors.torch import save_file

from gptqmodel_torch import BatchingConfig, KVCacheConfig, RadixConfig, load_checkpoint
from gptqmodel_torch.checkpoint import checkpoint_tensors, quantize_checkpoint
from tests.test_standalone_beam import unpack_weights


def _upstream_config(axial, *, seed=17):
    from transformers import AutoConfig

    return AutoConfig.for_model(
        "reformer", is_decoder=True, vocab_size=64, hidden_size=32, feed_forward_size=64,
        attn_layers=["local", "lsh"], num_attention_heads=4, attention_head_size=8,
        local_attn_chunk_length=4, lsh_attn_chunk_length=4, hash_seed=seed, num_hashes=2,
        num_buckets=[16, 32], axial_pos_shape=[4, 8], axial_pos_embds_dim=[16, 16],
        max_position_embeddings=32, axial_pos_embds=axial,
    )


@pytest.mark.parametrize(("kind", "axial"), [("gemm", True), ("gptq_v2", False), ("calibrated", True)])
@pytest.mark.parametrize("device", ["cpu", pytest.param("cuda", marks=pytest.mark.skipif(
    not torch.cuda.is_available(), reason="requires CUDA",
))])
@torch.inference_mode()
def test_reformer_packed_chunking_cached_decoding_and_dispatch(tmp_path, kind, axial, device):
    from transformers import AutoModelForCausalLM

    from gptqmodel.models.ports.reformer import ReformerConfig, ReformerModelWithLMHead

    config = _upstream_config(axial)
    fmt = "gptq_v2" if kind == "calibrated" else kind
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(115)
        upstream = AutoModelForCausalLM.from_config(config).eval()
        upstream.lm_head.decoder.bias.uniform_(-0.07, 0.07)
    src = tmp_path / "source"
    src.mkdir()
    config.to_json_file(src / "config.json")
    weights = {key: value.detach().clone() for key, value in upstream.state_dict().items()}
    if fmt == "gptq_v2":
        # Integrated exports may keep only the alias for the projection bias.
        weights["lm_head.bias"] = weights.pop("lm_head.decoder.bias")
    else:
        # Enwik8 includes legacy scalar mask buffers with the released values.
        prefix = "reformer.encoder.layers.1.attention.self_attention"
        weights[f"{prefix}.mask_value_float32"] = torch.tensor(-1e9)
        weights[f"{prefix}.self_mask_value_float16"] = torch.tensor(-1e3)
        assert not torch.equal(weights["lm_head.bias"], weights["lm_head.decoder.bias"])
    save_file(weights, src / "model.safetensors")

    out = tmp_path / "packed"
    options = {}
    if kind == "calibrated":
        options.update(calibration_data=[[1, 5, 7], [1, 3, 4, 9, 2, 5, 7, 12, 11]], desc_act=True)
    quantize_checkpoint(src, out, group_size=16, checkpoint_format=fmt, **options)
    tensors = dict(checkpoint_tensors(out))
    assert sum(name.endswith(".qweight") for name in tensors) == 11
    if kind == "calibrated":
        assert any(
            not torch.equal(weight, torch.arange(weight.numel(), dtype=torch.int32) // 16)
            for key, weight in tensors.items() if key.endswith(".g_idx")
        )
    assert "lm_head.bias" not in tensors
    assert not any("mask_value" in name for name in tensors)
    torch.testing.assert_close(tensors["lm_head.decoder.bias"], upstream.lm_head.decoder.bias, atol=0, rtol=0)
    for name, weight in weights.items():
        if name in tensors:
            torch.testing.assert_close(tensors[name], weight, atol=0, rtol=0)
    dense = unpack_weights(tensors, fmt, 16, torch.float32)
    import pcre

    from gptqmodel.models.definitions.reformer import ReformerQModel

    released = {}
    for name, value in dense.items():
        for pattern, replacement in ReformerQModel.lazy_checkpoint_aliases:
            name = pcre.sub(pattern, replacement, name)
        released[name] = value
    released["lm_head.decoder.bias"] = released["lm_head.bias"]
    upstream.load_state_dict(released, strict=True)
    upstream.to(device)
    reference = ReformerModelWithLMHead(ReformerConfig.from_dict(config.to_dict())).to(device).eval()
    from gptqmodel_torch.attention_keys import canonicalize_attn_key
    from gptqmodel_torch.checkpoint_keys import canonicalize_checkpoint_leaf

    reference.load_state_dict(
        {canonicalize_checkpoint_leaf(canonicalize_attn_key(name)): value for name, value in dense.items()},
        strict=True,
    )
    packed = load_checkpoint(out, device=device)
    prompts = [
        torch.tensor([[1, 5, 7]], device=device),
        torch.tensor([[1, 5, 7, 4, 6, 8, 10, 12, 14]], device=device),
        torch.tensor([[1, 5, 7, 4]], device=device),
    ]
    masked = prompts[1].clone()
    masked[:, :2] = 0
    mask = masked.ne(0)
    reference_logits = upstream(masked, attention_mask=mask, use_cache=False).logits
    torch.testing.assert_close(
        packed(masked, attention_mask=mask).logits, reference_logits, atol=5e-6, rtol=8e-5,
    )

    expected = {}
    for step, prompt in enumerate(prompts):
        want = reference(prompt, use_cache=True)
        got = packed(prompt, use_cache=True)
        native = (
            upstream(prompt, use_cache=True, attention_mask=torch.ones_like(prompt))
            if prompt.size(1) > config.lsh_attn_chunk_length else None
        )
        generated = []
        for decode in range(5):
            torch.testing.assert_close(got.logits, want.logits, atol=5e-6, rtol=8e-5)
            if native is not None and decode == 0:
                torch.testing.assert_close(got.logits, native.logits, atol=5e-6, rtol=8e-5)
                torch.testing.assert_close(
                    got.cache.buckets_cache[1], native.past_buckets_states.buckets_cache[1], atol=0, rtol=0,
                )
            if decode == 4:
                break
            token = want.logits[:, -1].argmax(-1, keepdim=True)
            generated.append(token.item())
            want = reference(token, cache=want.cache)
            got = packed(token, cache=got.cache)
        expected[step] = generated
    dispatcher = packed.continuous_dispatch(kv=KVCacheConfig(backend="paged", tokens_per_page=2, attn="gather", radix=RadixConfig()), batching=BatchingConfig(max_batch_size=3))
    generated = {key: [] for key in expected}
    for i in range(6):
        if i < len(prompts):
            dispatcher.submit(i, prompts[i].flatten().tolist(), max_new_tokens=4)
        for key, token, done in dispatcher.step():
            generated[key].append(token)
            assert done == (len(generated[key]) == 4)
        if i == 1:
            a, b = (dispatcher._active[row] for row in (0, 1))
            assert set(a.pages).isdisjoint(b.pages)
            assert not a.context.states_cache and not b.context.states_cache
            assert all(page.layers for page in a.pages + b.pages)
    assert generated == expected
    assert not dispatcher._prefix


def test_reformer_rejects_an_unknown_legacy_mask_value(tmp_path):
    from gptqmodel.models.ports.reformer import ReformerConfig, ReformerModelWithLMHead

    config = ReformerConfig.from_dict(_upstream_config(False).to_dict())
    config.to_json_file(tmp_path / "config.json")
    tensors = {key: value.clone() for key, value in ReformerModelWithLMHead(config).state_dict().items()}
    tensors["reformer.encoder.layers.0.attention.self_attention.mask_value_float32"] = torch.tensor(-3654.0)
    save_file(tensors, tmp_path / "model.safetensors")
    with pytest.raises(ValueError, match="Invalid legacy Reformer mask constant"):
        quantize_checkpoint(tmp_path, tmp_path / "packed", group_size=16)
    assert not (tmp_path / "packed").exists()


@torch.inference_mode()
def test_reformer_calibration_counts_only_live_rows():
    from gptqmodel_torch.calibration import calibration_plan
    from gptqmodel_torch.reformer import StandaloneReformer

    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(121)
        model = StandaloneReformer(_upstream_config(True).to_dict())
        hidden = torch.randn(2, 12, 64)
    mask = (torch.arange(12) < 9).expand(2, -1)
    plan = calibration_plan("reformer")
    for layer in model.reformer.encoder.layers:
        padded = layer(hidden, mask)
        observed = []

        def capture(module, args):
            observed.append(args[0].shape[:2])

        hooks = [
            layer.get_submodule(name).register_forward_pre_hook(capture)
            for group in plan.layer_groups(layer) for name in group
        ]
        try:
            actual = plan.replay(model, layer, hidden[:, :9], None, None)
        finally:
            for hook in hooks:
                hook.remove()
        torch.testing.assert_close(actual, padded[:, :9], atol=3e-6, rtol=4e-5)
        assert observed and all(shape == (2, 9) for shape in observed)
        hidden = padded


@pytest.mark.parametrize(("config", "count", "projections", "digest"), [
    (
        {
            "num_attention_heads": 2, "axial_pos_shape": [512, 1024],
            "max_position_embeddings": 524288, "num_buckets": [64, 128],
        },
        76, 33, "df07877c3f10b876265378edb377304e8815a0bfbad5936a2a859dc56c8b4f95",
    ),
    (
        {
            "hidden_size": 1024, "num_attention_heads": 8, "attention_head_size": 128, "vocab_size": 258,
            "feed_forward_size": 4096, "axial_pos_shape": [128, 512], "axial_pos_embds_dim": [256, 768],
            "attn_layers": ["local", "local", "lsh"] + ["local", "local", "local", "lsh"] * 2 + ["local"],
            "local_attn_chunk_length": 128, "lsh_attn_chunk_length": 256,
            "max_position_embeddings": 65536, "num_hashes": 4, "num_buckets": 512,
        },
        148, 69, "3f09de2b3262b0a0466dd3d53c033da3c93411e152e3670e6e0afe946d84504b",
    ),
], ids=["crime-and-punishment", "enwik8"])
def test_reformer_published_canonical_inventory(config, count, projections, digest):
    from gptqmodel_torch.checkpoint import _source_shapes
    from gptqmodel_torch.reformer import StandaloneReformer

    quantization_config = {"quant_method": "awq", "bits": 4, "group_size": 128}
    with torch.device("meta"):
        model = StandaloneReformer({
            "model_type": "reformer", "is_decoder": True, "quantization_config": quantization_config, **config,
        })
    shapes, packed = _source_shapes(model)
    assert len(shapes) == count
    assert len(packed) == projections
    shapes = {key.replace(".self_attn.attn.", ".self_attn.attention."): shape for key, shape in shapes.items()}
    assert hashlib.sha256(json.dumps(sorted(shapes.items()), separators=(",", ":")).encode()).hexdigest() == digest


def test_reformer_axial_config_round_trip(tmp_path):
    from gptqmodel.models.ports.reformer import ReformerConfig
    from gptqmodel_torch.dimensions import checkpoint_dimensions, model_dimensions

    nested = {"lengths": [4, 8], "widths": [16, 16]}
    config = ReformerConfig(axial_position=nested, hidden_size=32, max_position_embeddings=32)
    source = {"model_type": "reformer", "axial_pos_shape": [4, 8], "axial_pos_embds_dim": [16, 16]}
    normalized = model_dimensions(source)
    assert config.axial_position == normalized["axial_position"]
    assert config.axial_position.wire_fields.keys().isdisjoint(vars(config))
    assert checkpoint_dimensions(normalized, source=source) == source
    config.save(tmp_path)
    assert ReformerConfig.load(tmp_path).axial_position == config.axial_position
    with pytest.raises(ValueError, match="every axis"):
        ReformerConfig(axial_position={**nested, "widths": [32]})


def test_reformer_chunk_groups_preserve_defaults_and_wire_keys(tmp_path):
    from gptqmodel.models.ports.reformer import ReformerConfig
    from gptqmodel_torch.dimensions import checkpoint_dimensions, model_dimensions

    source = {"model_type": "reformer", "lsh_num_chunks_before": 2, "local_attn_chunk_length": 16}
    standalone = model_dimensions(source)
    typed = ReformerConfig(local_chunks={"length": 16}, lsh_chunks={"before": 2})
    assert typed.local_chunks.dropout == 0.05 and standalone["local_chunks"].dropout == 0.0
    assert typed.lsh_chunks == standalone["lsh_chunks"]
    assert checkpoint_dimensions(standalone, source=source) == source
    typed.save(tmp_path)
    restored = ReformerConfig.load(tmp_path)
    assert restored.local_chunks == typed.local_chunks
    assert restored.lsh_chunks == typed.lsh_chunks
