# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0
"""Retain Ergo's release precision, router, and mixed attention schedule."""

import json

import pytest
import torch
from safetensors.torch import save_file

from gptqmodel_torch import KVCacheConfig, RadixConfig, load_checkpoint
from gptqmodel_torch.checkpoint import checkpoint_tensors, quantize_checkpoint
from gptqmodel_torch.checkpoint_keys import canonicalize_checkpoint_key
from tests.test_dory_ergo_local_ports import config, models_for
from tests.test_standalone_falcon_h1 import compare_request_state
from tests.test_standalone_gpt_oss import _expand, _greedy


@pytest.fixture(scope="module")
def ergo_checkpoints(tmp_path_factory):
    from gptqmodel_torch.ergo_checkpoint import ergo_release_weights

    root = tmp_path_factory.mktemp("ergo")
    c = config("ergo", vocab_size=96, global_attention_scale=0.8)
    torch.manual_seed(303)
    oracle, _ = models_for(c, "eager")
    dense, native = {}, {}
    state = oracle.state_dict()
    released_by_canonical = {canonicalize_checkpoint_key(name): name for name in state}
    for key, source, transpose in ergo_release_weights(c.mlp_layer_types, native=True):
        if key.endswith("_scale"):
            continue
        released = released_by_canonical[canonicalize_checkpoint_key(key)]
        weight = state[released]
        if key.endswith((".experts.up_proj", ".experts.down_proj")):
            count, width, outputs = weight.shape
            blocks = torch.randint(0, 256, (count, outputs, width // 32, 16), dtype=torch.uint8)
            scales = torch.randint(115, 119, blocks.shape[:-1], dtype=torch.uint8)
            weight = _expand(blocks, scales).transpose(-1, -2).contiguous().bfloat16()
            dense[source] = weight
            native[source] = blocks.flatten(-2)
            native[source + "_scale"] = scales
            state[released] = weight
        else:
            if weight.ndim == 2 and not key.endswith(("embed_tokens.weight", "post_expert_norm.weight")):
                weight = weight.bfloat16()
            state[released] = weight
            value = weight.T.contiguous() if transpose else weight.contiguous()
            dense[source] = native[source] = value
    oracle.load_state_dict(state)

    sources = {}
    for name, tensors in (("dense", dense), ("native", native)):
        path = sources[name] = root / name
        path.mkdir()
        options = dict(c.to_dict(), architectures=["ErgoForCausalLM"])
        if name == "native":
            options["quantization_config"] = {"quant_method": "mxfp4"}
        (path / "config.json").write_text(json.dumps(options))
        save_file(tensors, path / "model.safetensors")

    packed = {}
    for method in ("gemm", "gptq_v2"):
        packed[method] = quantize_checkpoint(sources["native"], root / method, group_size=32, checkpoint_format=method)
        dense_pack = quantize_checkpoint(sources["dense"], root / f"dense-{method}", group_size=32, checkpoint_format=method)
        actual, expected = dict(checkpoint_tensors(packed[method])), dict(checkpoint_tensors(dense_pack))
        assert actual.keys() == expected.keys()
        for key in actual:
            torch.testing.assert_close(actual[key], expected[key], rtol=0, atol=0)
    return oracle, {"native": sources["native"], **packed}


@pytest.mark.parametrize("device", [
    "cpu", pytest.param("cuda", marks=pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA")),
])
@torch.inference_mode()
def test_ergo_prefill_cache_and_interleaved_tokens(ergo_checkpoints, device):
    oracle, paths = ergo_checkpoints
    cpu_ids = torch.tensor([[7, 17, 3, 8, 11, 20, 9], [0, 0, 3, 8, 22, 10, 8]])
    cpu_mask = cpu_ids.ne(0)
    positions = torch.arange(160, 167)[None]
    expected = oracle(cpu_ids, attention_mask=cpu_mask, position_ids=positions, use_cache=False).logits.to(device)
    ids, mask, positions = (t.to(device) for t in (cpu_ids, cpu_mask, positions))
    baseline = {}
    for kind, path in paths.items():
        default = load_checkpoint(path, device=device)
        assert default.dtype == torch.bfloat16 and default.token_embedding.weight.dtype == torch.float32
        del default
        model = load_checkpoint(path, device=device, dtype=torch.float32)
        output = model(ids, attention_mask=mask, position_ids=positions).logits
        baseline[kind] = output
        if kind == "native":
            torch.testing.assert_close(output[mask], expected[mask], atol=2e-5, rtol=2e-5)
        prefix = model(ids[:, :5], position_ids=positions[:, :5], attention_mask=mask[:, :5], use_cache=True)
        tail = model(ids[:, 5:], position_ids=positions[:, 5:], attention_mask=mask, cache=prefix.cache, use_cache=True)
        torch.testing.assert_close(tail.logits, output[:, 5:], atol=2e-5, rtol=2e-5)
        assert model.layer_windows == (3, None)
        assert [tail.cache.layers[i][0].size(2) for i in range(2)] == [2, 7]
        compare_request_state(model, device, atol=3e-5, rtol=3e-5)

        dispatch = model.continuous_dispatch(kv=KVCacheConfig(backend="paged", tokens_per_page=2, attn="gather", radix=RadixConfig()))
        prompts = {"a": ids[0].tolist(), "b": ids[1, 2:].tolist()}
        actual = {name: [] for name in prompts}
        for name, prompt in prompts.items():
            dispatch.submit(name, prompt, max_new_tokens=3)
        for _ in range(16):
            for name, token, _ in dispatch.step():
                actual[name].append(token)
        assert actual == {name: _greedy(model, prompt) for name, prompt in prompts.items()}

    for kind, path in reversed(paths.items()):
        model = load_checkpoint(path, device=device, dtype=torch.float32)
        assert torch.equal(model(ids, attention_mask=mask, position_ids=positions).logits, baseline[kind])


@pytest.mark.parametrize("dtype", [torch.float32, torch.float16, torch.bfloat16])
def test_standalone_ergo_router_matches_reference(dtype):
    transformers = pytest.importorskip("transformers", minversion="5.26.0")
    from transformers.models.ergo.modeling_ergo import ErgoTopkRouter as ReferenceRouter

    from gptqmodel_torch.ergo import _ErgoRouter

    settings = {"hidden_size": 32, "experts": 3, "experts_per_token": 2, "moe_routed_scaling_factor": 8**0.5}
    reference_config = transformers.ErgoConfig(
        hidden_size=32, num_experts=3, num_experts_per_tok=2, moe_routed_scaling_factor=8**0.5
    )
    torch.manual_seed(0)
    router = _ErgoRouter(settings)
    reference = ReferenceRouter(reference_config)
    with torch.no_grad():
        router.linear.weight.normal_(0, 0.1)
        router.e_score_correction_bias.normal_(0, 0.1)
        reference.linear.weight.copy_(router.linear.weight)
        reference.e_score_correction_bias.copy_(router.e_score_correction_bias)
    tokens = torch.randn(4, settings["hidden_size"], generator=torch.Generator().manual_seed(2), dtype=dtype)
    with torch.inference_mode():
        actual, actual_indices = router(tokens)
        _, expected, expected_indices = reference(tokens)
    assert actual.dtype == torch.float32
    torch.testing.assert_close(actual, expected, atol=0, rtol=0)
    assert torch.equal(actual_indices, expected_indices)
