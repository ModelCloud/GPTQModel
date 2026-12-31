# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0
"""Hy4 text checkpoint ownership, sparse attention, and packed dispatch."""

import hashlib
import json
import subprocess
import sys
from pathlib import Path

import pytest
import torch

from gptqmodel_torch import BatchingConfig, KVCacheConfig, RadixConfig
from tests.test_standalone_chatglm import _NEW_TOKENS, _PROMPTS, _serial_tokens


_TINY = {
    "model_type": "hy_v4", "architectures": ["HYV4ForCausalLM"], "vocab_size": 48,
    "hidden_size": 32, "intermediate_size": 48, "num_hidden_layers": 3, "num_attention_heads": 4,
    "num_key_value_heads": 2, "qk_nope_head_dim": 8, "qk_rope_head_dim": 8, "v_head_dim": 8,
    "q_lora_rank": 16, "kv_lora_rank": 16, "index_n_heads": 2, "index_head_dim": 16, "index_topk": 3,
    "indexer_types": ["full", "shared", "full"], "mlp_layer_types": ["dense", "sparse", "sparse"],
    "moe_intermediate_size": 16, "n_routed_experts": 4, "num_experts_per_tok": 2,
    "n_group": 1, "topk_group": 1, "swiglu_limit": 0.05, "hc_mult": 2, "pad_token_id": 0,
    "bos_token_id": 1, "eos_token_id": 2, "num_nextn_predict_layers": 1,
    "rope_parameters": {"rope_type": "default", "rope_theta": 10000000.0},
}
_PACKED = {"quant_method": "awq", "bits": 4, "group_size": 16}


def _reference_config(data):
    from gptqmodel.models.ports.hy_v4 import HYV4Config

    return HYV4Config(**data, attn_implementation="eager")


@pytest.fixture(scope="module")
def source(tmp_path_factory):
    from safetensors.torch import save_file

    from gptqmodel.models.ports.hy_v4 import HYV4ForCausalLM

    root = tmp_path_factory.mktemp("hy-v4-source")
    generator = torch.Generator().manual_seed(191)
    with torch.random.fork_rng(), torch.no_grad():
        torch.manual_seed(37)
        model = HYV4ForCausalLM(_reference_config(_TINY)).eval()
        for name, weight in model.named_parameters():
            if any(part in name.split(".") for part in ("sinks", "attn_hc", "ffn_hc", "hc_head")):
                weight.copy_(torch.randn(weight.shape, generator=generator) * 0.15)
        model.config.save(root)
    checkpoint = root / "model.safetensors"
    weights = {}
    for key, tensor in model.state_dict().items():
        name = (
            key.replace(".attn_hc.", ".hc_attn_layer.hc_pre.hc_")
            .replace(".ffn_hc.", ".hc_mlp_layer.hc_pre.hc_")
            .replace(".hc_head.hc_", ".hc_head.hc_head_")
            .replace(".self_attn.sinks", ".self_attn.learnable_sink_param")
            .replace(".self_attn.gate_proj.", ".self_attn.linear_gate.")
        )
        weights[name] = tensor
    assert "model.layers.0.hc_attn_layer.hc_pre.hc_fn" in weights
    assert "model.layers.1.mlp.experts.gate_up_proj" in weights
    weights["model.mtp_layers.0.eh_proj.weight"] = torch.ones(32, 64)
    save_file(weights, checkpoint)
    return root


@pytest.mark.parametrize("checkpoint_format", ["gemm", "gptq_v2"])
@pytest.mark.parametrize("device", [
    "cpu", pytest.param("cuda", marks=pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")),
])
def test_hy_v4_packed_sparse_dispatch(source, tmp_path, checkpoint_format, device):
    from safetensors.torch import load_file

    for mode in ("standalone", "reference"):
        subprocess.run(
            [sys.executable, "-m", __name__, mode, str(source), str(tmp_path), checkpoint_format, device],
            check=True, timeout=180,
        )
    actual, expected = (load_file(tmp_path / f"{mode}.safetensors") for mode in ("standalone", "reference"))
    torch.testing.assert_close(actual.pop("tokens"), expected.pop("tokens"), rtol=0, atol=0)
    torch.testing.assert_close(actual, expected, rtol=3e-4, atol=3e-5)


def test_hy_v4_released_inventory():
    from gptqmodel_torch.checkpoint import _source_shapes
    from gptqmodel_torch.llama import decoder_class

    config = {
        "model_type": "hy_v4", "architectures": ["HYV4ForCausalLM"], "hidden_size": 6144,
        "intermediate_size": 18432, "num_hidden_layers": 78, "num_attention_heads": 64, "num_key_value_heads": 8,
        "vocab_size": 120832, "qk_head_dim": 256, "num_nextn_predict_layers": 1, "quantization_config": _PACKED,
    }
    with torch.device("meta"):
        model = decoder_class(config)(config)
    shapes, packed = _source_shapes(model)
    assert len(shapes) == 60961
    assert len(packed) == 59880
    assert sum(layer.self_attn.indexer is not None for layer in model.model.layers) == 21
    digest = hashlib.sha256(json.dumps(shapes, sort_keys=True, separators=(",", ":")).encode()).hexdigest()
    assert digest == "4a6923cfaef78221b5bd987d4297014fa577a2955f90a362fba3d2cc7a72f904"
    with pytest.raises(ValueError, match="independent hyperconnections"):
        decoder_class(config)({**config, "enable_ihc": False})


@pytest.mark.parametrize("device", [
    "cpu", pytest.param("cuda", marks=pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")),
])
@pytest.mark.parametrize("mask_kind", ["boolean", "negative_inf", "dtype_min"])
def test_hy_v4_tiled_index_selection_respects_padding_and_ties(device, mask_kind):
    from gptqmodel_torch.hy_v4 import _HyV4Indexer
    from gptqmodel_torch.model_config import mla_config

    config = {**_TINY, "rms_norm_eps": 1e-5}
    indexer = _HyV4Indexer(mla_config(config), None).to(device)
    # Force one query per tile and zero raw scores to isolate mask and tie handling.
    indexer.score_elements = 12
    latent = torch.zeros((1, 3, 16), device=device)
    hidden = torch.zeros((1, 3, 32), device=device)
    keys = torch.zeros((1, 1, 5, 16), device=device)
    rotations = (torch.ones((1, 1, 3, 8), device=device), torch.zeros((1, 1, 3, 8), device=device))
    if mask_kind == "boolean":
        mask = torch.tensor([[[[False, True, True, True, True]]]], device=device)
        expected = [[[1, 2, 5], [1, 2, 3], [1, 2, 3]]]
    else:
        disallowed = -torch.inf if mask_kind == "negative_inf" else torch.finfo(torch.float32).min
        mask = torch.tensor([[[[disallowed, 0.0, -2.0, 1.0, -1.0]]]], device=device)
        expected = [[[1, 2, 5], [3, 1, 2], [3, 1, 4]]]
    actual = indexer.select_indices(hidden, latent, rotations, keys, mask)
    torch.testing.assert_close(actual, torch.tensor(expected, device=device))


@torch.inference_mode()
def _worker(mode, source, root, checkpoint_format, device):
    from safetensors.torch import save_file

    torch.set_num_threads(1)
    packed = root / "packed"
    if mode == "standalone":
        from tests.test_standalone_llama import _block_model_dependencies

        _block_model_dependencies()
        from gptqmodel_torch import load_checkpoint
        from gptqmodel_torch.checkpoint import quantize_checkpoint

        quantize_checkpoint(source, packed, group_size=16, checkpoint_format=checkpoint_format)
        model = load_checkpoint(packed, device=device)
        assert model.model.layers[1].self_attn.indexer is None
        assert model.lm_head.weight.dtype == torch.float32
        assert all("mtp_layers" not in key for key in model.state_dict())
    else:
        from gptqmodel.models.ports.hy_v4 import HYV4ForCausalLM
        from tests.test_standalone_qwen2_vl import _glm_fuse_reference_experts, _glm_unpacked_state

        config = _reference_config(json.loads((source / "config.json").read_text()))
        model = HYV4ForCausalLM(config).to(device).eval()
        model.set_experts_implementation("eager")
        state = _glm_unpacked_state(packed, device)
        _glm_fuse_reference_experts(state, config.n_routed_experts)
        model.load_state_dict(state, strict=True)

    ids = torch.tensor([[1, 5, 8, 9, 7, 11], [12, 8, 2, 9, 3, 4]], device=device)
    positions = torch.arange(ids.size(1), device=device)[None] + 129
    result = model(ids[:, :4], position_ids=positions[:, :4], use_cache=True)
    tail = model(ids[:, 4:], position_ids=positions[:, 4:], cache=result.cache, use_cache=True)
    isolated = model(ids, position_ids=positions, use_cache=False)
    torch.testing.assert_close(tail.logits, isolated.logits[:, 4:], rtol=3e-4, atol=3e-5)
    causal = torch.ones((ids.size(1), ids.size(1)), dtype=torch.bool, device=device).tril()
    bias = (-torch.arange(ids.size(1), device=device, dtype=torch.float32) / 9).expand_as(causal)
    masked = model(ids, position_ids=positions, attention_mask=bias.masked_fill(~causal, -torch.inf)[None, None])
    finite_mask = bias.masked_fill(~causal, torch.finfo(bias.dtype).min)[None, None]
    finite_mask_logits = model(ids, position_ids=positions, attention_mask=finite_mask).logits
    torch.testing.assert_close(finite_mask_logits, masked.logits, rtol=3e-4, atol=3e-5)
    bool_mask_logits = model(ids, position_ids=positions, attention_mask=causal[None, None]).logits
    torch.testing.assert_close(bool_mask_logits, isolated.logits, rtol=3e-4, atol=3e-5)
    tokens = _serial_tokens(model, device)
    if mode == "standalone":
        dispatch = model.continuous_dispatch(kv=KVCacheConfig(backend="paged", tokens_per_page=2, attn="gather", radix=RadixConfig()), batching=BatchingConfig(max_batch_size=2))
        outputs = [[] for _ in _PROMPTS]
        dispatch.submit(0, _PROMPTS[0], max_new_tokens=_NEW_TOKENS)
        for _ in range(dispatch.page_size):
            assert dispatch.step() == []
        common_page = dispatch._prefix[(None, _PROMPTS[0][:dispatch.page_size])]
        dispatch.submit(1, _PROMPTS[1], max_new_tokens=_NEW_TOKENS)
        assert dispatch.step() == []
        assert dispatch._active[1].pages[0] is common_page
        dispatch.submit(2, _PROMPTS[2], max_new_tokens=_NEW_TOKENS)
        for _ in range(sum(map(len, _PROMPTS)) + len(_PROMPTS) * _NEW_TOKENS):
            if all(len(row) == _NEW_TOKENS for row in outputs):
                break
            for request, token, _ in dispatch.step():
                outputs[request].append(token)
        assert outputs == tokens.tolist()
    save_file(
        {"prefill": result.logits.cpu(), "append": tail.logits.cpu(), "masked": masked.logits.cpu(), "tokens": tokens},
        root / f"{mode}.safetensors",
    )


@pytest.mark.parametrize(
    "dtype",
    [
        torch.float32,
        pytest.param(torch.float16, marks=pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")),
        pytest.param(torch.bfloat16, marks=pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")),
    ],
)
def test_standalone_hyper_connection_and_head_match_reference(dtype):
    from types import SimpleNamespace

    from transformers.models.hy_v4.modeling_hy_v4 import HYV4HyperConnection, HYV4HyperHead

    from gptqmodel_torch.hy_v4 import _HyV4HyperHead, _IdentityHyperConnection

    device = "cuda" if torch.cuda.is_available() else "cpu"
    config = {"hc_mult": 4, "hc_eps": 0.001, "hc_magnitude": 0.01, "rms_norm_eps": 1e-5, "hidden_size": 8}
    reference_config = SimpleNamespace(**config)
    torch.manual_seed(41)
    reference_connection = HYV4HyperConnection(reference_config).to(device)
    local_connection = _IdentityHyperConnection(config).to(device)
    fn = torch.randn(8, 32, device=device) * 0.1
    base = torch.randn(8, device=device) * 0.1
    scale = torch.tensor([0.01, 0.01], device=device)
    for module in (reference_connection, local_connection):
        module.fn.data.copy_(fn)
        module.base.data.copy_(base)
        module.scale.data.copy_(scale)

    streams = (torch.randn(2, 3, 4, 8, device=device) * 2).to(dtype)
    with torch.no_grad():
        expected_post, expected_output = reference_connection(streams)
        actual_output, actual_post = local_connection(streams)
    assert actual_post.dtype == expected_post.dtype == torch.float32
    torch.testing.assert_close(actual_post, expected_post, atol=0, rtol=0)
    torch.testing.assert_close(actual_output, expected_output, atol=0, rtol=0)

    reference_head = HYV4HyperHead(reference_config).to(device)
    local_head = _HyV4HyperHead(config).to(device)
    hc_fn = torch.randn(4, 32, device=device) * 0.1
    hc_base = torch.randn(4, device=device) * 0.1
    hc_scale = torch.tensor([0.01], device=device)
    for module in (reference_head, local_head):
        module.hc_fn.data.copy_(hc_fn)
        module.hc_base.data.copy_(hc_base)
        module.hc_scale.data.copy_(hc_scale)
    with torch.no_grad():
        expected_head = reference_head(streams)
        actual_head = local_head(streams)
    torch.testing.assert_close(actual_head, expected_head, atol=0, rtol=0)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA autocast required")
def test_standalone_hyper_connection_and_head_match_reference_under_autocast():
    from types import SimpleNamespace

    from transformers.models.hy_v4.modeling_hy_v4 import HYV4HyperConnection, HYV4HyperHead

    from gptqmodel_torch.hy_v4 import _HyV4HyperHead, _IdentityHyperConnection

    config = {"hc_mult": 4, "hc_eps": 0.001, "hc_magnitude": 0.01, "rms_norm_eps": 1e-5, "hidden_size": 8}
    reference_config = SimpleNamespace(**config)
    torch.manual_seed(42)
    reference_connection = HYV4HyperConnection(reference_config).cuda()
    local_connection = _IdentityHyperConnection(config).cuda()
    fn = torch.randn(8, 32, device="cuda") * 0.1
    base = torch.randn(8, device="cuda") * 0.1
    scale = torch.tensor([0.01, 0.01], device="cuda")
    for module in (reference_connection, local_connection):
        module.fn.data.copy_(fn)
        module.base.data.copy_(base)
        module.scale.data.copy_(scale)

    streams = torch.randn(2, 3, 4, 8, device="cuda") * 2
    with torch.autocast("cuda", dtype=torch.bfloat16), torch.no_grad():
        expected_post, expected_output = reference_connection(streams)
        actual_output, actual_post = local_connection(streams)
    assert actual_post.dtype == expected_post.dtype == torch.float32
    torch.testing.assert_close(actual_post, expected_post, atol=0, rtol=0)
    torch.testing.assert_close(actual_output, expected_output, atol=0, rtol=0)

    reference_head = HYV4HyperHead(reference_config).cuda()
    local_head = _HyV4HyperHead(config).cuda()
    hc_fn = torch.randn(4, 32, device="cuda") * 0.1
    hc_base = torch.randn(4, device="cuda") * 0.1
    hc_scale = torch.tensor([0.01], device="cuda")
    for module in (reference_head, local_head):
        module.hc_fn.data.copy_(hc_fn)
        module.hc_base.data.copy_(hc_base)
        module.hc_scale.data.copy_(hc_scale)
    with torch.autocast("cuda", dtype=torch.bfloat16), torch.no_grad():
        expected_head = reference_head(streams)
        actual_head = local_head(streams)
    torch.testing.assert_close(actual_head, expected_head, atol=0, rtol=0)


if __name__ == "__main__":
    _worker(sys.argv[1], Path(sys.argv[2]), Path(sys.argv[3]), sys.argv[4], sys.argv[5])
