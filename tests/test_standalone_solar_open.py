# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0
"""Released Solar Open geometry and packed generation across the two loaders."""

import hashlib
import json

import pytest
import torch

from gptqmodel import SaveConfig, ShardConfig
from gptqmodel_torch import KVCacheConfig, RadixConfig
from tests.test_standalone_falcon_h1 import compare_request_state
from tests.test_standalone_llama import _PROMPTS, convert_sharded
from tests.test_standalone_mixtral import check_packed_moe


def _split_banks(state):
    rows = {}
    for name, tensor in state.items():
        if not name.endswith((".experts.gate_up_proj", ".experts.down_proj")):
            rows[name] = tensor
            continue
        prefix, _, projection = name.rpartition(".")
        for index, bank in enumerate(tensor):
            if projection == "gate_up_proj":
                gate, up = bank.chunk(2)
                rows[f"{prefix}.{index}.gate_proj.weight"] = gate.clone()
                rows[f"{prefix}.{index}.up_proj.weight"] = up.clone()
            else:
                rows[f"{prefix}.{index}.down_proj.weight"] = bank.clone()
    return rows


@pytest.fixture(scope="module", params=["convert", "convert_gptq_v2"], ids=["split-awq", "fused-gptq-v2"])
def packed(request, tmp_path_factory):
    from gptqmodel.models.ports.native.solar_open.configuration_solar_open import SolarOpenConfig
    from gptqmodel.models.ports.native.solar_open.modeling_solar_open import SolarOpenForCausalLM
    from tests.test_llama_local_port import save_tokenizer

    use_legacy = request.param == "convert"
    config = SolarOpenConfig(
        vocab_size=96, hidden_size=64, intermediate_size=96, num_hidden_layers=2,
        num_attention_heads=4, num_key_value_heads=2, head_dim=24,
        moe_intermediate_size=32, n_routed_experts=4, n_shared_experts=1, num_experts_per_tok=2,
        n_group=1 if use_legacy else 2, topk_group=1, routed_scaling_factor=1.0 if use_legacy else 2.5,
        max_position_embeddings=64, norm_topk_prob=True,
        rope_parameters={"rope_type": "yarn", "rope_theta": 1e6, "factor": 2.0,
                         "original_max_position_embeddings": 32},
        bos_token_id=1, eos_token_id=2, pad_token_id=0,
    )
    with torch.random.fork_rng(devices=[]), torch.no_grad():
        torch.manual_seed(914)
        model = SolarOpenForCausalLM(config).half().eval()
        for layer in model.model.layers:
            layer.input_layernorm.weight.uniform_(0.7, 1.4)
            layer.post_attn_layernorm.weight.uniform_(0.6, 1.3)
            layer.mlp.router.float()
            layer.mlp.router.e_score_correction_bias.copy_(torch.tensor([-0.1, 0.04, 0.11, -0.03]))
    source = tmp_path_factory.mktemp("solar-open") / "dense"
    state = model.state_dict()
    model.save(source, state_dict=_split_banks(state) if use_legacy else state,
                          config=SaveConfig(shard=ShardConfig(layout="flat", max_shard_size="32KB")), save_original_format=False)
    save_tokenizer(source)
    if use_legacy:
        path = source / "config.json"
        release = json.loads(path.read_text())
        rope = release.pop("rope_parameters")
        release["rope_theta"] = rope.pop("rope_theta")
        rope["type"] = rope.pop("rope_type")
        release["rope_scaling"] = rope
        path.write_text(json.dumps(release))
    return convert_sharded(source, source.parent / "packed", request.param)


@pytest.mark.parametrize(
    "device", ["cpu", pytest.param("cuda", marks=pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required"))],
)
@torch.inference_mode()
def test_solar_open_packed_cache_and_dispatch(packed, tmp_path, device):
    from gptqmodel_torch import load_checkpoint

    check_packed_moe(packed, tmp_path, device, 38, attention="sdpa")
    model = load_checkpoint(packed, device=device, dtype=torch.float16)
    assert model.layer_windows == (None, None)
    compare_request_state(model, device, atol=2e-3, rtol=4e-3)
    dispatch = model.continuous_dispatch(kv=KVCacheConfig(backend="paged", tokens_per_page=2, attn="gather", radix=RadixConfig()))
    dispatch.submit("first", _PROMPTS["first"], max_new_tokens=3)
    for _ in _PROMPTS["first"]:
        dispatch.step()
    pages = tuple(dispatch._active["first"].pages[:2])
    assert len(pages) == 2
    dispatch.submit("second", _PROMPTS["second"], max_new_tokens=2)
    dispatch.step()
    assert tuple(dispatch._active["second"].pages[:2]) == pages
    for layer in model.model.layers:
        gate = layer.mlp.router
        assert gate.weight.dtype == gate.e_score_correction_bias.dtype == torch.float32
        expected = torch.tensor([-0.1, 0.04, 0.11, -0.03], device=device)
        torch.testing.assert_close(gate.e_score_correction_bias, expected, atol=0, rtol=0)


def test_solar_open_released_inventory():
    from gptqmodel_torch.checkpoint import _source_shapes
    from gptqmodel_torch.glm4_moe import StandaloneSolarOpen

    # upstage/Solar-Open-100B at 1f591439b14055004d1a5d1a975608953a022fea.
    config = {
        "model_type": "solar_open", "architectures": ["SolarOpenForCausalLM"],
        "rope_scaling": {"type": "yarn", "factor": 2.0, "original_max_position_embeddings": 65536},
        "max_position_embeddings": 131072, "tie_word_embeddings": False,
        "quantization_config": {"quant_method": "awq", "version": "gemm", "bits": 4, "group_size": 128},
    }
    with torch.device("meta"):
        model = StandaloneSolarOpen(config)
    shapes, projections = _source_shapes(model)
    assert len(shapes) == 18963 and len(projections) == 18768

    # The runtime uses canonical leaves (``token_embedding``, ``self_attn.q``,
    # ``mlp.router``, ``experts.*.gate``); the released checkpoint keeps the
    # original HF spellings. Map back before pinning the manifest so the digest
    # stays a released-layout inventory.
    released = {}
    for name, shape in shapes.items():
        key = (
            name.replace(".token_embedding.", ".embed_tokens.")
            .replace(".self_attn.q.", ".self_attn.q_proj.")
            .replace(".self_attn.k.", ".self_attn.k_proj.")
            .replace(".self_attn.v.", ".self_attn.v_proj.")
            .replace(".self_attn.out.", ".self_attn.o_proj.")
            .replace(".mlp.router.", ".mlp.gate.")
        )
        if ".experts." in name or ".shared_experts." in name:
            for canonical, legacy in (("gate", "gate_proj"), ("up", "up_proj"), ("down", "down_proj")):
                key = key.replace(f".{canonical}.", f".{legacy}.")
        released[key] = shape

    digest = hashlib.sha256(json.dumps(released, sort_keys=True, separators=(",", ":")).encode()).hexdigest()
    assert digest == "5cbd554af1501288ef5ed783c5cb508c92bf8f644de6d4659720cbf74289d3f7"
