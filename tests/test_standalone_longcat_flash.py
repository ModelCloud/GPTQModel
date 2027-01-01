# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0
"""Verify LongCat's paired cache slots and learned versus identity expert routes."""

import json
import subprocess
import sys
from pathlib import Path

import pytest
import torch
from safetensors.torch import save_file

from gptqmodel import SaveConfig, ShardConfig
from tests.test_standalone_llama import _block_model_dependencies, convert_sharded
from tests.test_standalone_mixtral import check_packed_moe
from tests.test_standalone_moe_calibration import _SAMPLES, _block_fp8_fixture, _dense_fixture


_TINY = {
    "vocab_size": 96, "hidden_size": 64, "ffn_hidden_size": 96, "expert_ffn_hidden_size": 32,
    "num_layers": 2, "num_attention_heads": 4, "num_key_value_heads": 4,
    "q_lora_rank": 32, "kv_lora_rank": 32, "qk_nope_head_dim": 16, "qk_rope_head_dim": 8, "v_head_dim": 16, "head_dim": 8,
    "n_routed_experts": 4, "zero_expert_num": 2, "moe_topk": 2, "routed_scaling_factor": 2.0,
    "router_bias": False, "mla_scale_q_lora": True, "mla_scale_kv_lora": True,
    "bos_token_id": 1, "eos_token_id": 2, "pad_token_id": 0,
}


@pytest.fixture(scope="module", params=["convert", "convert_gptq_v2", "calibrate_gptq_v2"])
def packed(tmp_path_factory, request):
    from gptqmodel.models.ports.native.longcat_flash.configuration_longcat_flash import LongcatFlashConfig
    from gptqmodel.models.ports.native.longcat_flash.modeling_longcat_flash import LongcatFlashForCausalLM
    from tests.test_llama_local_port import save_tokenizer

    root = tmp_path_factory.mktemp("longcat")
    source = root / "source"
    torch.manual_seed(5912)
    LongcatFlashForCausalLM(LongcatFlashConfig(**_TINY)).save(source, config=SaveConfig(shard=ShardConfig(layout="flat", max_shard_size="64KB")))
    save_tokenizer(source)
    return convert_sharded(source, root / "packed", request.param)


@pytest.mark.parametrize("device", [
    "cpu", pytest.param("cuda", marks=pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")),
])
@torch.inference_mode()
def test_longcat_packed_decode(packed, tmp_path, device):
    from gptqmodel_torch import load_checkpoint

    check_packed_moe(packed, tmp_path, device, projection_count=56)
    model = load_checkpoint(packed, device=device, dtype=torch.float16)
    cache = model(torch.tensor([[1, 11, 2]], device=device), use_cache=True).cache
    assert list(cache.layers) == list(range(4))
    for latent, rotary in cache.layers.values():
        assert latent.shape == (1, 1, 3, 32)
        assert rotary.shape == (1, 1, 3, 8)
    assert model.model.layers[0].mlp.router.classifier.weight.dtype == torch.float32


@torch.inference_mode()
def test_longcat_identity_routes_do_not_trigger_learned_experts():
    from gptqmodel_torch.longcat_flash import _LongcatMoE

    config = {**_TINY, "n_routed_experts": 2, "moe_intermediate_size": 32, "experts_per_token": 2}
    moe = _LongcatMoE(config, None)
    hidden = torch.ones(1, 2, config["hidden_size"])
    router = moe.router
    router.classifier.weight.zero_()
    router.classifier.weight[:, 0] = torch.tensor([0.4, 0.1, -0.2, -0.3])
    router.e_score_correction_bias.copy_(torch.tensor([0.0, 5.0, 0.0, 6.0]))
    executed = []
    handles = [module.register_forward_pre_hook(lambda _, _args, i=i: executed.append(i))
               for i, module in enumerate(moe.experts)]
    output = moe(hidden)
    for handle in handles:
        handle.remove()
    assert executed == [1]
    probabilities = router.classifier.weight[:, 0].softmax(0) * config["routed_scaling_factor"]
    expected = moe.experts[1](hidden) * probabilities[1] + hidden * probabilities[3]
    torch.testing.assert_close(output, expected, atol=0, rtol=0)


def test_longcat_fp8_unindexed_companion_scales(tmp_path):
    subprocess.run(
        [sys.executable, "-m", "tests.test_standalone_longcat_flash", str(tmp_path)],
        cwd=Path(__file__).resolve().parents[1], check=True, timeout=150,
    )


def _fp8_worker(root):
    from gptqmodel_torch.checkpoint import checkpoint_tensors, quantize_checkpoint

    config = {**_TINY, "architectures": ["LongcatCausalLM"], "rope_theta": 1e6, "rope_scaling": {
        "type": "deepseek_yarn", "factor": 2.0, "mscale": 1.0, "mscale_all_dim": 1.0,
        "original_max_position_embeddings": 8192,
    }}
    weights, _, projections = _dense_fixture({**config, "model_type": "longcat_flash"})
    raw, expanded, metadata = _block_fp8_fixture(weights, {name for name in projections if ".self_attn." not in name})
    fp8_source, expanded_source = root / "fp8", root / "expanded"
    for directory, payload, tensors in (
        (fp8_source, {**config, "quantization_config": metadata}, raw),
        (expanded_source, config, expanded),
    ):
        directory.mkdir()
        (directory / "config.json").write_text(json.dumps(payload))
        save_file(tensors, directory / "model.safetensors")
    (fp8_source / "model.safetensors.index.json").write_text(json.dumps({
        "weight_map": dict.fromkeys(expanded, "model.safetensors"),
    }))
    options = {"group_size": 16, "checkpoint_format": "gptq_v2", "calibration_data": _SAMPLES, "desc_act": True}
    fp8 = dict(checkpoint_tensors(quantize_checkpoint(fp8_source, root / "fp8-packed", **options)))
    bf16 = dict(checkpoint_tensors(quantize_checkpoint(expanded_source, root / "bf16-packed", **options)))
    assert fp8.keys() == bf16.keys()
    assert all(torch.equal(tensor, bf16[name]) for name, tensor in fp8.items())
    save_file({**raw, "unexpected": torch.ones(1)}, fp8_source / "model.safetensors")
    with pytest.raises(ValueError, match="shard contents do not match"):
        quantize_checkpoint(fp8_source, root / "invalid", **options)


if __name__ == "__main__":
    _block_model_dependencies()
    torch.set_num_threads(1)
    _fp8_worker(Path(sys.argv[1]))
