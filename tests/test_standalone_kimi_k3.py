# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0
"""Exercise the independent K3 runtime with native and converted expert weights."""

import json
import subprocess
import sys
from pathlib import Path

import pytest
import torch

from gptqmodel_torch import BatchingConfig, KVCacheConfig, RadixConfig


_IDS = {"one": [1, 8, 9, 3, 5, 13], "two": [1, 8, 9, 3, 7, 2, 15]}
_GROUP = 16


def _released_key(name):
    if ".mlp.router." in name:
        return name.replace(".mlp.router.", ".block_sparse_moe.gate.")
    if ".mlp.experts." in name:
        name = name.replace(".mlp.experts.", ".block_sparse_moe.experts.")
        return name.replace(".gate.", ".w1.").replace(".up.", ".w3.").replace(".down.", ".w2.")
    if ".mlp.shared_experts." in name:
        return name.replace(".mlp.shared_experts.", ".block_sparse_moe.shared_experts.")
    if ".mlp.routed_expert_" in name:
        return name.replace(".mlp.routed_expert_", ".block_sparse_moe.routed_expert_")
    return name


def _tiny_source():
    from gptqmodel.models.ports.kimi_k3.modeling_kimi_linear import KimiLinearForCausalLM
    from tests.test_kimi_k3_local_port import tiny_config

    cfg = tiny_config(
        hidden_size=32, routed_expert_hidden_size=32, moe_intermediate_size=32, intermediate_size=64,
        num_attention_heads=4, num_key_value_heads=4, q_lora_rank=16, kv_lora_rank=16,
        qk_nope_head_dim=4, qk_rope_head_dim=16, v_head_dim=8,
        linear_attn_config={"kda_layers": [1, 3], "full_attn_layers": [2, 4], "head_dim": 16,
                            "num_heads": 8, "short_conv_kernel_size": 3, "use_full_rank_gate": True,
                            "gate_lower_bound": -5.0},
        attn_implementation="eager",
    )
    model = KimiLinearForCausalLM(cfg).eval()
    text = cfg.to_dict()
    text["quantization_config"] = {
        "quant_method": "compressed-tensors", "format": "mxfp4-pack-quantized",
        "config_groups": {"group_0": {
            "format": "mxfp4-pack-quantized", "weights": {
                "type": "float", "num_bits": 4, "group_size": 32, "scale_dtype": "torch.uint8",
                "symmetric": True, "dynamic": False,
            },
        }},
    }
    config = {"model_type": "kimi_k3", "architectures": ["KimiK3ForConditionalGeneration"], "text_config": text,
              "vision_config": {"patch_size": 2}, "auto_map": {"AutoModel": "untrusted.Invalid"}}
    source, reference = {}, {}
    table = torch.tensor([0., .5, 1., 1.5, 2., 3., 4., 6., 0., -.5, -1., -1.5, -2., -3., -4., -6.])
    for name, value in model.state_dict().items():
        released_name = _released_key(name)
        if ".experts." in name:
            codes = torch.randint(16, value.shape)
            exponents = torch.randint(117, 120, (value.size(0), value.size(1) // 32), dtype=torch.uint8)
            prefix = "language_model." + released_name.removesuffix(".weight")
            source[prefix + ".weight_packed"] = (codes[:, ::2] | (codes[:, 1::2] << 4)).to(torch.uint8)
            source[prefix + ".weight_scale"] = exponents
            value = torch.ldexp(table[codes], (exponents.int() - 127).repeat_interleave(32, dim=1))
        else:
            source["language_model." + released_name] = value
        reference[name] = value
    source["vision_tower.patch_embed.proj.weight"] = torch.ones(2, 3, 2, 2)
    return model, config, source, reference


def _trace(model, device):
    traces, tokens = {}, {}
    for name, ids in _IDS.items():
        ids = torch.tensor([ids], device=device)
        result = model(ids, use_cache=True)
        cache = result.cache
        traces[name + ".prefill"] = result.logits.cpu()
        tokens[name] = []
        for i in range(3):
            next_id = result.logits[:, -1:].argmax(-1)
            tokens[name].append(next_id.item())
            result = model(next_id, use_cache=True, cache=cache)
            traces[f"{name}.{i}"] = result.logits.cpu()
    return traces, tokens


def test_kimi_k3_a_log_uses_only_the_active_heads(tmp_path):
    from datashoal import SafeTensors

    from gptqmodel_torch.checkpoint import _checkpoint_index
    from gptqmodel_torch.kimi_k3_checkpoint import normalize_k3_index

    name = "language_model.model.layers.0.self_attn.A_log"
    path = tmp_path / "model.safetensors"
    value = torch.cat((torch.arange(96, dtype=torch.float32), torch.zeros(32)))
    SafeTensors.save(path, {name: value})
    assert torch.equal(normalize_k3_index(_checkpoint_index(tmp_path), True, 96, 32, 32).refs[name].load(), value[:96])

    value[127] = 1
    SafeTensors.save(path, {name: value})
    with pytest.raises(ValueError, match="A_log padding"):
        normalize_k3_index(_checkpoint_index(tmp_path), True, 96, 32, 32)


@torch.inference_mode()
def _worker(source, target, mode, device):
    from datashoal import SafeTensors

    from tests.test_standalone_llama import _block_model_dependencies

    _block_model_dependencies()
    from gptqmodel_torch import load_checkpoint
    from gptqmodel_torch.checkpoint import checkpoint_tensors, quantize_checkpoint
    from gptqmodel_torch.checkpoint_inspection import inspect_checkpoint
    from gptqmodel_torch.mx import E8M0Linear

    if mode == "native":
        target.mkdir()
        layout = inspect_checkpoint(source)
        assert layout.format == "mxfp4-pack-quantized" and layout.packed_projections == 36
        model = load_checkpoint(source, dtype=torch.float32, device=device)
        experts = [module for module in model.modules() if isinstance(module, E8M0Linear)]
        assert len(experts) == 36
        assert all(set(expert.state_dict()) == {"blocks", "scales"} for expert in experts)
    else:
        quantize_checkpoint(source, target, group_size=_GROUP, checkpoint_format=mode)
        tensors = dict(checkpoint_tensors(target))
        assert torch.equal(tensors["vision_tower.patch_embed.proj.weight"], torch.ones(2, 3, 2, 2))
        assert (target / "preprocessor_config.json").read_bytes() == (source / "preprocessor_config.json").read_bytes()
        assert all(not key.endswith("weight_packed") for key in tensors)
        model = load_checkpoint(target, device=device, dtype=torch.float32)
    traces, expected = _trace(model, device)
    scheduler = model.continuous_dispatch(kv=KVCacheConfig(backend="paged", tokens_per_page=2, attn="gather", radix=RadixConfig()), batching=BatchingConfig(max_batch_size=2))

    def drain(keys):
        output = {key: [] for key in keys}
        for _ in range(16):
            for name, token, done in scheduler.step():
                output[name].append(token)
                assert done == (len(output[name]) == 3)
        return output

    for name, ids in _IDS.items():
        scheduler.submit(name, ids, max_new_tokens=3)
    assert drain(_IDS) == expected
    scheduler.submit("radix", _IDS["one"], max_new_tokens=3)
    scheduler._admit()
    assert scheduler._active["radix"].position >= 4
    assert drain(("radix",))["radix"] == expected["one"]
    SafeTensors.save(target / "trace.safetensors", traces)


def _converted_reference(target, mode, reference):
    from gptqmodel_torch.checkpoint import checkpoint_tensors
    from tests.test_standalone_beam import unpack_weights

    weights = unpack_weights(dict(checkpoint_tensors(target)), mode, _GROUP, torch.float32)
    result = {}
    for key in reference:
        canonical = key.replace(".block_sparse_moe.", ".mlp.").replace(".self_attn_res_", ".self_attention_res_")
        for bank, name in ((1, "gate"), (2, "down"), (3, "up")):
            if ".experts." in canonical and canonical.endswith(f".w{bank}.weight"):
                canonical = canonical.removesuffix(f"w{bank}.weight") + name + ".weight"
        result[key] = weights["language_model." + canonical]
    return result


@pytest.mark.parametrize("mode", ["native", "gemm", "gptq_v2"])
@pytest.mark.parametrize("device", ["cpu", pytest.param(
    "cuda", marks=pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA"),
)])
@torch.inference_mode()
def test_kimi_k3_attn_res_and_mixed_cache(tmp_path, mode, device):
    from datashoal import SafeTensors

    torch.manual_seed(43)
    model, config, native, reference = _tiny_source()
    source, target = tmp_path / "source", tmp_path / "target"
    source.mkdir()
    (source / "config.json").write_text(json.dumps(config))
    (source / "preprocessor_config.json").write_text('{"patch_size":2}\n')
    SafeTensors.save(source / "model.safetensors", native, metadata={"format": "pt"})
    subprocess.run([sys.executable, "-m", __name__, str(source), str(target), mode, device], check=True, timeout=120)
    if mode != "native":
        reference = _converted_reference(target, mode, reference)
    model.load_state_dict(reference, strict=True)
    model.to(device)
    expected, _ = _trace(model, device)
    with SafeTensors.load(target / "trace.safetensors") as trace:
        for key, value in expected.items():
            got = trace.torch(key)
            torch.testing.assert_close(got, value, atol=2e-6, rtol=2e-4)
            assert torch.equal(got.argmax(-1), value.argmax(-1))


if __name__ == "__main__":
    torch.set_num_threads(4)
    _worker(Path(sys.argv[1]), Path(sys.argv[2]), *sys.argv[3:])
