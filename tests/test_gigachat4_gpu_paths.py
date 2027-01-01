# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0

import pytest
import torch

from gptqmodel import BACKEND, CalibrationConfig, DtypeConfig, GPTQModel, OffloadConfig, PlacementConfig
from gptqmodel.models._const import DEVICE
from gptqmodel.models.ports.gigachat4.modeling_gigachat4 import GigaChat4DynamicCache
from gptqmodel.nn_modules.qlinear import BaseQuantLinear
from gptqmodel.nn_modules.qlinear.torch import TorchLinear
from gptqmodel.nn_modules.qlinear.torch_awq import AwqTorchLinear
from gptqmodel.quantization.config import AWQConfig, GPTQConfig
from tests.test_gigachat4_local_port import disable_checkpoint_offload, tiny_model, write_tokenizer


pytestmark = [
    pytest.mark.gpu,
    pytest.mark.skipif(
        not torch.cuda.is_available(), reason="requires an accelerator"
    ),
]


def _family():
    return DEVICE.ROCM if torch.version.hip is not None else DEVICE.CUDA


GPU_TINY_OPTIONS = {
    "hidden_size": 32,
    "intermediate_size": 64,
    "moe_intermediate_size": 32,
    "num_hidden_layers": 2,
    "num_attention_heads": 4,
    "num_key_value_heads": 4,
    "q_lora_rank": 32,
    "kv_lora_rank": 48,
    "qk_nope_head_dim": 16,
    "qk_rope_head_dim": 16,
    "v_head_dim": 8,
    "n_routed_experts": 2,
    "num_experts_per_tok": 2,
    "first_k_dense_replace": 1,
    "full_attention_layers": [1],
    "linear_num_key_heads": 4,
    "linear_num_value_heads": 8,
    "linear_key_head_dim": 4,
    "linear_value_head_dim": 4,
    "index_n_heads": 4,
    "index_head_dim": 16,
    "index_topk": 2,
}


def _expected_gpu_quantized_paths() -> set[str]:
    return {
        "model.layers.0.self_attn.in_proj_qkvz",
        "model.layers.0.self_attn.out",
        "model.layers.0.mlp.gate",
        "model.layers.0.mlp.up",
        "model.layers.0.mlp.down",
        "model.layers.1.self_attn.q_a_proj",
        "model.layers.1.self_attn.q_b_proj",
        "model.layers.1.self_attn.kv_a_proj_with_mqa",
        "model.layers.1.self_attn.kv_b_proj",
        "model.layers.1.self_attn.out",
        "model.layers.1.mlp.experts.0.gate",
        "model.layers.1.mlp.experts.0.up",
        "model.layers.1.mlp.experts.0.down",
        "model.layers.1.mlp.experts.1.gate",
        "model.layers.1.mlp.experts.1.up",
        "model.layers.1.mlp.experts.1.down",
        "model.layers.1.mlp.shared_experts.gate",
        "model.layers.1.mlp.shared_experts.up",
        "model.layers.1.mlp.shared_experts.down",
    }


def test_gpu_dense_baseline_forward_and_generate():
    model = tiny_model(**GPU_TINY_OPTIONS).to(
        "cuda:0", dtype=torch.float16
    )
    ids = torch.tensor(
        [[1, 5, 7, 8, 9, 10, 11], [1, 6, 4, 3, 10, 11, 12]],
        device="cuda:0",
    )
    mask = torch.ones_like(ids)
    mask[0, :2] = 0
    with torch.inference_mode():
        logits = model(ids, attention_mask=mask, use_cache=False).logits
        assert torch.isfinite(logits).all()
        uncached = model.generate(
            ids,
            attention_mask=mask,
            max_new_tokens=2,
            do_sample=False,
            eos_token_id=None,
            use_cache=False,
        )
        cached = model.generate(
            ids,
            attention_mask=mask,
            max_new_tokens=2,
            do_sample=False,
            eos_token_id=None,
            use_cache=True,
        )
    assert uncached.shape == (2, ids.shape[1] + 2)
    assert torch.equal(uncached, cached)


@pytest.mark.parametrize("full_attention_layers", [[1], [1, 2]])
def test_dsa_index_keys_follow_offloaded_kv_cache(full_attention_layers):
    model = tiny_model(
        **(GPU_TINY_OPTIONS | {"num_hidden_layers": 3, "full_attention_layers": full_attention_layers})
    ).to("cuda:0", dtype=torch.float16)
    ids = torch.tensor([[1, 5, 7, 8, 9]], device="cuda:0")
    cache = GigaChat4DynamicCache(config=model.config, offloading=True)
    resident = GigaChat4DynamicCache(config=model.config)
    with torch.inference_mode():
        for start, end in ((0, 3), (3, 4), (4, 5)):
            chunk = ids[:, start:end]
            expected = model(chunk, cache=resident, use_cache=True).logits
            actual = model(chunk, cache=cache, use_cache=True).logits
            torch.testing.assert_close(actual, expected, atol=0, rtol=0)
        for layer_idx in full_attention_layers:
            layer = cache.layers[layer_idx]
            assert layer.keys.device == layer.index_keys.device
            assert layer.keys.shape[-2] == layer.index_keys.shape[1] == ids.shape[1]
        assert cache.layers[full_attention_layers[-1]].index_keys.device.type == "cpu"


def test_dense_mla_flex_attention_matches_eager():
    model = tiny_model(**(GPU_TINY_OPTIONS | {"dense_attention_layers": [1], "v_head_dim": 32})).to("cuda:0")
    ids = torch.tensor([[1, 5, 7, 9, 11]], device="cuda:0")
    with torch.inference_mode():
        model.set_attn_implementation("eager")
        expected = model(ids, use_cache=False).logits
        model.set_attn_implementation("flex_attention")
        actual = model(ids, use_cache=False).logits
        assert model.config._attn_implementation == "flex_attention"
    torch.testing.assert_close(actual, expected, atol=2e-5, rtol=2e-5)


@pytest.mark.parametrize("method", ["gptq", "awq"])
def test_gpu_quantization_pack_save_reload_forward_generate(
    tmp_path, method
):
    source = tiny_model(**GPU_TINY_OPTIONS)
    source_dir = tmp_path / "source"
    source.save(source_dir)
    write_tokenizer(source_dir)
    generator = torch.Generator().manual_seed(31)
    rows = torch.randint(
        4, source.config.vocab, (2, 1, 8), generator=generator
    )
    samples = [
        {"input_ids": row, "attention_mask": torch.ones_like(row)}
        for row in rows
    ]
    if method == "gptq":
        qcfg = GPTQConfig(
            bits=4,
            group_size=16,
            placement=PlacementConfig(device=_family()),
            offload=OffloadConfig(path=str(tmp_path / 'offload-gptq')),
        )
        expected_type = TorchLinear
    else:
        qcfg = AWQConfig(
            bits=4,
            group_size=16,
            placement=PlacementConfig(device=_family()),
            fallback=None,
            offload=OffloadConfig(path=str(tmp_path / 'offload-awq')),
        )
        expected_type = AwqTorchLinear

    wrapper = GPTQModel.load(
        str(source_dir),
        quantization=qcfg,
        backend=BACKEND.TORCH,
        dtypes=DtypeConfig(compute=torch.float16),
    )
    for layer in wrapper.model.model.layers:
        assert wrapper.awq_fold_declarations(layer) == []
    wrapper.quantize(
        CalibrationConfig(dataset=samples, batch_size=1, min_length=1),
        backend=BACKEND.TORCH,
    )

    expected = _expected_gpu_quantized_paths()
    packed = {
        name: module
        for name, module in wrapper.model.named_modules()
        if isinstance(module, BaseQuantLinear)
    }
    assert len(expected) == 19
    assert set(packed) == expected
    assert all(type(module) is expected_type for module in packed.values())
    for module in packed.values():
        assert module.qweight is not None and module.qweight.numel() > 0
        assert module.scales is not None and module.scales.numel() > 0
        assert module.qweight.dtype == torch.int32

    target = tmp_path / f"saved-{method}"
    wrapper.save(str(target))
    assert list(target.glob("*.safetensors"))
    assert not list(target.glob("*.bin"))
    reload_target = tmp_path / f"reload-{method}"
    disable_checkpoint_offload(target, reload_target)
    reloaded = GPTQModel.load(
        str(reload_target),
        backend=BACKEND.TORCH,
        placement=PlacementConfig(device="cuda:0"),
        dtypes=DtypeConfig(compute=torch.float16),
    )
    reloaded_packed = {
        name: module
        for name, module in reloaded.model.named_modules()
        if isinstance(module, BaseQuantLinear)
    }
    assert reloaded.model.config._attn_implementation != "flash_attention_2"
    assert set(reloaded_packed) == expected
    assert all(
        type(module) is expected_type
        for module in reloaded_packed.values()
    )
    ids = samples[0]["input_ids"].to("cuda:0")
    mask = samples[0]["attention_mask"].to("cuda:0")
    with torch.inference_mode():
        reloaded_logits = reloaded.model(ids, use_cache=False).logits
        assert torch.isfinite(reloaded_logits).all()
        reloaded_uncached = reloaded.generate(
            ids,
            attention_mask=mask,
            max_new_tokens=2,
            do_sample=False,
            eos_token_id=None,
            use_cache=False,
        )
        reloaded_cached = reloaded.generate(
            ids,
            attention_mask=mask,
            max_new_tokens=2,
            do_sample=False,
            eos_token_id=None,
            use_cache=True,
        )
    assert torch.equal(reloaded_uncached, reloaded_cached)
