# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0

import json

import pytest
import torch

from gptqmodel import BACKEND, CalibrationConfig, DtypeConfig, GPTQModel, OffloadConfig, PlacementConfig
from gptqmodel.models._const import DEVICE
from gptqmodel.nn_modules.qlinear import AWQuantLinear, BaseQuantLinear, PackableQuantLinear
from gptqmodel.quantization.config import AWQConfig, GPTQConfig
from gptqmodel.utils.p2p import P2PConfig, configure_p2p
from gptqmodel.weight_loader import Placement
from tests.test_gigachat35_local_port import (
    expected_quantized_modules,
    tiny_model,
    write_tokenizer,
)


pytestmark = [
    pytest.mark.gpu,
    pytest.mark.skipif(not torch.cuda.is_available(), reason="requires an accelerator"),
]


def _family():
    return DEVICE.ROCM if torch.version.hip is not None else DEVICE.CUDA


def _ids():
    return torch.tensor([[1, 7, 9, 5, 12, 17, 21, 32, 15, 24, 36, 42, 51, 61, 11, 8]])


def test_gpu_flex_attention_matches_eager():
    from gptqmodel.models.ports.runtime.import_utils import is_torch_flex_attn_available

    if not is_torch_flex_attn_available():
        pytest.skip("PyTorch flex attention is unavailable")
    kwargs = {"qk_nope_head_dim": 16, "qk_rope_head_dim": 16, "v_head_dim": 16}
    eager = tiny_model(attn_implementation="eager", **kwargs).to("cuda:0", torch.float16)
    flex = tiny_model(attn_implementation="flex_attention", **kwargs).to("cuda:0", torch.float16)
    ids = _ids().to("cuda:0")
    with torch.no_grad():
        expected = eager(ids, use_cache=False).logits
        actual = flex(ids, use_cache=False).logits
    torch.testing.assert_close(actual, expected, atol=1e-3, rtol=1e-3)


def test_gpu_flash_attention_matches_eager_and_cached_decode():
    from gptqmodel.models.ports.runtime.import_utils import is_flash_attn_2_available

    if not is_flash_attn_2_available():
        pytest.skip("FlashAttention 2 is unavailable")
    kwargs = {"qk_nope_head_dim": 128, "qk_rope_head_dim": 64, "v_head_dim": 128}
    eager = tiny_model(attn_implementation="eager", **kwargs).to("cuda:0", torch.float16)
    flash = tiny_model(attn_implementation="flash_attention_2", **kwargs).to("cuda:0", torch.float16)
    ids = _ids().to("cuda:0")
    with torch.no_grad():
        expected = eager(ids, use_cache=False).logits
        actual = flash(ids, use_cache=False).logits
        torch.testing.assert_close(actual, expected, atol=3e-3, rtol=3e-3)

        part = flash(ids[:, :1], use_cache=True)
        part = flash(ids[:, 1:9], cache=part.cache)
        part = flash(ids[:, 9:], cache=part.cache)
        torch.testing.assert_close(part.logits[:, -1:], expected[:, -1:], atol=3e-3, rtol=3e-3)

        padded_ids = torch.cat((ids, ids.clone()), dim=0)
        padded_ids[1, 8:] = 0
        mask = torch.ones_like(padded_ids)
        mask[1, 8:] = 0
        padded = flash(padded_ids, attention_mask=mask, use_cache=False).logits
        assert torch.isfinite(padded).all()
        torch.testing.assert_close(padded[0], expected[0], atol=3e-3, rtol=3e-3)
        torch.testing.assert_close(padded[1, :8], expected[0, :8], atol=3e-3, rtol=3e-3)


def test_gpu_multi_device_placement_and_disk_offload(tmp_path):
    if torch.cuda.device_count() < 2:
        pytest.skip("requires at least two visible accelerators")
    source_dir = tmp_path / "source"
    source = tiny_model(first_k_dense_replace=1, v_head_dim=16)
    source.save(source_dir)
    write_tokenizer(source_dir)

    devices = [f"accel:{index}" for index in range(min(torch.cuda.device_count(), 4))]
    placement = Placement.split("model.layers", 4, devices, rest="accel:0")
    try:
        placed = GPTQModel.load(
            str(source_dir),
            backend=BACKEND.TORCH,
            dtypes=DtypeConfig(compute=torch.float16),
            placement=PlacementConfig(plan=placement, p2p=P2PConfig(mode="on")),
        )
        layer_devices = [
            sorted({str(parameter.device) for parameter in layer.parameters()})
            for layer in placed.model.model.layers
        ]
        expected_devices = [f"cuda:{index * len(devices) // 4}" for index in range(4)]
        assert layer_devices == [[device] for device in expected_devices]

        ids = _ids().to("cuda:0")
        with torch.no_grad():
            assert torch.isfinite(placed.model(ids, use_cache=False).logits).all()

        offload_dir = tmp_path / "offload"
        disk = GPTQModel.load(
            str(source_dir),
            backend=BACKEND.TORCH,
            dtypes=DtypeConfig(compute=torch.float16),
            placement=PlacementConfig(plan=Placement({"": "accel:0", "model.layers.[1:2]": "disk>accel:0"}, offload_dir=offload_dir)),
        )
        assert any(offload_dir.iterdir())
        with torch.no_grad():
            assert torch.isfinite(disk.model(ids, use_cache=False).logits).all()
    finally:
        configure_p2p(P2PConfig(mode="auto"))


def test_gpu_fp8_checkpoint_loads_and_matches_dequantized_oracle(tmp_path):
    if not hasattr(torch, "float8_e4m3fn"):
        pytest.skip("float8_e4m3fn is unavailable")
    from safetensors.torch import save_file

    from gptqmodel.nn_modules.qlinear.fp8 import TorchFP8Linear
    from tests.test_gigachat35_local_port import tiny_values

    source = tiny_model(first_k_dense_replace=1, v_head_dim=16).to(torch.float16)
    quantized = expected_quantized_modules(source.config)
    dense_projection = "model.layers.1.self_attn.gate"
    quantized.remove(dense_projection)
    output_projection = "model.layers.1.self_attn.out.weight"

    block = (8, 8)
    fp8_dtype = torch.float8_e4m3fn
    fp8_max = torch.finfo(fp8_dtype).max
    tensors = {}
    reference_state = {}
    for key, value in source.state_dict().items():
        if key.removesuffix(".weight") in quantized and key.endswith(".weight"):
            rows, cols = value.shape
            br, bc = block
            blocks = value.float().reshape(rows // br, br, cols // bc, bc)
            scale = (blocks.abs().amax(dim=(1, 3)) / fp8_max).clamp(min=torch.finfo(torch.float32).tiny)
            expanded = scale.repeat_interleave(br, dim=0).repeat_interleave(bc, dim=1)
            codes = (value.float() / expanded).clamp(-fp8_max, fp8_max).to(fp8_dtype)
            checkpoint_key = key if key != output_projection else "model.layers.1.self_attn.o_proj.weight"
            tensors[checkpoint_key] = codes
            tensors[checkpoint_key + "_scale_inv"] = scale.float()
            reference_state[key] = (codes.float() * expanded).to(torch.float16)
        else:
            tensors[key] = value
            reference_state[key] = value

    checkpoint = tmp_path / "fp8"
    checkpoint.mkdir()
    save_file(tensors, str(checkpoint / "model.safetensors"))
    values = tiny_values(first_k_dense_replace=1, v_head_dim=16)
    values["quantization_config"] = {
        "activation_scheme": "dynamic",
        "fmt": "e4m3",
        "quant_method": "fp8",
        "offload": OffloadConfig(enabled=False),
        "weight_block_size": list(block),
        "ignored_layers": [
            "lm_head", "embed_tokens", "shared_head.head", "mlp.gate.weight", "eh_proj",
            "self_attn.A_log", "self_attn.conv1d", "self_attn.dt_bias",
            "self_attn.in_proj_ba", "self_attn.norm.weight",
            "gate_up_projection", "gate_down_projection",
        ],
    }
    (checkpoint / "config.json").write_text(json.dumps(values))
    write_tokenizer(checkpoint)

    loaded = GPTQModel.load(
        str(checkpoint), backend=BACKEND.TORCH, placement=PlacementConfig(device="cuda:0"), dtypes=DtypeConfig(compute=torch.float16),
    )
    fp8_modules = {
        name: module for name, module in loaded.model.named_modules()
        if isinstance(module, TorchFP8Linear)
    }
    assert fp8_modules.keys() == quantized
    assert isinstance(loaded.model.get_submodule(dense_projection), torch.nn.Linear)
    assert all(module.weight.device.type == "cuda" for module in fp8_modules.values())

    reference = tiny_model(first_k_dense_replace=1, v_head_dim=16).to("cuda:0", torch.float16).eval()
    reference.load_state_dict(reference_state, strict=True)
    ids = _ids().to("cuda:0")
    with torch.no_grad():
        actual = loaded.model(ids, use_cache=False).logits.float()
        expected = reference(ids, use_cache=False).logits.float()
    torch.testing.assert_close(actual, expected, atol=3e-3, rtol=3e-3)


@pytest.mark.slow
@pytest.mark.parametrize("method", ["GPTQ", "AWQ"])
@pytest.mark.parametrize("q_lora_rank", [32, None], ids=["latent_q", "direct_q"])
def test_gpu_quantization_uses_gpu_pack_and_reloads(tmp_path, monkeypatch, method, q_lora_rank):
    from safetensors.torch import load_file

    from gptqmodel.nn_modules.qlinear.torch import TorchLinear
    from gptqmodel.nn_modules.qlinear.torch_awq import AwqTorchLinear

    source_dir = tmp_path / "source"
    source = tiny_model(
        q_lora_rank=q_lora_rank,
        kv_lora_rank=32,
        linear_num_key_heads=4,
        linear_num_value_heads=4,
        linear_key_head_dim=8,
        linear_value_head_dim=8,
        intermediate_size=64,
        moe_intermediate_size=64,
        v_head_dim=16,
        first_k_dense_replace=1,
    )
    source.save(source_dir)
    write_tokenizer(source_dir)
    ids = _ids()
    generator = torch.Generator().manual_seed(27)
    calibration_rows = torch.randint(4, source.config.vocab, (4, 1, 16), generator=generator)
    samples = [
        {"input_ids": row, "attention_mask": torch.ones_like(row)}
        for row in calibration_rows
    ]
    with torch.inference_mode():
        dense_logits = source(ids, use_cache=False).logits
        dense_tokens = source.generate(ids, max_new_tokens=4, do_sample=False, eos_token_id=None)
    assert torch.isfinite(dense_logits).all()
    assert dense_tokens.shape == (1, ids.shape[1] + 4)
    expected = expected_quantized_modules(source.config)
    assert len(expected) == (62 if q_lora_rank is None else 64)

    calls = []
    for cls in (PackableQuantLinear, AWQuantLinear):
        original = cls.pack_gpu

        def wrapped(self, *args, _original=original, **kwargs):
            result = _original(self, *args, **kwargs)
            calls.append(type(self).__name__)
            return result

        monkeypatch.setattr(cls, "pack_gpu", wrapped)

    config_kwargs = {
        "bits": 4,
        "group_size": 16,
        "device": _family(),
        "pack_impl": "auto",
        "offload": OffloadConfig(path=str(tmp_path / 'offload')),
    }
    if method == "AWQ":
        config_kwargs["fallback"] = None
        config = AWQConfig(**config_kwargs)
        packed_type = AwqTorchLinear
    else:
        config = GPTQConfig(**config_kwargs)
        packed_type = TorchLinear
    wrapper = GPTQModel.load(
        str(source_dir), quantization=config, backend=BACKEND.TORCH, dtypes=DtypeConfig(compute=torch.float16)
    )
    if method == "AWQ":
        for layer in wrapper.model.model.layers:
            assert wrapper.awq_fold_declarations(layer) == []
    wrapper.quantize(
        CalibrationConfig(dataset=samples, batch_size=1, min_length=1), backend=BACKEND.TORCH
    )
    packed = {
        name: module
        for name, module in wrapper.model.named_modules()
        if isinstance(module, BaseQuantLinear)
    }
    assert set(packed) == expected
    assert len(packed) == len(expected)
    assert all(type(module) is packed_type for module in packed.values())
    assert len(calls) == len(packed)
    wrapper_device = next(wrapper.model.parameters()).device
    wrapper_ids = ids.to(wrapper_device)
    with torch.inference_mode():
        logits = wrapper.model(wrapper_ids, use_cache=False).logits
        tokens = wrapper.model.generate(
            wrapper_ids, max_new_tokens=4, do_sample=False, eos_token_id=None
        )
    assert torch.isfinite(logits).all()
    assert tokens.shape == dense_tokens.shape
    assert tokens.min() >= 0 and tokens.max() < source.config.vocab
    saved = tmp_path / f"saved-{method}"
    wrapper.save(str(saved))
    payloads = list(saved.glob("*.safetensors"))
    assert payloads
    assert not list(saved.rglob("*.bin"))
    assert not list(saved.rglob("*.pt"))
    assert not list(saved.rglob("*.pth"))
    saved_keys = set(load_file(str(payloads[0])))
    assert {f"{name}.qweight" for name in expected} <= saved_keys
    for dense_owner in (
        "model.layers.0.input_layernorm.gate_up_projection",
        "model.layers.0.self_attn.conv1d",
        "model.layers.1.mlp.router",
    ):
        assert f"{dense_owner}.weight" in saved_keys
        assert f"{dense_owner}.qweight" not in saved_keys
    reloaded = GPTQModel.load(
        str(saved), backend=BACKEND.AUTO, placement=PlacementConfig(device="cuda:0"), dtypes=DtypeConfig(compute=torch.float16),
    )
    reloaded_packed = {
        name: module
        for name, module in reloaded.model.named_modules()
        if isinstance(module, BaseQuantLinear)
    }
    assert set(reloaded_packed) == expected
    assert len(reloaded_packed) == len(expected)
    if method == "GPTQ":
        assert all(
            type(module).__name__ == "TorchLinear"
            for module in reloaded_packed.values()
        )
    else:
        assert all(type(module) is AwqTorchLinear for module in reloaded_packed.values())
    with torch.no_grad():
        logits = reloaded.model(ids.to("cuda:0"), use_cache=False).logits
        tokens = reloaded.model.generate(
            ids.to("cuda:0"), max_new_tokens=4, do_sample=False, eos_token_id=None
        )
    assert torch.isfinite(logits).all()
    assert tokens.shape == dense_tokens.shape
    assert tokens.min() >= 0 and tokens.max() < source.config.vocab
