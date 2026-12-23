# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0

import json

import pytest
import torch

from gptqmodel import BACKEND, CalibrationConfig, GPTQModel
from gptqmodel.models._const import DEVICE
from gptqmodel.nn_modules.qlinear import AWQuantLinear, BaseQuantLinear, PackableQuantLinear
from gptqmodel.quantization.config import AWQConfig, GPTQConfig
from gptqmodel.utils.p2p import P2PConfig, configure_p2p
from gptqmodel.weight_loader import Placement
from tests.test_gigachat35_local_port import tiny_model, write_tokenizer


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
    source.save_pretrained(source_dir)
    write_tokenizer(source_dir)

    devices = [f"accel:{index}" for index in range(min(torch.cuda.device_count(), 4))]
    placement = Placement.split("model.layers", 4, devices, rest="accel:0")
    try:
        placed = GPTQModel.load(
            str(source_dir),
            backend=BACKEND.TORCH,
            dtype=torch.float16,
            placement=placement,
            p2p=P2PConfig(mode="on"),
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
            dtype=torch.float16,
            placement=Placement({"": "accel:0", "model.layers.[1:2]": "disk>accel:0"}),
            offload_dir=offload_dir,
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

    from gptqmodel.models.definitions.gigachat35 import GigaChat35QModel
    from gptqmodel.nn_modules.qlinear.fp8 import TorchFP8Linear
    from tests.test_gigachat35_local_port import tiny_values

    source = tiny_model(first_k_dense_replace=1, v_head_dim=16).to(torch.float16)
    plan = GigaChat35QModel(model=source, quantized=False, quantize_config=None).module_plan()
    quantized = []
    for name, module in source.named_modules():
        if not isinstance(module, torch.nn.Linear):
            continue
        parts = name.split(".")
        if len(parts) >= 4 and parts[:2] == ["model", "layers"]:
            spec = plan.find(".".join(parts[3:]))
            if spec is not None and spec.quantize:
                quantized.append(name)

    block = (8, 8)
    fp8_dtype = torch.float8_e4m3fn
    fp8_max = torch.finfo(fp8_dtype).max
    tensors = {}
    reference_state = {}
    for key, value in source.state_dict().items():
        if value.ndim == 2 and any(key == name + ".weight" for name in quantized):
            rows, cols = value.shape
            br, bc = block
            blocks = value.float().reshape(rows // br, br, cols // bc, bc)
            scale = (blocks.abs().amax(dim=(1, 3)) / fp8_max).clamp(min=torch.finfo(torch.float32).tiny)
            expanded = scale.repeat_interleave(br, dim=0).repeat_interleave(bc, dim=1)
            codes = (value.float() / expanded).clamp(-fp8_max, fp8_max).to(fp8_dtype)
            tensors[key] = codes
            tensors[key + "_scale_inv"] = scale.float()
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
        str(checkpoint), backend=BACKEND.TORCH, device="cuda:0", dtype=torch.float16,
        offload_dir=tmp_path / "load-fp8",
    )
    fp8_modules = [module for module in loaded.model.modules() if isinstance(module, TorchFP8Linear)]
    assert len(fp8_modules) == len(quantized)
    assert all(module.weight.device.type == "cuda" for module in fp8_modules)

    reference = tiny_model(first_k_dense_replace=1, v_head_dim=16).to("cuda:0", torch.float16).eval()
    reference.load_state_dict(reference_state, strict=True)
    ids = _ids().to("cuda:0")
    with torch.no_grad():
        actual = loaded.model(ids, use_cache=False).logits.float()
        expected = reference(ids, use_cache=False).logits.float()
    torch.testing.assert_close(actual, expected, atol=3e-3, rtol=3e-3)


@pytest.mark.slow
@pytest.mark.parametrize("method", ["GPTQ", "AWQ"])
def test_gpu_quantization_uses_gpu_pack_and_reloads(tmp_path, monkeypatch, method):
    source_dir = tmp_path / "source"
    source = tiny_model(
        q_lora_rank=32,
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
    source.save_pretrained(source_dir)
    write_tokenizer(source_dir)
    ids = _ids()
    samples = [{"input_ids": ids, "attention_mask": torch.ones_like(ids)}]

    calls = []
    for cls in (PackableQuantLinear, AWQuantLinear):
        original = cls.pack_gpu

        def wrapped(self, *args, _original=original, **kwargs):
            result = _original(self, *args, **kwargs)
            calls.append(type(self).__name__)
            return result

        monkeypatch.setattr(cls, "pack_gpu", wrapped)

    config_cls = GPTQConfig if method == "GPTQ" else AWQConfig
    config = config_cls(
        bits=4,
        group_size=16,
        device=_family(),
        pack_impl="auto",
        offload_to_disk_path=str(tmp_path / "offload"),
    )
    wrapper = GPTQModel.load(
        str(source_dir), quantize_config=config, backend=BACKEND.TORCH, dtype=torch.float16
    )
    wrapper.quantize(
        CalibrationConfig(dataset=samples, batch_size=1, min_length=1), backend=BACKEND.TORCH
    )
    packed = [module for module in wrapper.model.modules() if isinstance(module, BaseQuantLinear)]
    assert len(calls) == len(packed)
    saved = tmp_path / f"saved-{method}"
    wrapper.save(str(saved))
    reloaded = GPTQModel.load(
        str(saved), backend=BACKEND.AUTO, device="cuda:0", dtype=torch.float16,
        offload_dir=tmp_path / "load-quantized",
    )
    with torch.no_grad():
        logits = reloaded.model(ids.to("cuda:0"), use_cache=False).logits
    assert torch.isfinite(logits).all()
