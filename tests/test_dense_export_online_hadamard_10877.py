# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0
"""Dense export must fold a rotated GPTQ down projection's online Hadamard."""

import json

import pytest
import torch
import torch.nn as nn
from safetensors.torch import load_file, save_file

from gptqmodel.models.loader import _setup_rotation_online_had
from gptqmodel.nn_modules.qlinear.torch import TorchLinear
from gptqmodel.nn_modules.qlinear.torch import dequantize_model as dequantize_in_memory
from gptqmodel.quantization.config import FORMAT
from gptqmodel.quantization.rotation.hadamard_utils import get_hadK, matmul_hadU
from gptqmodel.utils.model_dequant import (
    _resume_identity,
    _write_resume_manifest,
    dequantize_model,
)
from tests.test_torch_weight_storage import build_case


@pytest.fixture(params=["cpu", "cuda"])
def device(request):
    if request.param == "cuda" and not torch.cuda.is_available():
        pytest.skip("CUDA or ROCm device required")
    yield request.param
    if request.param == "cuda":
        torch.cuda.synchronize()


def _wrap_down_projection(module: nn.Module) -> nn.Module:
    model = nn.Module()
    model.layers = nn.ModuleList([nn.Module()])
    model.layers[0].mlp = nn.Module()
    model.layers[0].mlp.down_proj = module
    return model


def _constant_down_projection(device: str) -> TorchLinear:
    module = TorchLinear(
        bits=4,
        group_size=64,
        desc_act=False,
        sym=True,
        in_features=64,
        out_features=32,
        bias=False,
        format=FORMAT.GPTQ_V2,
        register_buffers=True,
        compile=False,
    )
    module.qweight.fill_(0x01234567)
    module.qzeros.zero_()
    module.scales.fill_(0.5)
    module.g_idx.zero_()
    module.post_init()
    return module.to(device).eval()


def _write_gptq_checkpoint(
    path,
    *,
    intermediate_size: int,
    group_size: int,
    tensors: dict[str, torch.Tensor],
    rotation: str = "hadamard",
    model_type: str = "llama",
) -> None:
    path.mkdir(parents=True)
    config = {
        "architectures": ["LlamaForCausalLM"],
        "model_type": model_type,
        "hidden_size": 32,
        "intermediate_size": intermediate_size,
        "num_hidden_layers": 1,
        "num_attention_heads": 2,
        "num_key_value_heads": 2,
        "head_dim": 16,
        "vocab_size": 64,
        "max_position_embeddings": 64,
        "tie_word_embeddings": False,
        "quantization_config": {
            "quant_method": "gptq",
            "checkpoint_format": "gptq_v2",
            "bits": 4,
            "group_size": group_size,
            "sym": True,
            "desc_act": False,
            "rotation": rotation,
        },
    }
    (path / "config.json").write_text(json.dumps(config), encoding="utf-8")
    save_file(
        {name: tensor.contiguous() for name, tensor in tensors.items()},
        str(path / "model.safetensors"),
    )


def _packed_tensors(module: TorchLinear, prefix: str) -> dict[str, torch.Tensor]:
    return {
        f"{prefix}.qweight": module.qweight.clone(),
        f"{prefix}.qzeros": module.qzeros.clone(),
        f"{prefix}.scales": module.scales.clone(),
        f"{prefix}.g_idx": module.g_idx.clone(),
    }


def test_in_memory_dequantize_folds_constant_online_hadamard(device):
    module = _constant_down_projection(device)
    model = _wrap_down_projection(module)
    _setup_rotation_online_had(model, "hadamard", dtype=torch.float32)

    x = torch.ones(1, 64, dtype=torch.float32, device=device)
    runtime = model.layers[0].mlp.down_proj(x)
    torch.testing.assert_close(runtime, torch.full_like(runtime, 28.0), rtol=0, atol=1e-4)

    dense_model = dequantize_in_memory(model, dtype=torch.float32)
    dense = dense_model.layers[0].mlp.down_proj(x)
    torch.testing.assert_close(dense, runtime, rtol=0, atol=1e-4)
    torch.testing.assert_close(dense, torch.full_like(dense, 28.0), rtol=0, atol=1e-4)


@pytest.mark.parametrize("dtype", [torch.float16, torch.float64])
def test_in_memory_export_rounds_after_folding(device, dtype):
    module = _constant_down_projection(device)
    module.qweight[:4].fill_(0x77777777)
    module.qweight[4:].fill_(0x11111111)
    scale = 0.333251953125
    module.scales.fill_(scale)
    model = _wrap_down_projection(module)
    _setup_rotation_online_had(model, "hadamard", dtype=torch.float32)

    # Each half is constant. Only the sum and difference of the two halves
    # survive the normalized Walsh transform.
    expected = torch.zeros((32, 64), dtype=dtype, device=device)
    expected[:, 0] = 4 * (7 + 1) * scale
    expected[:, 32] = 4 * (7 - 1) * scale
    dequantize_in_memory(model, dtype=dtype)
    torch.testing.assert_close(model.layers[0].mlp.down_proj.weight, expected, rtol=0, atol=0)


def test_disk_dequantize_folds_constant_online_hadamard(tmp_path, device):
    module = _constant_down_projection("cpu")
    prefix = "model.layers.0.mlp.down_proj"
    source = tmp_path / "source"
    _write_gptq_checkpoint(
        source,
        intermediate_size=64,
        group_size=64,
        tensors=_packed_tensors(module, prefix),
    )

    dense_dir = tmp_path / "dense"
    dequantize_model(src=source, dst=dense_dir, dtype=torch.float32, device=device)
    exported = load_file(str(dense_dir / "model.safetensors"))
    weight = exported[f"{prefix}.weight"]

    x = torch.ones(1, 64, dtype=torch.float32)
    actual = x @ weight.T
    torch.testing.assert_close(actual, torch.full_like(actual, 28.0), rtol=0, atol=1e-4)


def test_disk_dequantize_leaves_non_down_projection_unfolded(tmp_path):
    module = _constant_down_projection("cpu")
    down_prefix = "model.layers.0.mlp.down_proj"
    up_prefix = "model.layers.0.mlp.up_proj"
    source = tmp_path / "source"
    _write_gptq_checkpoint(
        source,
        intermediate_size=64,
        group_size=64,
        tensors={
            **_packed_tensors(module, down_prefix),
            **_packed_tensors(module, up_prefix),
        },
    )

    dense_dir = tmp_path / "dense"
    dequantize_model(src=source, dst=dense_dir, dtype=torch.float32, device="cpu")
    exported = load_file(str(dense_dir / "model.safetensors"))
    x = torch.ones(1, 64, dtype=torch.float32)
    down = x @ exported[f"{down_prefix}.weight"].T
    up = x @ exported[f"{up_prefix}.weight"].T
    torch.testing.assert_close(down, torch.full_like(down, 28.0), rtol=0, atol=1e-4)
    torch.testing.assert_close(up, torch.full_like(up, 112.0), rtol=0, atol=1e-4)


def test_resume_rebuilds_rotated_export_written_before_folding(tmp_path):
    module = _constant_down_projection("cpu")
    prefix = "model.layers.0.mlp.down_proj"
    source = tmp_path / "source"
    _write_gptq_checkpoint(
        source,
        intermediate_size=64,
        group_size=64,
        tensors=_packed_tensors(module, prefix),
    )

    dense_dir = tmp_path / "dense"
    dense_dir.mkdir()
    stale_weight = module.dequantize_weight().T.contiguous()
    save_file({f"{prefix}.weight": stale_weight}, str(dense_dir / "model.safetensors"))
    old_identity = _resume_identity(
        source,
        ["model.safetensors"],
        torch.float32,
        decode_config=json.loads((source / "config.json").read_text(encoding="utf-8")),
        format_name="gptq",
    )
    _write_resume_manifest(dense_dir, old_identity, ["model.safetensors"])

    dequantize_model(
        src=source,
        dst=dense_dir,
        dtype=torch.float32,
        device="cpu",
        resume=True,
    )
    exported = load_file(str(dense_dir / "model.safetensors"))
    x = torch.ones(1, 64, dtype=torch.float32)
    actual = x @ exported[f"{prefix}.weight"].T
    torch.testing.assert_close(actual, torch.full_like(actual, 28.0), rtol=0, atol=1e-4)


def test_dense_export_rejects_rotation_without_a_known_model_definition(tmp_path):
    module = _constant_down_projection("cpu")
    prefix = "model.layers.0.mlp.down_proj"
    source = tmp_path / "source"
    _write_gptq_checkpoint(
        source,
        intermediate_size=64,
        group_size=64,
        tensors=_packed_tensors(module, prefix),
        model_type="unknown_rotated_family",
    )

    dense_dir = tmp_path / "dense"
    with pytest.raises(ValueError, match="model definition is unavailable"):
        dequantize_model(src=source, dst=dense_dir, dtype=torch.float32, device="cpu")
    assert not dense_dir.exists()


def test_in_memory_dequantize_folds_non_self_inverse_hadamard(tmp_path, device):
    in_features, out_features = 96, 32
    had_K, K = get_hadK(in_features)
    assert K == 12
    transform = matmul_hadU(torch.eye(in_features))
    assert not torch.allclose(transform, transform.T, atol=1e-5)
    assert not torch.allclose(transform @ transform, torch.eye(in_features), atol=1e-5)

    module, _ = build_case(
        bits=4,
        group_size=32,
        fmt=FORMAT.GPTQ_V2,
        in_features=in_features,
        out_features=out_features,
    )
    module = module.to(device)
    model = _wrap_down_projection(module)
    _setup_rotation_online_had(model, "hadamard", dtype=torch.float32)

    generator = torch.Generator().manual_seed(10877)
    x = torch.randn(2, in_features, generator=generator, dtype=torch.float32).to(device)
    runtime = model.layers[0].mlp.down_proj(x)
    raw = x @ module.dequantize_weight(dtype=torch.float32)
    assert not torch.allclose(runtime, raw, rtol=0, atol=1e-4)

    dense_model = dequantize_in_memory(model, dtype=torch.float32)
    dense = dense_model.layers[0].mlp.down_proj(x)
    torch.testing.assert_close(dense, runtime, rtol=0, atol=1e-5)


def test_disk_dequantize_folds_non_self_inverse_hadamard(tmp_path, device):
    in_features, out_features = 96, 32
    module, _ = build_case(
        bits=4,
        group_size=32,
        fmt=FORMAT.GPTQ_V2,
        in_features=in_features,
        out_features=out_features,
    )
    prefix = "model.layers.0.mlp.down_proj"
    source = tmp_path / "source"
    _write_gptq_checkpoint(
        source,
        intermediate_size=in_features,
        group_size=32,
        tensors=_packed_tensors(module, prefix),
    )

    runtime_module = module.to(device)
    runtime_model = _wrap_down_projection(runtime_module)
    _setup_rotation_online_had(runtime_model, "hadamard", dtype=torch.float32)
    generator = torch.Generator().manual_seed(10877)
    x = torch.randn(2, in_features, generator=generator, dtype=torch.float32).to(device)
    runtime = runtime_model.layers[0].mlp.down_proj(x)

    dense_dir = tmp_path / "dense"
    dequantize_model(src=source, dst=dense_dir, dtype=torch.float32, device=device)
    exported = load_file(str(dense_dir / "model.safetensors"))
    weight = exported[f"{prefix}.weight"].to(device)
    dense = x @ weight.T
    torch.testing.assert_close(dense, runtime, rtol=0, atol=1e-5)


def test_disk_rotation_preserves_fp64_products(tmp_path, device):
    module = _constant_down_projection("cpu")
    module.qweight.fill_(0x77777777)
    prefix = "model.layers.0.mlp.down_proj"
    tensors = _packed_tensors(module, prefix)
    scales = tensors[f"{prefix}.scales"].float().fill_(0.1)
    tensors[f"{prefix}.scales"] = scales
    source = tmp_path / "source"
    _write_gptq_checkpoint(source, intermediate_size=64, group_size=64, tensors=tensors)

    dense_dir = tmp_path / "dense"
    dense_dir.mkdir()
    stale = torch.zeros((32, 64), dtype=torch.float64)
    stale[:, 0] = scales[0] * 7 * 8
    save_file({f"{prefix}.weight": stale}, str(dense_dir / "model.safetensors"))
    identity = _resume_identity(
        source,
        ["model.safetensors"],
        torch.float64,
        decode_config=json.loads((source / "config.json").read_text(encoding="utf-8")),
        format_name="gptq",
    )
    identity["source"]["online_hadamard_fold"] = "v1"
    _write_resume_manifest(dense_dir, identity, ["model.safetensors"])
    dequantize_model(src=source, dst=dense_dir, dtype=torch.float64, device=device, resume=True)
    weight = load_file(str(dense_dir / "model.safetensors"))[f"{prefix}.weight"]
    # A constant row has only a DC coefficient, scaled by sqrt(64).
    expected = torch.zeros((32, 64), dtype=torch.float64)
    expected[:, 0] = scales[0].double() * 7 * 8
    torch.testing.assert_close(weight, expected, rtol=0, atol=0)
