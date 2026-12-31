# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0
"""End-to-end NVFP4 quantize / save / reload lifecycle on a tiny model."""

from __future__ import annotations

import json

import pytest
import torch
from safetensors import safe_open
from tokenizers import Tokenizer, models, pre_tokenizers

import gptqmodel.nn_modules.qlinear.nvfp4 as nvfp4_module
from gptqmodel import CalibrationConfig, DtypeConfig, GPTQModel, OffloadConfig, PlacementConfig
from gptqmodel.models.ports.native.llama.configuration_llama import LlamaConfig
from gptqmodel.models.ports.native.llama.modeling_llama import LlamaForCausalLM
from gptqmodel.models.ports.runtime import TokenizersBackend
from gptqmodel.quantization.config import QuantizeConfig
from gptqmodel.utils.nvfp4_triton import nvfp4_w4a16_available


def _tokenizer():
    words = (
        "[UNK]", "[PAD]", "<s>", "</s>", "A", "short", "calibration", "sentence",
        "about", "fox", "Another", "moon", ".", "runs",
    )
    inner = Tokenizer(
        models.WordLevel(vocab={word: i for i, word in enumerate(words)}, unk_token="[UNK]")
    )
    inner.pre_tokenizer = pre_tokenizers.Whitespace()
    return TokenizersBackend(
        tokenizer_object=inner,
        unk_token="[UNK]",
        pad_token="[PAD]",
        bos_token="<s>",
        eos_token="</s>",
    )


def _tiny_source(path):
    torch.manual_seed(41)
    path.mkdir()
    config = LlamaConfig(
        vocab_size=32,
        hidden_size=128,
        intermediate_size=256,
        num_hidden_layers=2,
        num_attention_heads=4,
        num_key_value_heads=4,
        max_position_embeddings=256,
        bos_token_id=2,
        eos_token_id=3,
        pad_token_id=1,
    )
    LlamaForCausalLM(config).save(path)
    _tokenizer().save(path)


@pytest.mark.parametrize(
    "device",
    ["cpu", pytest.param("cuda", marks=pytest.mark.skipif(
        not torch.cuda.is_available(), reason="requires an accelerator runtime"
    ))],
)
def test_nvfp4_quantize_save_reload(tmp_path, device):
    source = tmp_path / "source"
    saved = tmp_path / "quantized"
    _tiny_source(source)

    qcfg = QuantizeConfig(
        method="nvfp4",
        placement=PlacementConfig(device=device),
        bits=4,
        group_size=16,
        desc_act=False,
        offload=OffloadConfig(enabled=False),
    )
    model = GPTQModel.load(str(source), quantization=qcfg, dtypes=DtypeConfig(compute=torch.bfloat16))
    calibration = [
        "A short calibration sentence about a fox. A short calibration sentence about a fox.",
        "Another sentence about the moon. Another sentence about the moon.",
    ]
    model.quantize(CalibrationConfig(dataset=calibration, batch_size=1))

    selected = [
        (name, module)
        for name, module in model.model.named_modules()
        if isinstance(module, nvfp4_module.NVFP4Linear)
    ]
    assert len(selected) == 14
    assert not isinstance(model.model.lm_head, nvfp4_module.NVFP4Linear)
    for _, module in selected:
        assert module.weight.dtype == torch.uint8
        assert tuple(module.weight.shape) == (module.out_features, module.in_features // 2)
        assert tuple(module.weight_scale.shape) == (
            module.out_features,
            module.in_features // 16,
        )
        assert module.weight_scale_2.numel() == 1
        assert bool((module.weight_scale >= 1).all())
        assert bool((module.weight_scale <= 126).all())

    # Quantization may leave the packed modules on the host; the in-session
    # model is only guaranteed to run after an explicit move back.
    model.model.to(device)
    ids = torch.tensor([[4, 5, 6, 7, 8, 9, 10, 11]], device=device)
    with torch.no_grad():
        expected = model.model(ids).logits.float()

    model.save(str(saved))
    payload = json.loads((saved / "config.json").read_text())
    quantization = payload["quantization_config"]
    assert quantization["quant_method"] == "nvfp4"
    assert quantization["bits"] == 4
    assert quantization["group_size"] == 16
    assert quantization["block_size"] == 16
    with safe_open(saved / "model.safetensors", framework="pt", device="cpu") as exported:
        metadata = exported.metadata()
        assert metadata["quant_method"] == "nvfp4"
        assert metadata["nvfp4_bits"] == "4"
        assert metadata["nvfp4_block_size"] == "16"

    loaded = GPTQModel.load(str(saved), placement=PlacementConfig(device=device), dtypes=DtypeConfig(compute=torch.bfloat16))
    restored = [
        (name, module)
        for name, module in loaded.model.named_modules()
        if isinstance(module, nvfp4_module.NVFP4Linear)
    ]
    assert [name for name, _ in restored] == [name for name, _ in selected]
    for (name, original), (_, reloaded) in zip(selected, restored):
        # AUTO placement may pick a different ordinal for the reloaded model,
        # so compare the checkpoint payloads on the host.
        assert torch.equal(original.weight.cpu(), reloaded.weight.cpu()), name
        assert torch.equal(original.weight_scale.cpu(), reloaded.weight_scale.cpu()), name
        assert torch.equal(
            original.weight_scale_2.cpu(), reloaded.weight_scale_2.cpu()
        ), name

    with torch.no_grad():
        loaded_device = next(loaded.model.parameters()).device
        actual = loaded.model(ids.to(loaded_device)).logits.float().cpu()
    expected = expected.cpu()
    torch.testing.assert_close(actual, expected, rtol=2e-3, atol=2e-3)


def test_nvfp4_rejects_desc_act():
    with pytest.raises(ValueError, match="desc_act"):
        QuantizeConfig(method="nvfp4", bits=4, group_size=16, desc_act=True)


@pytest.mark.parametrize("device", ("cpu", "cuda"))
def test_nvfp4_calibration_loss_keeps_wide_row_workspace_bounded(device):
    from gptqmodel.quantization.nvfp4 import NVFP4Task

    if device == "cuda" and not torch.cuda.is_available():
        pytest.skip("requires CUDA")
    rows, columns = 329, 32
    rng = torch.Generator().manual_seed(8797)
    source = torch.randn((rows, columns), generator=rng)
    activations = torch.randn((91, columns), generator=rng) / 8
    layer = torch.nn.Linear(columns, rows, bias=False, device=device)
    with torch.no_grad():
        layer.weight.copy_(source)
    task = NVFP4Task(layer)
    task.add_batch(activations.to(device))
    with torch.profiler.profile(activities=[torch.profiler.ProfilerActivity.CPU], record_shapes=True) as profile:
        result, _, loss = task.quantize()

    projected = activations.double() @ source.double().T
    error = activations.double() @ (result.weight.cpu() - source).double().T
    assert loss == pytest.approx((error.square().sum() / projected.square().sum()).item(), rel=1e-6)
    assert result.packed.shape == (rows, columns // 2)
    products = [
        event.input_shapes[0] for event in profile.key_averages(group_by_input_shape=True)
        if event.key == "aten::mm" and event.input_shapes[1] == [columns, columns]
    ]
    assert products
    assert all(shape[0] < rows for shape in products)


@pytest.mark.parametrize("device", ("cpu", "cuda", "two_cuda"))
def test_nvfp4_shared_hessian_outlives_leader_without_duplicate_storage(device):
    from gptqmodel.quantization.nvfp4 import NVFP4Task

    if device != "cpu" and not torch.cuda.is_available():
        pytest.skip("requires CUDA")
    if device == "two_cuda" and torch.cuda.device_count() < 2:
        pytest.skip("requires two CUDA devices")
    source = torch.device("cuda:0" if device == "two_cuda" else device)
    target = torch.device("cuda:1" if device == "two_cuda" else device)
    leader = NVFP4Task(torch.nn.Linear(32, 2, device=source))
    followers = [NVFP4Task(torch.nn.Linear(32, 2, device=target)) for _ in range(2)]
    activations = torch.eye(32, device=source)
    activations[0, 1] = 0.25
    expected = (activations.double().T @ activations.double()).float().to(target)
    leader.add_batch(activations)
    for follower in followers:
        follower.adopt_hessian_from(leader)
    original = leader.materialize_hessian()
    leader.free()

    first, second = (follower.materialize_hessian() for follower in followers)
    assert first.data_ptr() == second.data_ptr()
    if device != "two_cuda":
        assert first.data_ptr() == original.data_ptr()
    torch.testing.assert_close(first, expected, atol=0, rtol=0)
    followers[0].free()
    result, _, loss = followers[1].quantize()
    assert result.packed.shape == (2, 16)
    assert loss > 0


@pytest.mark.parametrize("device", ("cpu", "cuda"))
@pytest.mark.parametrize("adopt", (False, True))
def test_nvfp4_resumes_capture_after_materializing_hessian(device, adopt):
    from gptqmodel.quantization.nvfp4 import NVFP4Task

    if device == "cuda" and not torch.cuda.is_available():
        pytest.skip("requires CUDA")

    generator = torch.Generator().manual_seed(8470)
    activations = torch.randint(-4, 5, (43, 32), generator=generator).to(device, dtype=torch.float32)
    source = torch.nn.Linear(32, 8, device=device, dtype=torch.bfloat16)
    with torch.no_grad():
        source.weight.copy_(torch.randn(8, 32, generator=generator))
    original = NVFP4Task(source)
    original.add_batch(activations[:23])
    snapshot = original.materialize_hessian()
    resumed = NVFP4Task(source) if adopt else original
    if adopt:
        resumed.adopt_hessian_from(original)

    resumed.add_batch(activations[23:])
    first_batch = activations[:23].double()
    all_batches = activations.double()
    expected = (all_batches.T @ all_batches).float()
    assert resumed.nsamples == len(activations)
    torch.testing.assert_close(resumed.materialize_hessian(), expected, rtol=0, atol=0)
    torch.testing.assert_close(snapshot, (first_batch.T @ first_batch).float(), rtol=0, atol=0)
    if adopt:
        assert original.materialize_hessian().data_ptr() == snapshot.data_ptr()

    continuous = NVFP4Task(source)
    continuous.add_batch(activations[:23])
    continuous.add_batch(activations[23:])
    result, _, loss = resumed.quantize()
    reference, _, reference_loss = continuous.quantize()
    assert loss == reference_loss
    assert torch.equal(result.packed, reference.packed)
    assert torch.equal(result.scale_codes, reference.scale_codes)
    assert torch.equal(result.global_scale, reference.global_scale)


@pytest.mark.parametrize(
    ("device", "dynamic", "factors"),
    [
        ("cpu", {}, 8),
        ("cpu", {r".*\.self_attn\.q$": {"damp_percent": 0.03}}, 10),
        ("cpu", {r".*\.self_attn\.q$": {"fallback": {"threshold": 1000}}}, 8),
        pytest.param("cuda", {}, 8, marks=pytest.mark.skipif(
            not torch.cuda.is_available(), reason="requires an accelerator runtime"
        )),
    ],
    ids=["cpu", "distinct-damping", "fallback", "cuda"],
)
def test_nvfp4_shared_input_reuses_factor_and_preserves_packed_bytes(
    tmp_path, monkeypatch, device, dynamic, factors
):
    from gptqmodel.looper.nvfp4_processor import NVFP4Processor
    from gptqmodel.looper.shared_input import SharedInputCaptureMixin
    from gptqmodel.quantization import nvfp4

    source = tmp_path / "source"
    _tiny_source(source)
    target = torch.device(device, 0) if device == "cuda" else torch.device(device)
    calls = []
    solve = nvfp4._solve_factor

    def record(hessian, damping):
        calls.append(hessian.device)
        return solve(hessian, damping)

    monkeypatch.setattr(nvfp4, "_solve_factor", record)

    def quantize():
        # The expected counts are for one compute device. A shared cohort
        # can legitimately produce separate factors on different devices.
        qcfg = QuantizeConfig(
            method="nvfp4", placement=PlacementConfig(device=target, compute_device_filter=lambda devices: [candidate for candidate in devices if candidate == target]), offload=OffloadConfig(enabled=False), dynamic=dynamic,
        )
        model = GPTQModel.load(str(source), quantization=qcfg, dtypes=DtypeConfig(compute=torch.bfloat16))
        model.quantize(CalibrationConfig(dataset=[
            "A short calibration sentence about a fox. A short calibration sentence about a fox.",
            "Another sentence about the moon. Another sentence about the moon.",
        ], batch_size=1))
        return {
            name: (layer.weight.clone(), layer.weight_scale.clone(), layer.weight_scale_2.clone())
            for name, layer in model.model.named_modules()
            if isinstance(layer, nvfp4_module.NVFP4Linear)
        }

    with monkeypatch.context() as patch:
        patch.setattr(
            NVFP4Processor, "_shared_input_task_adopt", SharedInputCaptureMixin._shared_input_task_adopt,
        )
        reference = quantize()
    assert len(reference) == 14
    has_rtn_fallback = any("fallback" in rule for rule in dynamic.values())
    assert len(calls) == (12 if has_rtn_fallback else 14)
    assert set(calls) == {target}

    calls.clear()
    actual = quantize()
    assert actual.keys() == reference.keys()
    for name, tensors in actual.items():
        for tensor, expected in zip(tensors, reference[name], strict=True):
            assert torch.equal(tensor, expected), name
    assert len(calls) == factors
    assert set(calls) == {target}


@pytest.mark.skipif(
    not torch.cuda.is_available(), reason="requires an accelerator runtime"
)
def test_nvfp4_fused_forward_matches_the_portable_path(tmp_path, monkeypatch):
    if not nvfp4_w4a16_available(torch.device("cuda")):
        pytest.skip("fused NVFP4 kernel unavailable")

    source = tmp_path / "source"
    _tiny_source(source)
    qcfg = QuantizeConfig(
        method="nvfp4", bits=4, group_size=16, desc_act=False, offload=OffloadConfig(enabled=False)
    )
    model = GPTQModel.load(str(source), quantization=qcfg, placement=PlacementConfig(device="cuda"), dtypes=DtypeConfig(compute=torch.bfloat16))
    calibration = [
        "A short calibration sentence about a fox. A short calibration sentence about a fox.",
        "Another sentence about the moon. Another sentence about the moon.",
    ]
    model.quantize(CalibrationConfig(dataset=calibration, batch_size=1))
    model.model.to("cuda")
    ids = torch.tensor([[4, 5, 6, 7, 8, 9, 10, 11]], device="cuda")

    with torch.no_grad():
        fused = model.model(ids).logits.float()
    with monkeypatch.context() as patch:
        patch.setattr(nvfp4_module, "nvfp4_w4a16_available", lambda device=None: False)
        with torch.no_grad():
            portable = model.model(ids).logits.float()
    torch.testing.assert_close(fused, portable, rtol=2e-3, atol=2e-3)
