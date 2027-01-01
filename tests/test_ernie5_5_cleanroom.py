# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0
"""Black-box ERNIE 5.5 Flash fixture parity and GPTQ projection checks."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path

import pytest
import torch
from safetensors.torch import load_file, save_file

from gptqmodel import GPTQModel, OffloadConfig, PlacementConfig
from gptqmodel.quantization.config import FORMAT, CalibrationConfig, QuantizeConfig
from gptqmodel_torch.ernie5_5.cache import ErnieDraftCache


FIXTURES = Path(__file__).parent / "fixtures" / "cleanroom" / "ernie5_5"
FP32_ATOL = FP32_RTOL = 1e-5
CONFIDENCE_ATOL = CONFIDENCE_RTOL = 1e-6
BF16_TOL = 0.0


def _assert_tensor(actual, expected, *, atol, rtol, label):
    assert isinstance(actual, torch.Tensor), f"{label}: result is not a tensor"
    assert actual.dtype == expected.dtype, (
        f"{label}: dtype {actual.dtype} != {expected.dtype}"
    )
    assert tuple(actual.shape) == tuple(expected.shape), (
        f"{label}: shape {tuple(actual.shape)} != {tuple(expected.shape)}"
    )
    assert torch.isfinite(actual).all(), f"{label}: non-finite result"
    diff = (actual.float() - expected.float()).abs()
    bound = atol + rtol * expected.float().abs()
    bad = diff > bound
    if bad.any():
        flat = bad.flatten().nonzero().flatten()
        index = flat[0].item()
        raise AssertionError(
            f"{label}: mismatch at flat index {index} "
            f"expected={expected.flatten()[index].item()} "
            f"actual={actual.flatten()[index].item()} "
            f"error={diff.flatten()[index].item()} bound={bound.flatten()[index].item()} "
            f"count={int(bad.sum())}"
        )


def _assert_int(actual, expected, label):
    assert actual.dtype == expected.dtype, f"{label}: dtype differs"
    assert tuple(actual.shape) == tuple(expected.shape), f"{label}: shape differs"
    assert torch.equal(actual, expected), (
        f"{label}: expected={expected.tolist()} actual={actual.tolist()}"
    )


def test_fixture_checksums():
    checksums = json.loads((FIXTURES / "checksums.json").read_text(encoding="utf-8"))
    assert checksums
    for relative, digest in checksums.items():
        path = FIXTURES / relative
        assert path.is_file(), f"missing fixture file {relative}"
        actual = hashlib.sha256(path.read_bytes()).hexdigest()
        assert actual == digest, f"checksum mismatch for {relative}"


@pytest.fixture(scope="module", autouse=True)
def _single_thread():
    torch.set_num_threads(1)


@pytest.mark.parametrize("number", ["1", "2"])
def test_frozen_checkpoint_cases(number):
    torch.manual_seed(0)
    model = GPTQModel.load(str(FIXTURES / number), placement=PlacementConfig(device="cpu"), backend="torch")
    inputs = load_file(str(FIXTURES / f"{number}_inputs.safetensors"))
    expected = load_file(str(FIXTURES / f"{number}_expected.safetensors"))
    outputs = {}

    prompt_out = model.model(
        input_ids=inputs["prompt"], use_cache=False, output_mtp_features=True
    )
    outputs["full"] = prompt_out.logits
    outputs["features"] = prompt_out.mtp_features

    outputs["padded"] = model.model(
        input_ids=inputs["batch"], attention_mask=inputs["mask"], use_cache=False
    ).logits

    outputs["long_full"] = model.model(
        input_ids=inputs["long"], use_cache=False
    ).logits

    cache = None
    start = 0
    lengths = []
    for end, key in ((64, "chunks64"), (127, "chunks127"), (130, "chunks130")):
        out = model.model(input_ids=inputs["long"][:, start:end], cache=cache, use_cache=True)
        cache = out.cache
        outputs[key] = out.logits
        lengths.append(cache.get_seq_length())
        start = end
    outputs["chunks_lengths"] = torch.tensor(lengths, dtype=torch.int64)

    cache = None
    lengths = []
    out = model.model(input_ids=inputs["long"][:, :126], cache=cache, use_cache=True)
    cache = out.cache
    outputs["decode126"] = out.logits
    lengths.append(cache.get_seq_length())
    for index in range(126, 130):
        out = model.model(
            input_ids=inputs["long"][:, index : index + 1], cache=cache, use_cache=True
        )
        cache = out.cache
        outputs[f"decode{index + 1}"] = out.logits
        lengths.append(cache.get_seq_length())
    outputs["decode_lengths"] = torch.tensor(lengths, dtype=torch.int64)

    draft_cache = ErnieDraftCache(model.model.config)
    draft_ids, draft_logits, confidence = model.model.forward_spec(
        inputs["prompt"][:, -1],
        prompt_out.mtp_features,
        cache=draft_cache,
        temperature=0.0,
    )
    outputs["draft_ids"] = draft_ids
    outputs["draft_logits"] = draft_logits
    outputs["confidence"] = confidence

    for use_cache in (False, True):
        for do_sample in (False, True):
            torch.manual_seed(456)
            generated = model.model.generate(
                input_ids=inputs["prompt"],
                max_new_tokens=4,
                use_cache=use_cache,
                do_sample=do_sample,
            )
            outputs[f"generate_{use_cache}_{do_sample}"] = generated

    outputs["encoded"] = torch.tensor(model.tokenizer.encode("t4"), dtype=torch.int64)

    assert set(outputs) == set(expected), (
        f"case {number}: field set mismatch: "
        f"extra={sorted(set(outputs) - set(expected))} "
        f"missing={sorted(set(expected) - set(outputs))}"
    )

    exact_int = {
        "chunks_lengths",
        "decode_lengths",
        "draft_ids",
        "encoded",
        "generate_False_False",
        "generate_False_True",
        "generate_True_False",
        "generate_True_True",
    }
    for name, want in expected.items():
        got = outputs[name]
        if name == "features":
            _assert_tensor(got, want, atol=BF16_TOL, rtol=BF16_TOL, label=f"{number}.{name}")
        elif name == "confidence":
            _assert_tensor(
                got, want, atol=CONFIDENCE_ATOL, rtol=CONFIDENCE_RTOL, label=f"{number}.{name}"
            )
        elif name in exact_int:
            _assert_int(got, want, f"{number}.{name}")
        else:
            _assert_tensor(got, want, atol=FP32_ATOL, rtol=FP32_RTOL, label=f"{number}.{name}")


def test_quantized_projection_fixture(tmp_path):
    inputs = load_file(str(FIXTURES / "quant_inputs.safetensors"))
    expected = load_file(str(FIXTURES / "quant_expected.safetensors"))
    calibration_rows = inputs["calibration"]
    calibration = CalibrationConfig(dataset=calibration_rows, min_length=0)
    selected = ["layers.0.self_attn.wq_a", "layers.1.self_attn.wkv_b"]

    torch.manual_seed(789)
    config = QuantizeConfig(
        bits=4,
        group_size=32,
        desc_act=False,
        act_group_aware=False,
        mse=0,  # the released fixture was recorded without a scale search
        offload=OffloadConfig(path=str(tmp_path / 'offload')),
    )
    wrapper = GPTQModel.load(
        str(FIXTURES / "2"), quantization=config, placement=PlacementConfig(device="cpu"), backend="torch"
    )
    wrapper.quantize(calibration=calibration, projections=selected)
    model = wrapper.model
    model.eval()

    calibration_ids = calibration_rows.to(dtype=torch.int64)
    packed = model(input_ids=calibration_ids, use_cache=False).logits
    _assert_tensor(packed, expected["packed"], atol=FP32_ATOL, rtol=FP32_RTOL, label="quant.packed")

    torch.manual_seed(456)
    packed_ids = model.generate(
        input_ids=calibration_ids, max_new_tokens=3, do_sample=False, use_cache=True
    )
    _assert_int(packed_ids, expected["packed_ids"], "quant.packed_ids")

    projections = model.config.gptqmodel_ernie_projections
    assert set(projections) == set(selected)
    for path in selected:
        assert projections[path] == {
            "bits": 4,
            "group_size": 32,
            "sym": True,
            "desc_act": False,
            "pack_dtype": "int32",
        }
    source = model.config.gptqmodel_ernie_source_quantization
    assert source["quant_method"] == "fp8"
    assert source["expert_dtype"] == "mxfp4"
    assert source["scale_fmt"] == "ue8m0"
    assert source["weight_block_size"] == [128, 128]

    destination = tmp_path / "quantized"
    wrapper.save(str(destination))
    saved_config = json.loads((destination / "config.json").read_text(encoding="utf-8"))
    assert "auto_map" not in saved_config
    assert saved_config["gptqmodel_ernie_projections"] == projections
    assert saved_config["quantization_config"]["format"] == FORMAT.GPTQ_V2.value
    assert saved_config["quantization_config"]["checkpoint_format"] == FORMAT.GPTQ_V2.value
    assert (destination / "model.safetensors.index.json").is_file()
    assert (destination / "tokenizer.json").is_file()

    reloaded = GPTQModel.load(str(destination), placement=PlacementConfig(device="cpu"), backend="torch")
    reload_model = reloaded.model
    reload_model.eval()
    reload_logits = reload_model(input_ids=calibration_ids, use_cache=False).logits
    _assert_tensor(
        reload_logits, expected["reload"], atol=FP32_ATOL, rtol=FP32_RTOL, label="quant.reload"
    )
    torch.manual_seed(456)
    reload_ids = reload_model.generate(
        input_ids=calibration_ids, max_new_tokens=3, do_sample=False, use_cache=True
    )
    _assert_int(reload_ids, expected["reload_ids"], "quant.reload_ids")

    # Older exports stored one GPTQ payload per MLA head. The fixture has
    # four heads of 32 output rows, each aligned to a GPTQ packing word.
    index_path = destination / "model.safetensors.index.json"
    index = json.loads(index_path.read_text(encoding="utf-8"))
    weights = index["weight_map"]
    prefix = "layers.1.self_attn.wkv_b.projections."
    name = weights[prefix + "0.qweight"]
    shard_path = destination / name
    tensors = load_file(shard_path)
    for leaf in ("qweight", "qzeros", "scales", "g_idx", "qzeros_format"):
        source = prefix + "0." + leaf
        value = tensors.pop(source)
        del weights[source]
        chunks = value.chunk(4, dim=-1) if leaf in ("qweight", "qzeros", "scales") else [value] * 4
        for head, chunk in enumerate(chunks):
            target = f"{prefix}{head}.{leaf}"
            tensors[target] = chunk.clone(memory_format=torch.contiguous_format)
            weights[target] = name
    save_file(tensors, shard_path)
    index_path.write_text(json.dumps(index), encoding="utf-8")
    legacy = GPTQModel.load(destination, placement=PlacementConfig(device="cpu"), backend="torch")
    assert len(legacy.model.layers[1].self_attn.wkv_b.projections) == 4
    legacy_logits = legacy.model(input_ids=calibration_ids, use_cache=False).logits
    _assert_tensor(legacy_logits, expected["reload"], atol=FP32_ATOL, rtol=FP32_RTOL, label="quant.legacy")

    resaved = tmp_path / "resaved"
    legacy.save(resaved)
    resaved_index = json.loads((resaved / index_path.name).read_text(encoding="utf-8"))["weight_map"]
    resaved_heads = {key for key in resaved_index if key.startswith(prefix)}
    assert resaved_heads == {key for key in weights if key.startswith(prefix)}
    resaved_model = GPTQModel.load(resaved, placement=PlacementConfig(device="cpu"), backend="torch").model
    torch.testing.assert_close(
        resaved_model(input_ids=calibration_ids, use_cache=False).logits, legacy_logits, atol=0, rtol=0,
    )

    tensors[prefix + "1.qzeros_format"].fill_(1)
    save_file(tensors, shard_path)
    with pytest.raises(ValueError, match="requires the v2 zero-point convention"):
        GPTQModel.load(destination, placement=PlacementConfig(device="cpu"), backend="torch")


@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires a CUDA or ROCm device")
def test_accelerator_projection_gptq_round_trip(tmp_path):
    device = "cuda:0"
    inputs = load_file(str(FIXTURES / "quant_inputs.safetensors"))["calibration"]
    config = QuantizeConfig(
        bits=4, group_size=32, desc_act=False, act_group_aware=False, placement=PlacementConfig(device=device), offload=OffloadConfig(enabled=False),
    )
    wrapper = GPTQModel.load(FIXTURES / "2", quantization=config, placement=PlacementConfig(device=device), backend="torch")
    selected = ["layers.0.self_attn.wo_a", "layers.1.self_attn.wkv_b"]
    wrapper.quantize(CalibrationConfig(dataset=inputs, min_length=0), projections=selected)
    assert set(wrapper.model.config.gptqmodel_ernie_projections) == set(selected)
    for path in selected:
        packed = wrapper.model.get_submodule(path).projections
        assert all(str(projection.qweight.device) == device for projection in packed)
    before = wrapper.model(input_ids=inputs, use_cache=False).logits
    assert torch.isfinite(before).all()
    destination = tmp_path / "packed"
    wrapper.save(destination)
    reloaded = GPTQModel.load(destination, placement=PlacementConfig(device=device), backend="torch").model
    after = reloaded(input_ids=inputs, use_cache=False).logits
    torch.testing.assert_close(after, before, atol=0, rtol=0)
