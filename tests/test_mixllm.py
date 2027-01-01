# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0

from __future__ import annotations

import copy
import json
from types import SimpleNamespace

import pytest
import torch
import torch.nn as nn
import torch.nn.functional as F

from gptqmodel import OffloadConfig
from gptqmodel.quantization import FORMAT
from gptqmodel.quantization.config import METHOD, MixLLMConfig


def test_config_and_method_registration():
    cfg = MixLLMConfig(bits=4, high_bits=8, high_percent=10, group_size=128)
    assert cfg.method is METHOD.MIXLLM
    assert cfg.format is FORMAT.MIXLLM
    assert cfg.to_dict()["high_percent"] == 10
    with pytest.raises(ValueError):
        MixLLMConfig(high_percent=150)
    with pytest.raises(ValueError):
        MixLLMConfig(group_size=64)


def test_codec_round_trip_and_bpw():
    from gptqmodel.quantization.mixllm_codec import (
        decode_codes,
        pack_w4_codes,
        packed_bytes,
        stored_bpw,
        unpack_w4_codes,
    )

    codes = torch.randint(0, 16, (5, 256), dtype=torch.int64)
    packed = pack_w4_codes(codes)
    assert packed.dtype == torch.uint8
    assert packed.shape == (5, 128)
    assert torch.equal(unpack_w4_codes(packed, 5, 256), codes.to(torch.uint8))
    # low nibble = even input column, high nibble = odd input column
    assert int(packed[0, 0]) == int(codes[0, 0]) | (int(codes[0, 1]) << 4)
    w8 = torch.randint(-127, 128, (3, 256), dtype=torch.int8)
    assert decode_codes(w8) is w8
    b = packed_bytes(out_features=576, in_features=4096, low_rows=576, high_rows=0, group_size=128)
    # 4-bit codes + FP16 scales + uint8 zeros + int32 row indices
    assert b == 576 * 2048 + 576 * 32 * 2 + 576 * 32 + 576 * 4
    assert stored_bpw(576, 4096, 576, 0) == pytest.approx(8 * (2048 + 32 * 3 + 4) / 4096)


def test_global_selection_formula_and_stable_ties():
    from gptqmodel.quantization.mixllm_selection import salience_from_gradients, select_high_rows

    # row 0: u = [1, -1], row 1: u = 0.5, row 2: u = 0
    grads = {
        "a": torch.tensor([[1.0, -1.0], [0.5, 0.5], [0.0, 0.0]]),
        "b": torch.tensor([[0.0, 0.0]]),
    }
    deltas = {
        "a": torch.tensor([[1.0, 1.0], [1.0, 0.0], [1.0, 1.0]]),
        "b": torch.tensor([[1.0, 0.0]]),
    }
    scores = salience_from_gradients(grads, deltas)
    # u + u^2/2: row0 u=0 -> 0; row1 u=.5 -> .625; row2 u=0 ->0
    assert scores["a"].tolist() == pytest.approx([0.0, 0.625, 0.0])
    assert scores["b"].tolist() == pytest.approx([0.0])
    selected = select_high_rows(scores, 2)
    assert selected["a"] == [0, 1]  # stable: row 1 (0.625), then earliest zero row
    assert selected["b"] == []


def test_quantizer_and_linear_round_trip():
    from gptqmodel.nn_modules.qlinear.mixllm import MixLLMLinear
    from gptqmodel.quantization.config import MixLLMConfig
    from gptqmodel.quantization.mixllm import MixLLM

    torch.manual_seed(0)
    linear = nn.Linear(256, 8, bias=True)
    with torch.no_grad():
        linear.weight.normal_(0, 0.5)
        linear.bias.normal_(0, 0.2)
    cfg = MixLLMConfig(bits=4, high_bits=8, group_size=128, high_percent=0, use_clip=True)
    task = MixLLM(module=linear, qcfg=cfg, high_rows=[3, 5])
    result, _, _ = task.quantize()
    assert result.low_rows == 6 and result.high_rows == 2
    module = MixLLMLinear(
        bits=4, high_bits=8, in_features=256, out_features=8, bias=True,
        group_size=128, dtype=torch.float32,
    )
    module.pack(linear=linear, mixllm_result=result)
    x = torch.randn(4, 256)
    with torch.inference_mode():
        y = module(x)
        expected = F.linear(x, result.quantized_weight, linear.bias)
    torch.testing.assert_close(y, expected, rtol=1e-4, atol=1e-4)
    assert "weight" not in module.state_dict()
    # low rows are 4-bit, high rows 8-bit: packed W4 is exactly half the bytes
    state = module.state_dict()
    assert state["mixllm_w4_codes"].dtype == torch.uint8
    assert state["mixllm_w8_codes"].dtype == torch.int8
    assert state["mixllm_w4_indices"].tolist() == [0, 1, 2, 4, 6, 7]
    assert state["mixllm_w8_indices"].tolist() == [3, 5]


@pytest.mark.cpu
@pytest.mark.parametrize("offload_to_disk", [False, True])
def test_mixllm_tiny_model_quantize_save_reload(tmp_path, offload_to_disk):
    from transformers import Qwen2Config, Qwen2ForCausalLM

    from gptqmodel import BACKEND, CalibrationConfig, DtypeConfig, GPTQModel, PlacementConfig
    from tests.tiny_remote_models import build_wordlevel_tokenizer

    source_dir = tmp_path / "source"
    source_dir.mkdir()
    config = Qwen2Config(
        num_hidden_layers=1, hidden_size=128, intermediate_size=256,
        num_attention_heads=4, num_key_value_heads=4, vocab_size=64,
        pad_token_id=0, bos_token_id=1, eos_token_id=2,
        tie_word_embeddings=False, max_position_embeddings=64,
    )
    torch.manual_seed(0)
    Qwen2ForCausalLM(config).save_pretrained(source_dir)
    build_wordlevel_tokenizer().save(source_dir)
    qcfg = MixLLMConfig(
        bits=4, high_bits=8, group_size=128, high_percent=10,
        offload=OffloadConfig(enabled=offload_to_disk, path=str(tmp_path / 'offload')), placement=PlacementConfig(device="cpu"),
    )
    model = GPTQModel.load(str(source_dir), quantization=qcfg, dtypes=DtypeConfig(compute=torch.bfloat16))
    if offload_to_disk:
        assert model.checkpoint_source is not None
    calibration = [
        {"input_ids": torch.tensor([[1, 3, 5, 7, 9, 11, 13, 15]]),
         "attention_mask": torch.ones((1, 8), dtype=torch.int64)}
        for _ in range(4)
    ]
    model.quantize(
        CalibrationConfig(dataset=calibration, batch_size=1, min_length=1),
        backend=BACKEND.MIXLLM_TORCH,
    )
    input_ids = torch.tensor([[1, 3, 5, 7, 9, 11]])
    with torch.inference_mode():
        before = model.model(input_ids).logits.clone()
    out = tmp_path / "quantized"
    model.save(str(out))
    payload = json.loads((out / "config.json").read_text())
    q = payload["quantization_config"]
    assert q["method"] == "mixllm" and q["format"] == "mixllm"
    assert q["high_percent"] == 10.0
    assert q["layout_version"] == "mixllm-v1"
    reloaded = GPTQModel.load(str(out), dtypes=DtypeConfig(compute=torch.bfloat16), placement=PlacementConfig(device="cpu"))
    with torch.inference_mode():
        after = reloaded.model(input_ids).logits.clone()
    torch.testing.assert_close(before, after, rtol=0, atol=0)


def test_quantizer_guards_nonfinite_weights_and_handles_degenerate_groups():
    from gptqmodel.quantization.config import MixLLMConfig
    from gptqmodel.quantization.mixllm import MixLLM

    cfg = MixLLMConfig(bits=4, high_bits=8, group_size=128, high_percent=0, use_clip=False, offload=OffloadConfig(enabled=False))
    bad = nn.Linear(128, 2, bias=False)
    bad.weight.data[0, 0] = float("nan")
    with pytest.raises(ValueError, match="finite"):
        MixLLM(module=bad, qcfg=cfg, high_rows=[]).quantize()

    overflow = nn.Linear(128, 1, bias=False)
    overflow.weight.data[0, 0] = 1e20
    with pytest.raises(ValueError, match="FP16 scale"):
        MixLLM(module=overflow, qcfg=cfg, high_rows=[]).quantize()

    zero = nn.Linear(128, 1, bias=False)
    zero.weight.data.zero_()
    result, _, _ = MixLLM(module=zero, qcfg=cfg, high_rows=[]).quantize()
    assert result.w4_scales.dtype == torch.float16
    assert bool(torch.isfinite(result.w4_scales).all())
    assert bool((result.w4_scales > 0).all())
    assert result.w4_codes.max() == 0
    assert bool((result.quantized_weight == 0).all())

    one_sided = nn.Linear(128, 1, bias=False)
    one_sided.weight.data.copy_(torch.linspace(1.0, 10.0, 128).view(1, 128))
    result, _, _ = MixLLM(module=one_sided, qcfg=cfg, high_rows=[]).quantize()
    assert result.w4_zeros.item() == 0
    assert result.w4_codes.max() == 15 and result.w4_codes.min() == 2
    decoded = result.quantized_weight.to(torch.float64)
    assert bool(torch.isfinite(decoded).all())
    assert (decoded - one_sided.weight.double()).abs().max() < 0.34


def test_collector_salience_matches_independent_autograd():
    from gptqmodel.quantization.mixllm_selection import collect_mixllm_scores

    class ToyLM(nn.Module):
        def __init__(self):
            super().__init__()
            self.emb = nn.Embedding(7, 4)
            self.proj = nn.Linear(4, 3, bias=False)
            self.head = nn.Linear(3, 7, bias=True)

        def get_input_embeddings(self):
            return self.emb

        def forward(self, input_ids, use_cache=False):
            del use_cache
            h = self.proj(self.emb(input_ids))
            return SimpleNamespace(logits=self.head(h.cumsum(dim=1)))

    torch.manual_seed(3)
    model = ToyLM()
    delta = torch.full((3, 4), 0.05, dtype=torch.float64)
    ids = torch.tensor([[1, 2, 3, 4, 5]])
    scores = collect_mixllm_scores(
        model, {"proj": model.proj},
        [{"input_ids": ids}], device="cpu",
        low_delta_fn=lambda weight: delta,
    )
    # Independent oracle: one shifted cross-entropy backward pass.
    emb = model.emb(ids).detach().requires_grad_(True)
    logits = model.head(model.proj(emb).cumsum(dim=1))
    loss = F.cross_entropy(
        logits[:, :-1, :].reshape(-1, 7),
        ids[:, 1:].reshape(-1),
        reduction="mean",
    )
    (weight_grad,) = torch.autograd.grad(loss, model.proj.weight, retain_graph=True)
    u = (weight_grad.to(torch.float64) * delta).sum(dim=1)
    expected = (u + 0.5 * u.square()).abs().to(torch.float32)
    torch.testing.assert_close(scores["proj"], expected, rtol=1e-5, atol=1e-6)

    # The prefix sum lets the retained target 5 depend on the projection
    # at the position predicting the excluded target 4.
    scores_masked = collect_mixllm_scores(
        model, {"proj": model.proj},
        [{"input_ids": ids}], device="cpu",
        low_delta_fn=lambda weight: delta,
        exclude_token_ids=(4,),
    )
    emb = model.emb(ids).detach().requires_grad_(True)
    logits = model.head(model.proj(emb).cumsum(dim=1))
    keep = ids[0, 1:] != 4
    loss_masked = F.cross_entropy(
        logits[:, :-1, :][:, keep, :].reshape(-1, 7),
        ids[0, 1:][keep],
        reduction="mean",
    )
    (weight_grad_masked,) = torch.autograd.grad(loss_masked, model.proj.weight)
    u = (weight_grad_masked.to(torch.float64) * delta).sum(dim=1)
    expected_masked = (u + 0.5 * u.square()).abs().to(torch.float32)
    torch.testing.assert_close(scores_masked["proj"], expected_masked, rtol=1e-5, atol=1e-6)
    assert not torch.allclose(expected_masked, expected)


def test_collector_rejects_unobserved_projection():
    from gptqmodel.quantization.mixllm_selection import (
        MixLLMGradientError,
        collect_mixllm_scores,
    )

    class ToyLM(nn.Module):
        def __init__(self):
            super().__init__()
            self.emb = nn.Embedding(7, 4)
            self.proj = nn.Linear(4, 3, bias=False)
            self.head = nn.Linear(3, 7, bias=True)

        def get_input_embeddings(self):
            return self.emb

        def forward(self, input_ids, use_cache=False):
            del use_cache
            return SimpleNamespace(logits=self.head(self.proj(self.emb(input_ids))))

    model = ToyLM()
    with pytest.raises(MixLLMGradientError, match="never observed"):
        collect_mixllm_scores(
            model,
            {"proj": model.proj, "unused": nn.Linear(4, 3, bias=False)},
            [{"input_ids": torch.tensor([[1, 2, 3, 4, 5]])}],
            device="cpu",
            low_delta_fn=lambda weight: torch.full_like(weight, 0.05),
        )


def test_linear_tiling_bias_dtype_lock_and_effective_weight():
    from gptqmodel.nn_modules.qlinear.mixllm import MixLLMLinear
    from gptqmodel.quantization.mixllm import MixLLM

    torch.manual_seed(11)
    linear = nn.Linear(256, 8, bias=True)
    cfg = MixLLMConfig(
        bits=4, high_bits=8, group_size=128, high_percent=0, use_clip=True,
        offload=OffloadConfig(enabled=False),
    )
    task = MixLLM(module=linear, qcfg=cfg, high_rows=[1, 4])
    result, _, _ = task.quantize()
    module = MixLLMLinear(
        bits=4, high_bits=8, in_features=256, out_features=8, bias=True,
        group_size=128, dtype=torch.float32,
    )
    module.pack(linear=linear, mixllm_result=result)
    state = module.state_dict()
    assert "weight" not in state
    assert set(state) == {
        "mixllm_w4_codes", "mixllm_w4_scales", "mixllm_w4_zeros",
        "mixllm_w8_codes", "mixllm_w8_scales",
        "mixllm_w4_indices", "mixllm_w8_indices", "bias",
    }
    assert torch.equal(module.dequantize_weight(), result.quantized_weight)
    x = torch.randn(6, 256)
    with torch.inference_mode():
        y = module(x)
        y_again = module(x)
    assert torch.equal(y, y_again)
    torch.testing.assert_close(y, F.linear(x, result.quantized_weight, linear.bias))
    x3 = torch.randn(2, 3, 256)
    with torch.inference_mode():
        y3 = module(x3)
    assert y3.shape == (2, 3, 8)
    torch.testing.assert_close(y3, F.linear(x3, result.quantized_weight, linear.bias))
    empty = module(torch.empty(0, 256))
    assert empty.shape == (0, 8) and empty.dtype == torch.float32
    # A packed module freezes its forward input dtype after the first call.
    with pytest.raises(RuntimeError):
        module(x.to(torch.float16))
    # Dequantized weights are returned only to callers, never retained.
    assert not any(
        tensor.numel() == 8 * 256 for tensor in module.state_dict().values()
    )


def test_codec_rejects_bad_indices_and_scales():
    from gptqmodel.quantization.mixllm_codec import validate_tensors

    low = torch.zeros((1, 128), dtype=torch.uint8)
    high = torch.zeros((1, 256), dtype=torch.int8)
    scales4 = torch.ones((1, 2), dtype=torch.float16)
    zeros4 = torch.zeros((1, 2), dtype=torch.uint8)
    scales8 = torch.ones((1, 2), dtype=torch.float16)
    indices4 = torch.tensor([0], dtype=torch.int32)
    indices8 = torch.tensor([1], dtype=torch.int32)
    validate_tensors(
        low, scales4, zeros4, high, scales8, indices4, indices8,
        in_features=256, out_features=2,
    )
    with pytest.raises(ValueError, match="permutation"):
        validate_tensors(
            low, scales4, zeros4, high, scales8, indices4, indices4,
            in_features=256, out_features=2,
        )
    with pytest.raises(ValueError, match="positive"):
        validate_tensors(
            low, scales4, zeros4, high, torch.zeros_like(scales8),
            indices4, indices8, in_features=256, out_features=2,
        )
    bad_high = high.clone()
    bad_high[0, 0] = -128
    with pytest.raises(ValueError, match="8-bit"):
        validate_tensors(
            low, scales4, zeros4, bad_high, scales8,
            indices4, indices8, in_features=256, out_features=2,
        )


def test_all_high_rows_and_empty_low_payload_round_trip():
    from gptqmodel.nn_modules.qlinear.mixllm import MixLLMLinear
    from gptqmodel.quantization.mixllm import MixLLM

    linear = nn.Linear(256, 3, bias=False)
    cfg = MixLLMConfig(
        bits=4, high_bits=8, group_size=128, high_percent=100,
        offload=OffloadConfig(enabled=False),
    )
    result, _, _ = MixLLM(module=linear, qcfg=cfg, high_rows=[0, 1, 2]).quantize()
    assert result.low_rows == 0 and result.high_rows == 3
    module = MixLLMLinear(
        bits=4, high_bits=8, in_features=256, out_features=3, bias=False,
        group_size=128, dtype=torch.float32,
    )
    assert module.mixllm_w4_codes.shape[0] == 3
    assert module.mixllm_w8_codes.shape[0] == 0
    module.pack(linear=linear, mixllm_result=result)
    assert module.mixllm_w4_codes.shape[0] == 0
    assert module.mixllm_w8_codes.shape[0] == 3
    x = torch.randn(2, 256)
    with torch.inference_mode():
        y = module(x)
    torch.testing.assert_close(
        y, F.linear(x, result.quantized_weight), rtol=1e-5, atol=1e-5
    )


def test_pack_validates_result_metadata():
    from gptqmodel.nn_modules.qlinear.mixllm import MixLLMLinear
    from gptqmodel.quantization.mixllm import MixLLM

    linear = nn.Linear(256, 3, bias=False)
    cfg = MixLLMConfig(
        bits=4, high_bits=8, group_size=128, high_percent=0,
        offload=OffloadConfig(enabled=False),
    )
    result, _, _ = MixLLM(module=linear, qcfg=cfg, high_rows=[1]).quantize()
    module = MixLLMLinear(
        bits=4, high_bits=8, in_features=256, out_features=3, bias=False,
        group_size=128, dtype=torch.float32,
    )
    wrong_group = copy.copy(result)
    wrong_group.group_size = 64
    with pytest.raises(ValueError, match="group_size"):
        module.pack(linear=linear, mixllm_result=wrong_group)
    wrong_layout = copy.copy(result)
    wrong_layout.layout_version = "other"
    with pytest.raises(ValueError, match="layout_version"):
        module.pack(linear=linear, mixllm_result=wrong_layout)
    wrong_width = copy.copy(result)
    wrong_width.high_bits = 4
    with pytest.raises(ValueError, match="bit widths"):
        module.pack(linear=linear, mixllm_result=wrong_width)
    wrong_shape = copy.copy(result)
    wrong_shape.w4_codes = wrong_shape.w4_codes[:, :2]
    with pytest.raises(ValueError, match="source code shape"):
        module.pack(linear=linear, mixllm_result=wrong_shape)


def test_mixllm_rejects_nonfinite_replay_weight_and_bias():
    from gptqmodel.nn_modules.qlinear.mixllm import MixLLMLinear
    from gptqmodel.quantization.mixllm import MixLLM

    linear = nn.Linear(128, 1, dtype=torch.float16)
    with torch.no_grad():
        linear.weight.fill_(torch.finfo(torch.float16).max)
    with pytest.raises(ValueError, match="replay weight"):
        MixLLM(linear, MixLLMConfig(), high_rows=[0]).quantize()

    with torch.no_grad():
        linear.weight.fill_(0.25)
    result, _, _ = MixLLM(linear, MixLLMConfig(), high_rows=[0]).quantize()
    module = MixLLMLinear(bits=4, in_features=128, out_features=1, bias=True)
    module.pack(linear=linear, mixllm_result=result)
    before = {name: tensor.clone() for name, tensor in module.state_dict().items()}
    with torch.no_grad():
        linear.bias.fill_(float("inf"))
    with pytest.raises(ValueError, match="source bias must be finite"):
        module.pack(linear=linear, mixllm_result=result)
    for name, tensor in module.state_dict().items():
        torch.testing.assert_close(tensor, before[name], rtol=0, atol=0)


def test_collector_combines_shared_projection_calls_before_scoring():
    from gptqmodel.quantization.mixllm_selection import collect_mixllm_scores

    class ToyLM(nn.Module):
        def __init__(self):
            super().__init__()
            self.emb = nn.Embedding(4, 2)
            self.proj = nn.Linear(2, 4, bias=False)

        def get_input_embeddings(self):
            return self.emb

        def forward(self, input_ids, use_cache=False):
            hidden = self.emb(input_ids)
            return SimpleNamespace(logits=self.proj(hidden) - self.proj(hidden))

    model = ToyLM()
    with torch.no_grad():
        model.emb.weight.fill_(1.0)
    model.proj.weight.grad = torch.ones_like(model.proj.weight)
    scores = collect_mixllm_scores(
        model, {"proj": model.proj}, [{"input_ids": [[1, 2, 2]]}],
        device="cpu", low_delta_fn=torch.ones_like,
    )
    assert torch.count_nonzero(scores["proj"]) == 0
    torch.testing.assert_close(model.proj.weight.grad, torch.ones_like(model.proj.weight))


@pytest.mark.parametrize("tile_values", [128, 1 << 20])
def test_mixllm_forward_saves_no_decoded_weights(tile_values):
    from gptqmodel.nn_modules.qlinear.mixllm import MixLLMLinear
    from gptqmodel.quantization.mixllm import MixLLM

    linear = nn.Linear(128, 3)
    result, _, _ = MixLLM(linear, MixLLMConfig(), high_rows=[1]).quantize()
    module = MixLLMLinear(bits=4, in_features=128, out_features=3, bias=True)
    module.pack(linear=linear, mixllm_result=result)
    module.DECODE_TILE_VALUES = tile_values
    saved = []

    def record(tensor):
        saved.append(tensor)
        return tensor

    x = torch.ones(2, 128, requires_grad=True)
    with torch.autograd.graph.saved_tensors_hooks(record, lambda tensor: tensor):
        output = module(x)
    assert not saved
    assert not output.requires_grad
