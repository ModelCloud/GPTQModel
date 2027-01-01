# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0

"""Configuration and integration contracts for TesseraQ."""

import weakref
from types import SimpleNamespace

import pytest
import torch

from gptqmodel import OffloadConfig
from gptqmodel.looper import tesseraq_processor
from gptqmodel.looper.gptq_checkpoint import validate_checkpoint_support
from gptqmodel.looper.input_cache import CapturedAttnMasks, InputCache
from gptqmodel.looper.module_looper import _restrict_quant_devices_for_method
from gptqmodel.looper.named_module import NamedModule
from gptqmodel.looper.tesseraq_processor import TesseraQProcessor, _TesseraQLinear
from gptqmodel.quantization.config import (
    FORMAT,
    METHOD,
    TESSERAQ_DEFAULT_THRESHOLDS,
    QuantizeConfig,
    TesseraQConfig,
)
from gptqmodel.quantization.tesseraq import build_grid, finalize, initialize_state


def test_tesseraq_config_defaults_and_round_trip():
    cfg = TesseraQConfig()

    assert cfg.method is METHOD.TESSERAQ
    assert cfg.method == METHOD.TESSERAQ
    assert cfg.export_quant_method() is METHOD.GPTQ
    assert cfg.format is FORMAT.GPTQ
    assert cfg.bits == 4
    assert cfg.group_size == 128
    assert cfg.sym is False
    assert cfg.desc_act is False
    assert cfg.rounds == len(TESSERAQ_DEFAULT_THRESHOLDS) == 20
    assert tuple(cfg.thresholds) == TESSERAQ_DEFAULT_THRESHOLDS
    assert cfg.iterations == 250
    assert cfg.batch_size == 4
    assert cfg.learning_rate == pytest.approx(1e-3)
    assert cfg.scale_learning_rate == pytest.approx(1e-3)
    assert cfg.scale_weight_decay == pytest.approx(1e-4)
    assert cfg.optimize_scale is True
    assert cfg.seed == 42
    assert cfg.rounding_activation == "rectified"
    assert cfg.harden_direction == "high_score"
    assert cfg.quant_out is True
    assert cfg.scale_floor == pytest.approx(1e-5)

    payload = cfg.to_dict()
    assert payload["quant_method"] == "gptq"
    assert payload["method"] == "tesseraq"
    assert payload["format"] == "gptq"
    meta = payload["meta"]
    assert meta["rounds"] == 20
    assert meta["thresholds"] == list(TESSERAQ_DEFAULT_THRESHOLDS)
    assert meta["iterations"] == 250
    assert meta["rounding_activation"] == "rectified"
    assert meta["harden_direction"] == "high_score"
    assert meta["quant_out"] is True

    restored = QuantizeConfig.from_quant_config(payload)
    assert isinstance(restored, TesseraQConfig)
    assert restored.method is METHOD.TESSERAQ
    assert restored.bits == 4
    assert restored.group_size == 128
    assert tuple(restored.thresholds) == TESSERAQ_DEFAULT_THRESHOLDS
    assert restored.rounding_activation == "rectified"


def test_tesseraq_config_dispatch_by_method_and_format():
    from_method = QuantizeConfig(method=METHOD.TESSERAQ)
    assert isinstance(from_method, TesseraQConfig)

    from_json = QuantizeConfig.from_quant_config({"method": "tesseraq", "bits": 2})
    assert isinstance(from_json, TesseraQConfig)
    assert from_json.bits == 2


@pytest.mark.parametrize("bits", [2, 3, 4])
def test_tesseraq_config_supported_bits(bits):
    assert TesseraQConfig(bits=bits).bits == bits


@pytest.mark.parametrize("bits", [1, 5, 6, 7, 8])
def test_tesseraq_config_rejects_unsupported_bits(bits):
    with pytest.raises(ValueError):
        TesseraQConfig(bits=bits)


@pytest.mark.parametrize(
    ("kwargs", "message"),
    [
        ({"sym": True}, "sym=False"),
        ({"desc_act": True}, "desc_act"),
        ({"static_groups": True}, "static_groups"),
        ({"act_group_aware": True}, "act_group_aware"),
        ({"mock_quantization": True}, "mock_quantization"),
        ({"activation": {"mode": "w4afp8"}}, "activation"),
        ({"preprocessors": [object()]}, "preprocessors"),
        ({"offload": OffloadConfig(enabled=True)}, "offload_to_disk"),
        ({"lm_head": True}, "lm_head"),
        ({"damp_percent": 0.01}, "damp_percent"),
        ({"damp_auto_increment": 0.01}, "damp_auto_increment"),
        ({"mse": 0.1}, "MSE"),
        ({"format": FORMAT.MARLIN}, "unsupported export"),
    ],
)
def test_tesseraq_config_rejects_unsupported_options(kwargs, message):
    with pytest.raises(ValueError, match=message):
        TesseraQConfig(**kwargs)


def test_tesseraq_config_rejects_fallback_and_gptaq_style_extensions():
    from gptqmodel.quantization.config import Fallback, GPTAQConfig

    with pytest.raises(ValueError, match="fallback"):
        TesseraQConfig(fallback=Fallback(strategy="rtn", threshold="5%"))
    with pytest.raises(ValueError, match="gptaq"):
        TesseraQConfig(gptaq=GPTAQConfig())
    with pytest.raises(ValueError, match="rotation"):
        TesseraQConfig(rotation="random")


def test_tesseraq_config_validates_schedule_and_numerics():
    with pytest.raises(ValueError, match="thresholds"):
        TesseraQConfig(rounds=2, thresholds=(0.8,))
    with pytest.raises(ValueError, match="non-increasing"):
        TesseraQConfig(rounds=2, thresholds=(0.5, 0.6))
    with pytest.raises(ValueError, match=r"in \(0, 1\)"):
        TesseraQConfig(rounds=2, thresholds=(0.8, 0.0))
    with pytest.raises(ValueError, match=r"in \(0, 1\)"):
        TesseraQConfig(rounds=2, thresholds=(0.8, 1.0))
    with pytest.raises(ValueError, match="finite"):
        TesseraQConfig(rounds=2, thresholds=(0.8, float("nan")))
    with pytest.raises(ValueError, match="iterations"):
        TesseraQConfig(iterations=0)
    with pytest.raises(ValueError, match="rounding_activation"):
        TesseraQConfig(rounding_activation="tanh")
    with pytest.raises(ValueError, match="harden_direction"):
        TesseraQConfig(harden_direction="mid")


def test_tesseraq_config_dynamic_only_allows_bits():
    cfg = TesseraQConfig(
        dynamic={"model.layers.0.self_attn.q_proj": {"bits": 3}},
    )
    assert cfg.dynamic["model.layers.0.self_attn.q_proj"]["bits"] == 3

    with pytest.raises(ValueError, match="may only set"):
        TesseraQConfig(
            dynamic={"model.layers.0.self_attn.q_proj": {"bits": 3, "group_size": 32}}
        )


def test_tesseraq_token_errors_accept_inference_mode_keep_mask():
    with torch.inference_mode():
        keep_mask = torch.tensor([[True, False, True], [False, True, False]])
    target = torch.tensor(
        [[[0.0, 0.0], [9.0, 9.0], [0.0, 0.0]], [[9.0, 9.0], [0.0, 0.0], [9.0, 9.0]]]
    )
    produced = torch.zeros_like(target, requires_grad=True)
    errors = TesseraQProcessor._token_squared_errors(produced, target, keep_mask)
    assert errors.numel() == 3
    loss = errors.mean()
    loss.backward()
    assert produced.grad is not None
    # Only the three kept tokens contribute, and each has zero squared error.
    assert torch.count_nonzero(produced.grad) == 0
    assert loss.item() == 0.0


def test_tesseraq_padding_does_not_poison_gradients():
    with torch.inference_mode():
        keep_mask = torch.tensor([[True, False]])
    target = torch.tensor([[[1.0], [float("nan")]]])
    produced = torch.tensor([[[3.0], [0.0]]], requires_grad=True)
    loss = TesseraQProcessor._token_squared_errors(produced, target, keep_mask).mean()
    assert loss.item() == 4.0
    loss.backward()
    torch.testing.assert_close(produced.grad, torch.tensor([[[4.0], [0.0]]]))


def test_tesseraq_processor_capabilities():
    assert TesseraQProcessor.name() == "tesseraq"
    assert TesseraQProcessor.method is METHOD.TESSERAQ
    assert TesseraQProcessor.format is FORMAT.GPTQ
    assert TesseraQProcessor.lifecycle.forward.required is True
    assert TesseraQProcessor.lifecycle.forward.replay_after_process is True
    assert TesseraQProcessor.lifecycle.forward.subset_early_stop is True
    assert TesseraQProcessor.lifecycle.calibration.value == "not_required"
    assert TesseraQProcessor.lifecycle.checkpointing.value == "unsupported"
    assert TesseraQProcessor.offloads_finalized_modules is False
    assert TesseraQProcessor.checkpoint_subset_boundaries is False

    processor = TesseraQProcessor.__new__(TesseraQProcessor)
    assert processor.uses_grouped_optimization() is True
    assert processor.needs_pristine_layer_clone() is True
    assert processor.capture_layer_forward_context_during_subset() is False


def test_tesseraq_rejects_checkpoint_resume():
    model = SimpleNamespace(quantize_config=TesseraQConfig())
    with pytest.raises(NotImplementedError, match="block reconstruction state"):
        validate_checkpoint_support(model)


def test_tesseraq_restricts_quantization_to_one_device():
    devices = [torch.device("cuda:0"), torch.device("cuda:1")]
    assert _restrict_quant_devices_for_method(METHOD.TESSERAQ, devices) == [
        torch.device("cuda:0")
    ]
    assert _restrict_quant_devices_for_method(METHOD.PARO, devices) == [
        torch.device("cuda:0")
    ]
    assert _restrict_quant_devices_for_method(METHOD.GPTQ, devices) == devices


def test_tesseraq_replay_kwargs_are_usable_by_autograd():
    block = torch.nn.Identity()

    def forward(hidden, position_embeddings, attention_mask, **kwargs):
        cos, sin = position_embeddings
        return (hidden * cos + sin).masked_fill(attention_mask, 0)

    with torch.inference_mode():
        rotary = (torch.tensor([2.0, 3.0]), torch.tensor([0.5, 0.5]))
        mask = torch.tensor([False, True])
    block.forward = forward
    kwargs = TesseraQProcessor._replay_kwargs(
        block=block,
        captured={"position_embeddings": rotary},
        attention_mask=mask,
        position_ids=None,
        device=torch.device("cpu"),
    )
    hidden = torch.ones(2, requires_grad=True)
    block(hidden, **kwargs).sum().backward()
    torch.testing.assert_close(hidden.grad, torch.tensor([2.0, 0.0]))


def test_tesseraq_clean_replay_across_skipped_layer_and_branch(monkeypatch):
    processor = TesseraQProcessor(tokenizer=None, qcfg=TesseraQConfig(), calibration=None)
    clean_start = [[torch.tensor([1.0])]]
    skipped_output = [[torch.tensor([2.0])]]
    clean_target = [[torch.tensor([3.0])]]
    noisy = [[torch.tensor([9.0])]]
    processor.receive_input_cache(InputCache(clean_start, [{}], [None], [None]))
    pristine = torch.nn.Identity()
    selected = []
    monkeypatch.setattr(processor, "_optimize_layer", lambda **kwargs: selected.append(kwargs["clean_inputs"]))

    def train(layer_index, layer_inputs, targets):
        processor.receive_pristine_layer_module(layer_index=layer_index, layer_module=pristine)
        processor.receive_clean_layer_inputs(layer_index=layer_index, layer_inputs=targets)
        processor.receive_layer_forward_context(
            layer_index=layer_index,
            layer_inputs=layer_inputs,
            layer_input_kwargs=[{}],
            layer_outputs=targets,
        )

    assert processor.clean_group_layer_inputs(layer_index=0, layer_inputs=noisy) is clean_start
    train(0, noisy, clean_target)
    # A fully excluded block replays clean outputs but has no optimization context.
    assert processor.clean_group_layer_inputs(layer_index=1, layer_inputs=noisy) is clean_target
    processor.receive_clean_layer_inputs(layer_index=1, layer_inputs=skipped_output)
    assert processor.clean_group_layer_inputs(layer_index=2, layer_inputs=noisy) is skipped_output
    train(2, noisy, clean_target)
    # A new branch uses its captured inputs directly, even with consecutive indices.
    train(3, noisy, clean_target)

    assert len(selected) == 3
    assert selected[0] is clean_start
    assert selected[1] is skipped_output
    assert selected[2] is noisy


@pytest.mark.parametrize("value", [65472.0, 65504.0])
def test_tesseraq_process_checks_replay_dtype_before_installing_weights(monkeypatch, value):
    linear = torch.nn.Linear(2, 1, bias=False, dtype=torch.float16)
    with torch.no_grad():
        linear.weight.fill_(value)
    module = NamedModule(linear, "proj", "layers.0.proj", 0)
    source = linear.weight.detach().float()
    grid = build_grid(source, bits=2, group_size=2)
    result = finalize(source, grid, initialize_state(source, grid), use_scale_factor=False)
    processor = TesseraQProcessor(tokenizer=None, qcfg=TesseraQConfig(), calibration=None)
    processor.preprocess(module)
    processor._layer_results[module.full_name] = result
    monkeypatch.setattr(processor, "draw_progress", lambda *args: None)
    monkeypatch.setattr(processor, "record_stat_row", lambda *args, **kwargs: None)

    if value == 65504.0:
        assert torch.isfinite(result.dequantized).all()
        assert torch.isinf(result.dequantized.half()).all()
        with pytest.raises(ValueError, match="layers.0.proj.*replay.*torch.float16"):
            processor.process(module)
        assert "pack_codes" not in module.state
        torch.testing.assert_close(linear.weight, torch.full_like(linear.weight, value))
    else:
        processor.process(module)
        assert linear.weight.dtype == torch.float16
        torch.testing.assert_close(linear.weight, result.dequantized.half())
        assert module.state["pack_codes"] is result.codes
        assert module.name not in processor.tasks


def test_tesseraq_pruning_releases_uncovered_block_result():
    processor = TesseraQProcessor(tokenizer=None, qcfg=TesseraQConfig(), calibration=None)
    module = NamedModule(torch.nn.Linear(4, 2), "proj", "layers.0.proj", 0)
    processor.preprocess(module)
    source = module.weight.detach()
    grid = build_grid(source, bits=4, group_size=4)
    processor._layer_results[module.full_name] = finalize(source, grid, initialize_state(source, grid))

    processor.prune_uncovered_module(module)

    assert module.name not in processor.tasks
    assert module.full_name not in processor._layer_results


def test_tesseraq_train_skips_optimizer_step_for_unrouted_batch():
    class ConditionalBlock(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.proj = torch.nn.Linear(4, 1, bias=False)
            with torch.no_grad():
                self.proj.weight.copy_(torch.tensor([[-1.0, 0.2, 0.7, 0.9]]))

        def forward(self, x, apply_projection):
            return self.proj(x) if apply_projection else x[..., :1]

    processor = TesseraQProcessor(
        tokenizer=None,
        qcfg=TesseraQConfig(rounds=1, thresholds=(0.8,), iterations=2, batch_size=1, seed=42),
        calibration=None,
    )
    block = ConditionalBlock()
    module = NamedModule(block.proj, "proj", "layers.0.proj", 0)
    processor.preprocess(module)
    x = torch.tensor([[[1.0, 2.0, -1.0, 0.5]]])
    layer_inputs = [[x], [x]]
    layer_kwargs = [{"apply_projection": False}, {"apply_projection": True}]
    with torch.inference_mode():
        targets = [[block(*batch, **kwargs)] for batch, kwargs in zip(layer_inputs, layer_kwargs, strict=True)]
    processor.receive_pristine_layer_module(layer_index=0, layer_module=block)

    processor.receive_layer_forward_context(
        layer_index=0,
        layer_inputs=layer_inputs,
        layer_input_kwargs=layer_kwargs,
        layer_outputs=targets,
    )

    result = processor._layer_results[module.full_name]
    assert result.loss_after > 0
    assert result.codes.shape == block.proj.weight.shape


AUTOCAST_DEVICES = [
    "cpu",
    pytest.param(
        "cuda",
        marks=pytest.mark.skipif(
            not (torch.cuda.is_available() and torch.cuda.is_bf16_supported()),
            reason="accelerator BF16 autocast is unavailable",
        ),
    ),
]


@pytest.mark.parametrize("device", AUTOCAST_DEVICES)
@pytest.mark.parametrize("fixed", [False, True])
def test_tesseraq_linear_forward_ignores_ambient_autocast(device, fixed):
    torch.manual_seed(11)
    linear = torch.nn.Linear(8, 4, device=device, dtype=torch.float32)
    x = torch.randn(2, 8, device=device, dtype=torch.float32)
    grid = build_grid(linear.weight.detach(), bits=4, group_size=8)
    state = initialize_state(linear.weight.detach(), grid)
    layer = _TesseraQLinear(
        linear, grid, state, activation="rectified", use_scale_factor=True
    )
    layer.use_fixed_weight = fixed
    device_type = torch.device(device).type

    with torch.no_grad():
        reference = layer(x)
        with torch.autocast(device_type=device_type, dtype=torch.bfloat16):
            assert torch.is_autocast_enabled(device_type)
            actual = layer(x)

    assert reference.dtype == torch.float32
    assert actual.dtype == torch.float32
    torch.testing.assert_close(actual, reference, rtol=0, atol=0)


@pytest.mark.parametrize("device", AUTOCAST_DEVICES)
def test_tesseraq_block_training_ignores_ambient_autocast(device):
    class Block(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.proj = torch.nn.Linear(4, 1, bias=False, device=device)
            with torch.no_grad():
                self.proj.weight.copy_(torch.tensor([[-1.0, 0.2, 0.7, 0.9]], device=device))
            self.register_buffer(
                "mix",
                torch.tensor([[0.5], [-0.25], [0.75], [0.125]], device=device),
            )

        def forward(self, x):
            # The block's own matmul is outside _TesseraQLinear, so guarding
            # only the fake-quant linear would leave it running under autocast.
            return self.proj(x) + torch.matmul(x, self.mix)

    x = torch.tensor([[[1.0, 2.0, -1.0, 0.5]]], device=device)

    def run_train(autocast: bool):
        block = Block()
        module = NamedModule(block.proj, "proj", "layers.0.proj", 0)
        processor = TesseraQProcessor(
            tokenizer=None,
            qcfg=TesseraQConfig(
                rounds=1,
                thresholds=(0.8,),
                iterations=2,
                batch_size=1,
                seed=42,
            ),
            calibration=None,
        )
        processor.preprocess(module)
        layer_inputs = [[x], [x]]
        with torch.inference_mode():
            targets = [[block(x)], [block(x)]]
        processor.receive_pristine_layer_module(layer_index=0, layer_module=block)
        device_type = torch.device(device).type
        if autocast:
            with torch.autocast(device_type=device_type, dtype=torch.bfloat16):
                assert torch.is_autocast_enabled(device_type)
                processor.receive_layer_forward_context(
                    layer_index=0,
                    layer_inputs=layer_inputs,
                    layer_input_kwargs=[{}, {}],
                    layer_outputs=targets,
                )
        else:
            processor.receive_layer_forward_context(
                layer_index=0,
                layer_inputs=layer_inputs,
                layer_input_kwargs=[{}, {}],
                layer_outputs=targets,
            )
        return processor._layer_results[module.full_name]

    reference = run_train(autocast=False)
    actual = run_train(autocast=True)

    for name in ("codes", "scales", "zeros", "g_idx", "dequantized"):
        torch.testing.assert_close(
            getattr(actual, name), getattr(reference, name), rtol=0, atol=0
        )
    assert actual.loss_after == reference.loss_after


def _run_tesseraq_block(block, modules, clean_inputs, noisy_inputs, qcfg, attention_masks=None):
    processor = TesseraQProcessor(tokenizer=None, qcfg=qcfg, calibration=None)
    for name, submodule in modules:
        named = NamedModule(submodule, name, f"layers.0.{name}", 0)
        processor.preprocess(named)
    processor.receive_pristine_layer_module(layer_index=0, layer_module=block)
    processor.receive_input_cache(
        InputCache(
            clean_inputs,
            [{} for _ in clean_inputs],
            [None for _ in clean_inputs],
            [None for _ in clean_inputs],
        )
    )
    assert (
        processor.clean_group_layer_inputs(layer_index=0, layer_inputs=noisy_inputs)
        is clean_inputs
    )
    with torch.inference_mode():
        targets = [[block(*batch)] for batch in clean_inputs]
    processor.receive_layer_forward_context(
        layer_index=0,
        layer_inputs=noisy_inputs,
        layer_input_kwargs=[{} for _ in noisy_inputs],
        layer_outputs=targets,
        layer_module=block,
        attention_masks=attention_masks,
    )
    return processor, targets


def test_tesseraq_diagnostics_report_full_block_losses(monkeypatch):
    class TwoProjectionBlock(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.proj1 = torch.nn.Linear(4, 4, bias=False)
            self.proj2 = torch.nn.Linear(4, 2, bias=False)
            with torch.no_grad():
                self.proj1.weight.copy_(
                    torch.tensor(
                        [
                            [-1.0, 0.4, 1.3, 2.0],
                            [2.0, -1.0, 0.4, 1.3],
                            [0.4, 1.3, -1.0, 2.0],
                            [1.3, -1.0, 2.0, 0.4],
                        ]
                    )
                )
                self.proj2.weight.copy_(
                    torch.tensor(
                        [
                            [-1.0, 0.4, 1.1, 2.0],
                            [1.3, -1.0, 2.0, 0.4],
                        ]
                    )
                )

        def forward(self, hidden):
            return self.proj2(self.proj1(hidden))

    block = TwoProjectionBlock()
    noisy_inputs = [
        [torch.tensor([[[0.5, -1.0, 1.5, 0.25], [-20.0, 0.0, 0.0, 0.0]]])],
        [torch.tensor([[[-0.75, 0.2, 0.9, -1.1], [1.2, 0.3, -0.4, 0.8]]])],
        [torch.tensor([[[-0.2, 1.7, 0.1, -0.9]]])],
    ]
    clean_inputs = [[torch.zeros_like(batch[0])] for batch in noisy_inputs]
    masks = CapturedAttnMasks()
    with torch.inference_mode():
        for keep in ([[True, False]], [[True, True]], [[False]]):
            masks.capture(None, torch.tensor(keep))

    previous_tensors = []
    previous_dequantized = []

    def track_finalize(*args, **kwargs):
        # Finalization scratch for one projection must be reclaimable before
        # the next projection is finalized.
        alive = [name for name, ref in previous_tensors if ref() is not None]
        assert not alive, f"previous finalization tensors still alive: {alive}"
        if previous_dequantized:
            # The finalized FP32 reconstruction is adopted as the replay
            # weight instead of being copied into the old source buffer.
            assert previous_dequantized[0]() is not None
        result = finalize(*args, **kwargs)
        # ``dequantized`` is adopted as the replay weight for the block's
        # final evaluation; the remaining export payload is offloaded and
        # released before the next projection.
        previous_dequantized[:] = [weakref.ref(result.dequantized)]
        previous_tensors[:] = [
            ("codes", weakref.ref(result.codes)),
            ("scales", weakref.ref(result.scales)),
            ("zeros", weakref.ref(result.zeros)),
        ]
        return result

    monkeypatch.setattr(tesseraq_processor, "finalize", track_finalize)
    qcfg = TesseraQConfig(
        bits=2,
        group_size=4,
        rounds=1,
        thresholds=(0.5,),
        iterations=3,
        batch_size=2,
        learning_rate=1e-3,
        optimize_scale=False,
        seed=11,
    )
    processor, targets = _run_tesseraq_block(
        block,
        [("proj1", block.proj1), ("proj2", block.proj2)],
        clean_inputs,
        noisy_inputs,
        qcfg,
        attention_masks=masks,
    )
    result1 = processor._layer_results["layers.0.proj1"]
    result2 = processor._layer_results["layers.0.proj2"]

    with torch.inference_mode():
        before_losses = []
        after_losses = []
        for index, (batch, target_batch) in enumerate(zip(noisy_inputs, targets, strict=True)):
            keep = masks.keep_for_batch(masks, index)
            expected = target_batch[0][keep].double()
            before = block(batch[0])[keep].double()
            # Decode the stored affine grid independently of the reconstructed
            # weight that the processor itself replays.
            hidden = batch[0][keep].double()
            for result in (result1, result2):
                groups = result.g_idx.long()
                weight = (result.codes.double() - result.zeros[:, groups]) * result.scales[:, groups].double()
                hidden = hidden @ weight.T
            before_losses.append((before - expected).square().sum(dim=-1))
            after_losses.append((hidden - expected).square().sum(dim=-1))
        assert [loss.numel() for loss in before_losses] == [1, 2, 0]
        expected_before = torch.cat(before_losses).mean().item()
        expected_after = torch.cat(after_losses).mean().item()

    assert expected_before > 0.0
    assert result1.loss_before == pytest.approx(expected_before, rel=1e-5, abs=1e-7)
    assert result1.loss_after == pytest.approx(expected_after, rel=1e-5, abs=1e-7)
    assert result2.loss_before == pytest.approx(result1.loss_before, rel=0, abs=1e-7)
    assert result2.loss_after == pytest.approx(result1.loss_after, rel=0, abs=1e-7)


def test_tesseraq_loss_after_uses_full_calibration_set_for_fixed_weights():
    class ProjectionBlock(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.proj = torch.nn.Linear(4, 1, bias=False)
            with torch.no_grad():
                self.proj.weight.copy_(torch.tensor([[-1.0, 0.3, 1.1, 2.0]]))

        def forward(self, hidden):
            return self.proj(hidden)

    seeds = (1, 2)
    selected = [torch.randperm(4, generator=torch.Generator().manual_seed(seed))[0].item() for seed in seeds]
    assert selected[0] != selected[1]
    clean_inputs = [
        [torch.tensor([[[value, 0.0, 0.0, 0.0]]])]
        for value in (1.0, 2.0, 3.0, 4.0)
    ]
    # The distinct training batches have different losses but zero weight
    # gradients. Other batches exercise the final weight during evaluation.
    noisy_inputs = [
        [torch.zeros_like(batch[0]) if index in selected else -batch[0]]
        for index, batch in enumerate(clean_inputs)
    ]

    def run(seed):
        block = ProjectionBlock()
        qcfg = TesseraQConfig(
            bits=2,
            group_size=4,
            rounds=1,
            thresholds=(0.5,),
            iterations=1,
            batch_size=1,
            learning_rate=1e-3,
            optimize_scale=False,
            seed=seed,
        )
        processor, targets = _run_tesseraq_block(
            block, [("proj", block.proj)], clean_inputs, noisy_inputs, qcfg
        )
        return processor._layer_results["layers.0.proj"], targets

    first, targets = run(seeds[0])
    second, _ = run(seeds[1])
    torch.testing.assert_close(first.codes, second.codes, rtol=0, atol=0)
    torch.testing.assert_close(first.scales, second.scales, rtol=0, atol=0)

    with torch.inference_mode():
        batch_losses = []
        for batch, target in zip(noisy_inputs, targets, strict=True):
            produced = torch.nn.functional.linear(batch[0], first.dequantized)
            batch_losses.append((produced - target[0]).square().sum().item())
    assert batch_losses[selected[0]] != batch_losses[selected[1]]
    assert first.loss_before == pytest.approx(second.loss_before, rel=0, abs=1e-7)
    assert first.loss_after == pytest.approx(second.loss_after, rel=0, abs=1e-7)
    assert first.loss_after == pytest.approx(sum(batch_losses) / len(batch_losses))
