# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0

"""One owner for GPTQ-family grid preparation and the replay-to-pack handoff.

The GPTAQ/FOEM follow-ups (#5766, #5872) fixed two ordering bugs that the
subclasses kept re-implementing: dead-column neutralization ran after a grid
fit, and the exact packing source was discovered through an optional
attribute. These tests pin the two shared boundaries:

* ``GPTQ.prepare_block_grid`` neutralizes the weight, Hessian and the
  method-specific correction matrix before the applicable grid is fitted.
* ``GPTQ.finalize_replay_pack`` returns the source-dtype replay tensor and an
  explicit pack source; ``GPTQ.take_replay_pack`` is required, so a solver
  that bypasses the boundary fails before the processor writes anything.
"""

# GPU=-1

from types import SimpleNamespace

import pytest
import torch
from torch import nn

from gptqmodel.looper import gptq_processor
from gptqmodel.looper.gptq_processor import GPTQProcessor
from gptqmodel.looper.loop_processor import ForwardConfig
from gptqmodel.looper.named_module import NamedModule
from gptqmodel.looper.native_processor import NATIVE_INPUTS_STATE_KEY
from gptqmodel.nn_modules.qlinear.torch import TorchLinear
from gptqmodel.quantization.config import (
    CalibrationConfig,
    FOEMConfig,
    GPTAQConfig,
    QuantizeConfig,
)
from gptqmodel.quantization.foem import FOEM
from gptqmodel.quantization.gptaq import GPTAQ
from gptqmodel.quantization.gptq import GPTQ


ROWS = 16
COLUMNS = 32
DEAD = 5
GROUP = 8
BITS = 8


def _weight(dead_value: float) -> torch.Tensor:
    generator = torch.Generator().manual_seed(5960)
    weight = torch.randn(ROWS, COLUMNS, generator=generator) * 0.05
    weight[:, DEAD] = dead_value
    return weight


def _inputs() -> torch.Tensor:
    """Column ``DEAD`` is never activated, so its Hessian diagonal is zero."""

    generator = torch.Generator().manual_seed(59)
    x = torch.randn(12, COLUMNS, generator=generator)
    x[:, DEAD] = 0.0
    return x


def _qcfg(kind: str, *, group_size: int, sym: bool, corrections: bool) -> QuantizeConfig:
    variant = {}
    if kind == "gptaq":
        variant["gptaq"] = GPTAQConfig(alpha=0.5 if corrections else 0.0)
    elif kind == "foem":
        variant["foem"] = FOEMConfig(
            alpha=0.5 if corrections else 0.0,
            beta=0.5 if corrections else 0.0,
        )
    return QuantizeConfig(
        bits=BITS,
        group_size=group_size,
        sym=sym,
        desc_act=False,
        act_group_aware=False,
        damp_percent=0.01,
        offload_to_disk=False,
        pack_impl="block",
        **variant,
    )


def _named(weight: torch.Tensor, *, routed: bool = False) -> NamedModule:
    model = nn.Module()
    model.linear = nn.Linear(COLUMNS, ROWS, bias=False)
    with torch.no_grad():
        model.linear.weight.copy_(weight)
    named = NamedModule(model.linear, name="linear", full_name="linear", layer_index=0)
    named.module.target_device = torch.device("cpu")
    if routed:
        named.state["is_routed_expert"] = True
    return named


def _task_class(kind: str):
    return {"gptq": GPTQ, "gptaq": GPTAQ, "foem": FOEM}[kind]


def _run_task(
    kind: str,
    weight: torch.Tensor,
    *,
    group_size: int = -1,
    sym: bool = False,
    corrections: bool = True,
    routed: bool = False,
):
    """Quantize one tiny projection through the real solver entry point."""

    x = _inputs()
    named = _named(weight, routed=routed)
    if kind == "gptaq" or (kind == "foem" and corrections):
        # GPTAQ pairs the quantized pass with the full-precision input. A
        # different native input makes ``dXXT`` nonzero.
        native = x.clone()
        native[:, 0] += 0.25
        named.state[NATIVE_INPUTS_STATE_KEY] = [native]
    qcfg = _qcfg(kind, group_size=group_size, sym=sym, corrections=corrections)
    task = _task_class(kind)(named, qcfg=qcfg)
    task.quantizer.configure(perchannel=True)
    task.expected_nsamples = None
    task.add_batch(x, None)
    result = task.quantize(blocksize=8)
    return task, result


@pytest.mark.parametrize("kind", ["gptq", "gptaq", "foem"])
def test_preparation_owner_neutralizes_before_the_grid_fit(monkeypatch, kind):
    """GPTAQ/FOEM must use the shared preparation boundary, not their own."""

    fits = []
    original_prepare = GPTQ.prepare_block_grid
    original_fit = GPTQ._fit_weight_params

    def record_prepare(self, weight, hessian=None, correction=None, *, fit_whole_row=True):
        # The wrapper itself must hand the fit an already-neutralized weight.
        dead_before_fit = None

        def record_fit(task, fit_weight, *args, **kwargs):
            nonlocal dead_before_fit
            if dead_before_fit is None:
                dead_before_fit = int(fit_weight[:, DEAD].count_nonzero())
            return original_fit(task, fit_weight, *args, **kwargs)

        self._fit_weight_params = record_fit.__get__(self, type(self))
        try:
            return original_prepare(
                self,
                weight,
                hessian,
                correction,
                fit_whole_row=fit_whole_row,
            )
        finally:
            del self._fit_weight_params
            fits.append(
                {
                    "has_hessian": hessian is not None,
                    "has_correction": correction is not None,
                    "dead_before_fit": dead_before_fit,
                }
            )

    monkeypatch.setattr(GPTQ, "prepare_block_grid", record_prepare)

    task, _ = _run_task(kind, _weight(4.0))

    assert len(fits) == 1, fits
    assert fits[0]["has_hessian"] is True
    assert fits[0]["has_correction"] is (kind != "gptq")
    # Dead column 5 is zeroed before the first range search sees the weight.
    assert fits[0]["dead_before_fit"] == 0
    assert task._pending_replay_pack is not None


def test_preparation_neutralizes_weight_hessian_and_correction():
    """The one preparation step owns every tensor the block pass fits."""

    layer = nn.Linear(COLUMNS, ROWS, bias=False)
    task = GPTQ(layer, qcfg=_qcfg("gptq", group_size=-1, sym=False, corrections=False))
    task.quantizer.configure(perchannel=True)
    weight = _weight(6.0)
    hessian = torch.eye(COLUMNS)
    hessian[DEAD, DEAD] = 0.0
    hessian[DEAD, :] = 0.0
    hessian[:, DEAD] = 0.0
    correction = torch.ones(COLUMNS, COLUMNS)

    dead = task.prepare_block_grid(
        weight, hessian, correction, fit_whole_row=False
    )

    assert dead is not None
    assert bool(dead[DEAD])
    assert int(dead.sum()) == 1
    assert weight[:, DEAD].count_nonzero() == 0
    assert correction[:, DEAD].count_nonzero() == 0
    assert hessian.diagonal()[DEAD] > 0


def test_preparation_without_a_hessian_only_refits():
    """A Hessian-free retry must not invent dead columns or mutate the weight."""

    layer = nn.Linear(COLUMNS, ROWS, bias=False)
    task = GPTQ(layer, qcfg=_qcfg("gptq", group_size=-1, sym=False, corrections=False))
    task.quantizer.configure(perchannel=True)
    weight = _weight(6.0)
    before = weight.clone()

    dead = task.prepare_block_grid(weight, hessian=None)

    assert dead is None
    assert torch.equal(weight, before)


@pytest.mark.parametrize("kind", ["gptq", "gptaq", "foem"])
@pytest.mark.parametrize("group_size", [-1, GROUP], ids=["ungrouped", "grouped"])
@pytest.mark.parametrize("sym", [False, True], ids=["asym", "sym"])
def test_dead_column_outlier_does_not_set_the_live_grid(kind, group_size, sym):
    """Vary only the dead column; live weights, scales and zeros must not move."""

    _, (q0, scale0, zero0, g_idx0, *_rest) = _run_task(
        kind, _weight(0.0), group_size=group_size, sym=sym, corrections=False
    )
    for outlier in (8.0, -8.0):
        _, (q1, scale1, zero1, g_idx1, *_rest) = _run_task(
            kind, _weight(outlier), group_size=group_size, sym=sym, corrections=False
        )
        # The dead column is neutralized, so the entire reconstruction and the
        # grid are byte-identical to the zero-column run.
        assert torch.equal(q1, q0)
        assert torch.equal(scale1, scale0)
        assert torch.equal(zero1, zero0)
        assert torch.equal(g_idx1, g_idx0)


@pytest.mark.parametrize("kind", ["gptq", "gptaq", "foem"])
def test_finalization_handoff_is_explicit_and_consumed_once(kind):
    """The replay/pack pair is a required handoff, not an optional attribute."""

    from gptqmodel.quantization.gptq import ReplayPackHandoff

    task, _ = _run_task(kind, _weight(1.0))
    handoff = task.take_replay_pack()

    assert isinstance(handoff, ReplayPackHandoff)
    assert handoff.pack_source_is_replay is True
    assert handoff.pack_source is handoff.replay
    # Consuming is one-shot: a second take must fail instead of guessing.
    with pytest.raises(RuntimeError, match="without a replay/pack handoff"):
        task.take_replay_pack()


@pytest.mark.parametrize("group_size", [-1, GROUP], ids=["ungrouped", "grouped"])
@pytest.mark.parametrize("sym", [False, True], ids=["asym", "sym"])
def test_corrections_disabled_agree_with_the_gptq_grid(group_size, sym):
    """Without native corrections GPTAQ/FOEM must use the same GPTQ grid.

    The Hessian normalization differs by one constant factor between GPTQ and
    GPTAQ/FOEM, so a grouped block pass can differ in the last bits of the
    error-propagation arithmetic; the grid and reconstruction must still
    agree.
    """

    _, gptq_result = _run_task(
        "gptq", _weight(3.0), group_size=group_size, sym=sym, corrections=False
    )
    for kind in ("gptaq", "foem"):
        _, result = _run_task(
            kind, _weight(3.0), group_size=group_size, sym=sym, corrections=False
        )
        for name, actual, expected in zip(("q", "scale", "zero"), result[:3], gptq_result[:3]):
            torch.testing.assert_close(
                actual, expected, rtol=1e-5, atol=1e-7, msg=lambda msg: f"{kind} {name}: {msg}"
            )
        assert torch.equal(result[3], gptq_result[3]), kind


@pytest.mark.parametrize("kind", ["gptaq", "foem"])
def test_grouped_corrections_do_not_collapse_to_plain_gptq(kind):
    """The shared preparation must not erase a variant's native correction."""

    _, plain = _run_task("gptq", _weight(1.5), group_size=GROUP, corrections=False)
    _, corrected = _run_task(kind, _weight(1.5), group_size=GROUP, corrections=True)
    assert not torch.equal(corrected[0], plain[0])

    # And the dead-column invariant still holds with corrections enabled.
    _, moved = _run_task(kind, _weight(-7.0), group_size=GROUP, corrections=True)
    assert torch.equal(moved[0], corrected[0])
    assert torch.equal(moved[1], corrected[1])
    assert torch.equal(moved[2], corrected[2])


@pytest.mark.parametrize("kind", ["gptaq", "foem"])
def test_routed_experts_keep_their_fallback_correction(kind):
    """A routed expert disables the native delta but must still quantize."""

    _, routed = _run_task(
        kind, _weight(2.0), group_size=GROUP, corrections=True, routed=True
    )
    _, moved = _run_task(
        kind, _weight(-2.0), group_size=GROUP, corrections=True, routed=True
    )
    assert torch.equal(moved[0], routed[0])
    assert torch.equal(moved[1], routed[1])
    assert torch.equal(moved[2], routed[2])


class _Progress:
    def title(self, *args):
        return self

    subtitle = title
    draw = title


N = 32
WEIGHT_COLUMNS = (0.00128936767578125, 0.6484375, 0.80078125)


def _pack_fixture(dtype):
    x = torch.eye(N, dtype=dtype)
    x[0, 1] = 0.5
    source = torch.zeros(N, N, dtype=dtype)
    source[:, :3] = torch.tensor(WEIGHT_COLUMNS, dtype=dtype)
    return source, x


def _pack_processor(kind: str):
    variant = (
        {"gptaq": GPTAQConfig(alpha=0.25)}
        if kind == "gptaq"
        else {"foem": FOEMConfig(alpha=0.25, beta=0.25)}
    )
    qcfg = QuantizeConfig(
        bits=BITS,
        group_size=N,
        sym=False,
        desc_act=False,
        act_group_aware=False,
        damp_percent=0.01,
        offload_to_disk=False,
        pack_impl="block",
        **variant,
    )
    processor = GPTQProcessor(
        tokenizer=None,
        qcfg=qcfg,
        calibration=CalibrationConfig(),
        forward=ForwardConfig(
            required=False,
            replay_after_process=True,
            subset_early_stop=True,
        ),
        calculate_w_wq_diff=False,
    )
    processor.pb = _Progress()
    return processor, qcfg


def _prepare_pack_run(dtype, kind):
    source, x = _pack_fixture(dtype)
    model = nn.Module()
    model.linear = nn.Linear(N, N, bias=False, dtype=dtype)
    with torch.no_grad():
        model.linear.weight.copy_(source)

    named = NamedModule(model.linear, name="linear", full_name="linear", layer_index=0)
    named.state[NATIVE_INPUTS_STATE_KEY] = [x]
    named.module.target_device = torch.device("cpu")
    processor, qcfg = _pack_processor(kind)
    processor.preprocess(named)
    processor.pre_process_fwd_hook(named.name)(model.linear, (x,), None)
    return model, named, processor, qcfg, source


def _packed_channel_one(layer: TorchLinear) -> torch.Tensor:
    """Decode input channel 1 for every output; 8-bit packs four channels per word."""

    return (layer.qweight[0].long() >> 8) & 0xFF


def _finalize(named, processor, qcfg, model):
    processor.submodule_finalize(
        named,
        SimpleNamespace(
            model=model,
            quantize_config=qcfg,
            qlinear_kernel=TorchLinear,
            lm_head="lm_head",
            quant_region_timer=None,
            quantized=False,
        ),
    )


class _ForgetfulGPTAQ(GPTAQ):
    """A solver that bypasses ``finalize_replay_pack`` (the #5872 regression)."""

    def _narrow_reconstruction(self, Q):
        if Q.shape != self.module.weight.shape:
            Q = Q.reshape(self.module.weight.shape)
        return Q.to(self.module.weight.dtype)


def test_missing_handoff_fails_before_writing(monkeypatch):
    """A missing pack source must fail, never silently pack the replay copy."""

    source, x = _pack_fixture(torch.bfloat16)
    model = nn.Module()
    model.linear = nn.Linear(N, N, bias=False, dtype=torch.bfloat16)
    with torch.no_grad():
        model.linear.weight.copy_(source)
    named = NamedModule(model.linear, name="linear", full_name="linear", layer_index=0)
    named.state[NATIVE_INPUTS_STATE_KEY] = [x]
    named.module.target_device = torch.device("cpu")
    processor, _qcfg = _pack_processor("gptaq")

    monkeypatch.setattr(gptq_processor, "GPTAQ", _ForgetfulGPTAQ)
    processor.preprocess(named)
    processor.pre_process_fwd_hook(named.name)(model.linear, (x,), None)

    with pytest.raises(RuntimeError, match="without a replay/pack handoff"):
        processor.process(named)

    # Nothing was installed or staged for packing.
    torch.testing.assert_close(named.module.weight.data, source)
    assert "pack_wq" not in named.state
    assert not isinstance(model.linear, TorchLinear)


@pytest.mark.parametrize("kind", ["gptaq", "foem"])
def test_bf16_asymmetric_eight_bit_packs_207_and_cleans_up(kind):
    """The exact FP32 source packs code 207 and does not outlive the handoff."""

    model, named, processor, qcfg, _source = _prepare_pack_run(torch.bfloat16, kind)
    processor.process(named)

    # The exact source was consumed once and staged for the packer.
    staged = named.state["pack_wq"]
    assert staged.dtype == torch.float32
    replay = named.weight.data.clone()
    assert replay.dtype == torch.bfloat16
    scale = named.state["q_scales"].flatten()[0].item()
    assert round((replay[0, 1].float() / scale).item()) == 206

    packed = []
    original_pack = gptq_processor.pack_module

    def record_pack(**kwargs):
        packed.append(kwargs["layers"][kwargs["name"]].weight.data.dtype)
        return original_pack(**kwargs)

    with pytest.MonkeyPatch.context() as patch:
        patch.setattr(gptq_processor, "pack_module", record_pack)
        _finalize(named, processor, qcfg, model)

    # The packer read the FP32 source, not the BF16 replay copy.
    assert packed == [torch.float32]
    assert "pack_wq" not in named.state
    assert _packed_channel_one(model.linear).unique().tolist() == [207]


@pytest.mark.parametrize("kind", ["gptaq", "foem"])
def test_fp16_asymmetric_eight_bit_reuses_the_lossless_replay(kind):
    """FP16 round-trips every 8-bit code, so no separate pack buffer is kept."""

    model, named, processor, qcfg, _source = _prepare_pack_run(torch.float16, kind)
    processor.process(named)

    assert "pack_wq" not in named.state
    replay = named.weight.data.clone()
    assert replay.dtype == torch.float16
    scale = named.state["q_scales"].flatten()[0].item()
    assert round((replay[0, 1].float() / scale).item()) == 207

    _finalize(named, processor, qcfg, model)
    assert "pack_wq" not in named.state
    assert _packed_channel_one(model.linear).unique().tolist() == [207]


def test_failed_pack_releases_the_exact_source(monkeypatch):
    """A packing failure must not leave the dense FP32 source on the module."""

    model, named, processor, qcfg, _source = _prepare_pack_run(torch.bfloat16, "gptaq")
    processor.process(named)
    assert "pack_wq" in named.state
    replay_dtype = named.weight.data.dtype

    def fail_pack(**kwargs):
        raise RuntimeError("pack failed")

    monkeypatch.setattr(gptq_processor, "pack_module", fail_pack)
    with pytest.raises(RuntimeError, match="pack failed"):
        _finalize(named, processor, qcfg, model)

    assert "pack_wq" not in named.state
    # The module keeps the replay copy, never the exact FP32 packing source.
    assert named.module.weight.data.dtype == replay_dtype
