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

import hashlib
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


def _live_weight() -> torch.Tensor:
    """An ordinary in-range projection: every column is live and neutral."""

    generator = torch.Generator().manual_seed(4242)
    return torch.randn(ROWS, COLUMNS, generator=generator) * 0.05


def _live_inputs() -> torch.Tensor:
    """All columns are activated, so preparation has no dead column to mask."""

    generator = torch.Generator().manual_seed(4243)
    return torch.randn(12, COLUMNS, generator=generator)


def _qcfg(
    kind: str,
    *,
    group_size: int,
    sym: bool,
    corrections: bool,
    desc_act: bool = False,
) -> QuantizeConfig:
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
        desc_act=desc_act,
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
    desc_act: bool = False,
    x: torch.Tensor = None,
):
    """Quantize one tiny projection through the real solver entry point."""

    x = _inputs() if x is None else x
    named = _named(weight, routed=routed)
    if kind == "gptaq" or (kind == "foem" and corrections):
        # GPTAQ pairs the quantized pass with the full-precision input. A
        # different native input makes ``dXXT`` nonzero.
        native = x.clone()
        native[:, 0] += 0.25
        named.state[NATIVE_INPUTS_STATE_KEY] = [native]
    qcfg = _qcfg(
        kind,
        group_size=group_size,
        sym=sym,
        corrections=corrections,
        desc_act=desc_act,
    )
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
    state_before = set(named.state)

    with pytest.raises(RuntimeError, match="without a replay/pack handoff"):
        processor.process(named)

    # The refusal is atomic: no module state was written, including the
    # q_scales/q_zeros/q_g_idx that used to be staged before the handoff was
    # taken. Only then are the weight and the module type checked.
    assert set(named.state) == state_before
    for key in ("q_scales", "q_zeros", "q_g_idx", "pack_wq"):
        assert key not in named.state
    torch.testing.assert_close(named.module.weight.data, source)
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


# ---------------------------------------------------------------------------
# Pre-change parity: the suite must pin the refactor, not only itself
# ---------------------------------------------------------------------------
#
# The ordinary in-range path is pinned to digests captured from the pre-#5960
# parent commit ``2d3261d`` (the PR's baseline; ``origin/main`` at ``89dbcf9``
# has identical ``gptq.py``/``gptaq.py``/``foem.py``/``gptq_processor.py``).
# Each digest is ``sha256(dtype | shape | contiguous bytes)`` of one returned
# tensor, so a last-bit drift in the preparation/finalization refactor fails
# here even though every other test in this file compares the new path only
# with itself.
#
# The matrix is GPTQ/GPTAQ/FOEM x ungrouped/grouped x sym/asym x static/desc
# (24 cases), plus the full prepare -> quantize -> handoff -> pack output for
# both correction kinds and both replay dtypes (4 cases). CPU-only, and the
# fixtures are the same tiny ones the rest of the file uses.

_GOLDEN_GRID = {
    ("foem", -1, False, False): (
        "9bf55af0c942a906470f2d5380f65df349191d992fb02bb3f6df6933b45e348f",
        "4f6d5dc54b2a6ab14ad3988aad9603e80b6c21e2035389995dfdc06dd3f2fae7",
        "1e40d1e8acb27ec1891d2ef983acf4187143e566878ddbc9ccfc7fbfbfb1afce",
        "a6c9dc05067a5c9ae10321f293423e6b2eb0361c0543f37380de2b40faf736ca",
    ),
    ("foem", -1, False, True): (
        "079dc8c44a43beb70d383dc0f2772d97ade7606a5a1859de658e61b2ed9da921",
        "4f6d5dc54b2a6ab14ad3988aad9603e80b6c21e2035389995dfdc06dd3f2fae7",
        "1e40d1e8acb27ec1891d2ef983acf4187143e566878ddbc9ccfc7fbfbfb1afce",
        "a6c9dc05067a5c9ae10321f293423e6b2eb0361c0543f37380de2b40faf736ca",
    ),
    ("foem", -1, True, False): (
        "fe5904d35841c8d874e0122a56c48affe3b547f3cdc26ee06c1833ab2b522249",
        "ba7efd89dd3dcc9b4c06e3ba7d99716428fcb84cee9ac0b9dfab1af9d9bd3837",
        "62002759de3740bf25bca79f13c7b9df9430fafcd6eaf33da6bfee261d1439d0",
        "a6c9dc05067a5c9ae10321f293423e6b2eb0361c0543f37380de2b40faf736ca",
    ),
    ("foem", -1, True, True): (
        "d1b807fc62177ac2d80d70c1ed0472ad16d1c6fa9c612e8a7cc24c68676794db",
        "ba7efd89dd3dcc9b4c06e3ba7d99716428fcb84cee9ac0b9dfab1af9d9bd3837",
        "62002759de3740bf25bca79f13c7b9df9430fafcd6eaf33da6bfee261d1439d0",
        "a6c9dc05067a5c9ae10321f293423e6b2eb0361c0543f37380de2b40faf736ca",
    ),
    ("foem", 8, False, False): (
        "da9ffa8fb4c1a88cab929157c64ed9c3e7f2a2448ba32f5bebcbcfc21123c58f",
        "2f30026830dc149109dab5c21a831639295a02f8a86ffa06070c9dc21ba8ccd6",
        "9d52d4add49af221f316dec06a5a0b22466d0bea2cf69972aad12850145663de",
        "d11bfe9771d1e6f1a1ed2de29abf7e044bcc900721f90bf6095f7e6620eae0ea",
    ),
    ("foem", 8, False, True): (
        "c3c7ebd57f04d601fb176909daf9ba54e06bba0b20b28d20de382a3559128a5e",
        "e76211b56322bd4b05e8310f4245dbcf486133cc584b4ad9d4595c8ec7f73bd4",
        "38d1255df5f819fa0705427eb71227550ea88bf606f552bfe2ca15093ab1b666",
        "4751118517a724550baed7758d677fc1fc00fac938385b14138d77fd440d74cc",
    ),
    ("foem", 8, True, False): (
        "3d0b5286093fea47b493e008434d038db8b325718b59a0ec0b27e54f379d5e8b",
        "841bfb2ff537f4df75cdb4299d8aceae2cb4221602b92627a5ab21b5fd3b391d",
        "ac96d31bf1004c9b2345ac62ab3c8b514dbe3bc40352bfa64dc42ba432d98119",
        "d11bfe9771d1e6f1a1ed2de29abf7e044bcc900721f90bf6095f7e6620eae0ea",
    ),
    ("foem", 8, True, True): (
        "28dd8418dff0eed42bfb5be2d7755dfdf665fe0e504dbc5ee7cc601123679941",
        "4953a15bddd3371d6f1c085ffad77370e6f3ce3351f95e24cbf3b9ee2020b04c",
        "ac96d31bf1004c9b2345ac62ab3c8b514dbe3bc40352bfa64dc42ba432d98119",
        "4751118517a724550baed7758d677fc1fc00fac938385b14138d77fd440d74cc",
    ),
    ("gptaq", -1, False, False): (
        "832eb71edbd8866fb2b8502b1931e8e5152d35fec9110da6b893be36d1bf3cd7",
        "4f6d5dc54b2a6ab14ad3988aad9603e80b6c21e2035389995dfdc06dd3f2fae7",
        "1e40d1e8acb27ec1891d2ef983acf4187143e566878ddbc9ccfc7fbfbfb1afce",
        "a6c9dc05067a5c9ae10321f293423e6b2eb0361c0543f37380de2b40faf736ca",
    ),
    ("gptaq", -1, False, True): (
        "127439b070bfc0130ea005020890ead6cb2e4404033fc951f1e647d96cf8b54c",
        "4f6d5dc54b2a6ab14ad3988aad9603e80b6c21e2035389995dfdc06dd3f2fae7",
        "1e40d1e8acb27ec1891d2ef983acf4187143e566878ddbc9ccfc7fbfbfb1afce",
        "a6c9dc05067a5c9ae10321f293423e6b2eb0361c0543f37380de2b40faf736ca",
    ),
    ("gptaq", -1, True, False): (
        "78d88608df2024c7d245fc333613486b4c5b99e0f2463fe0cc03cd9837ee0efe",
        "ba7efd89dd3dcc9b4c06e3ba7d99716428fcb84cee9ac0b9dfab1af9d9bd3837",
        "62002759de3740bf25bca79f13c7b9df9430fafcd6eaf33da6bfee261d1439d0",
        "a6c9dc05067a5c9ae10321f293423e6b2eb0361c0543f37380de2b40faf736ca",
    ),
    ("gptaq", -1, True, True): (
        "f5b105a7717c15031ea13801763f57e5def556b8587f9b3d38c296b3b96b7dad",
        "ba7efd89dd3dcc9b4c06e3ba7d99716428fcb84cee9ac0b9dfab1af9d9bd3837",
        "62002759de3740bf25bca79f13c7b9df9430fafcd6eaf33da6bfee261d1439d0",
        "a6c9dc05067a5c9ae10321f293423e6b2eb0361c0543f37380de2b40faf736ca",
    ),
    ("gptaq", 8, False, False): (
        "ad68673b6f18193ec22c9d81f86f24d2813deebab4909e10f4f8415560064058",
        "76ffc4959123d00f8143808eda9ed503c6695f72c8ca3fcc83b4bada87a6fd79",
        "ee483c09438894a5d30c50e9f6b92522a6c26bc9908f6202b82a0a8aece98623",
        "d11bfe9771d1e6f1a1ed2de29abf7e044bcc900721f90bf6095f7e6620eae0ea",
    ),
    ("gptaq", 8, False, True): (
        "b222e702bb7a87eac109208628a72122c865959243734aa6725e4c68665eda99",
        "8773a2b8c0410508bd728b9295680dad9dec809988331982c29b5b3911079568",
        "5737d83413e9d80d0c99ed8ebdc71e7169a782a1078d34a758c83cc80812bb76",
        "4751118517a724550baed7758d677fc1fc00fac938385b14138d77fd440d74cc",
    ),
    ("gptaq", 8, True, False): (
        "492ecca9cb58ae9d41115e267d9bb18c8fdca91310f23a7f788e8237b1b39385",
        "7202794030c28f4621adca8656d2295180a255d71dcd7de32b254683e5667ffe",
        "ac96d31bf1004c9b2345ac62ab3c8b514dbe3bc40352bfa64dc42ba432d98119",
        "d11bfe9771d1e6f1a1ed2de29abf7e044bcc900721f90bf6095f7e6620eae0ea",
    ),
    ("gptaq", 8, True, True): (
        "74fab1724ec3a4dfbbf68797827a613212aafc470db3aca3e5dbe9212ee9a8a2",
        "4430436da4d53307974d964844fd3af8b0532ee7d2237412bb858a312973475c",
        "ac96d31bf1004c9b2345ac62ab3c8b514dbe3bc40352bfa64dc42ba432d98119",
        "4751118517a724550baed7758d677fc1fc00fac938385b14138d77fd440d74cc",
    ),
    ("gptq", -1, False, False): (
        "981ae247869c7b15ba8d7bb71757cbc02cd266c4de355edb379cf0e5866cea33",
        "4f6d5dc54b2a6ab14ad3988aad9603e80b6c21e2035389995dfdc06dd3f2fae7",
        "1e40d1e8acb27ec1891d2ef983acf4187143e566878ddbc9ccfc7fbfbfb1afce",
        "a6c9dc05067a5c9ae10321f293423e6b2eb0361c0543f37380de2b40faf736ca",
    ),
    ("gptq", -1, False, True): (
        "e9d4a56dd74a4dcada17b9ffe62ecdb832a083af8149a5fed3b1b3b623e59712",
        "4f6d5dc54b2a6ab14ad3988aad9603e80b6c21e2035389995dfdc06dd3f2fae7",
        "1e40d1e8acb27ec1891d2ef983acf4187143e566878ddbc9ccfc7fbfbfb1afce",
        "a6c9dc05067a5c9ae10321f293423e6b2eb0361c0543f37380de2b40faf736ca",
    ),
    ("gptq", -1, True, False): (
        "92564d74e64ab91b3e2a14cae529526f7385e39096fd1411ca4ab0bc97f5d79b",
        "ba7efd89dd3dcc9b4c06e3ba7d99716428fcb84cee9ac0b9dfab1af9d9bd3837",
        "62002759de3740bf25bca79f13c7b9df9430fafcd6eaf33da6bfee261d1439d0",
        "a6c9dc05067a5c9ae10321f293423e6b2eb0361c0543f37380de2b40faf736ca",
    ),
    ("gptq", -1, True, True): (
        "855d43815964a1370962c52197985c9210698bdcc8ad0d1e774da7e8c0761033",
        "ba7efd89dd3dcc9b4c06e3ba7d99716428fcb84cee9ac0b9dfab1af9d9bd3837",
        "62002759de3740bf25bca79f13c7b9df9430fafcd6eaf33da6bfee261d1439d0",
        "a6c9dc05067a5c9ae10321f293423e6b2eb0361c0543f37380de2b40faf736ca",
    ),
    ("gptq", 8, False, False): (
        "c24336c06b1fca0a5c70ec5baa4fc77546d10d88be9d8ef1b48d9db0063a4eef",
        "1a1d66913d7dc78905ba2c6975790330a75fee168f040cce2e9994c021b7be9d",
        "ac8cb6ac34267b91b68ed7aefa5a4835da993248d0e4d38bfe22393ff95b29fa",
        "d11bfe9771d1e6f1a1ed2de29abf7e044bcc900721f90bf6095f7e6620eae0ea",
    ),
    ("gptq", 8, False, True): (
        "d01362913f64934f12d6c29bac86ed6730f6398715a894242c1aacfb033dae10",
        "9b93756bddc8cf13ddc1300d84b9e5bc0fe6f63957bcc0207d6d38df60252191",
        "5737d83413e9d80d0c99ed8ebdc71e7169a782a1078d34a758c83cc80812bb76",
        "4751118517a724550baed7758d677fc1fc00fac938385b14138d77fd440d74cc",
    ),
    ("gptq", 8, True, False): (
        "b5d3f7cff649a85db071d1d2796ac263c058a35578de5e42612605e1303bffde",
        "e1cd79a94f62c53ed024a5d603ba7b6d7380d65b65ba61bb66bc326371cea983",
        "ac96d31bf1004c9b2345ac62ab3c8b514dbe3bc40352bfa64dc42ba432d98119",
        "d11bfe9771d1e6f1a1ed2de29abf7e044bcc900721f90bf6095f7e6620eae0ea",
    ),
    ("gptq", 8, True, True): (
        "281d526efaf4d7bed07352a17547fa18456a0e9516a433a24f52e1d4658d9f7e",
        "25edcc2f0ecfefa2422fa93a8d2846ab8f768c9059ce6575d8e6e599008418d8",
        "ac96d31bf1004c9b2345ac62ab3c8b514dbe3bc40352bfa64dc42ba432d98119",
        "4751118517a724550baed7758d677fc1fc00fac938385b14138d77fd440d74cc",
    ),
}

_GOLDEN_PACK = {
    ("foem", "bfloat16"): (
        "8a4f6e617288999c64055c755eac6cfcc3e90d16818524a4338c3cd6415ca17e",
        "bf5970140d378ae4b86307460da7538051ca12ec536437840ce767b8f1d1be89",
        "7124fe4ca53c32a62def7bf45d09c0a07e9e7677c14e2e16ee40e1a71f81c75d",
    ),
    ("foem", "float16"): (
        "8a4f6e617288999c64055c755eac6cfcc3e90d16818524a4338c3cd6415ca17e",
        "bf5970140d378ae4b86307460da7538051ca12ec536437840ce767b8f1d1be89",
        "7124fe4ca53c32a62def7bf45d09c0a07e9e7677c14e2e16ee40e1a71f81c75d",
    ),
    ("gptaq", "bfloat16"): (
        "8a4f6e617288999c64055c755eac6cfcc3e90d16818524a4338c3cd6415ca17e",
        "bf5970140d378ae4b86307460da7538051ca12ec536437840ce767b8f1d1be89",
        "7124fe4ca53c32a62def7bf45d09c0a07e9e7677c14e2e16ee40e1a71f81c75d",
    ),
    ("gptaq", "float16"): (
        "8a4f6e617288999c64055c755eac6cfcc3e90d16818524a4338c3cd6415ca17e",
        "bf5970140d378ae4b86307460da7538051ca12ec536437840ce767b8f1d1be89",
        "7124fe4ca53c32a62def7bf45d09c0a07e9e7677c14e2e16ee40e1a71f81c75d",
    ),
}

_GOLDEN_GRID_CASES = list(_GOLDEN_GRID)
_GOLDEN_PACK_CASES = list(_GOLDEN_PACK)


def _tensor_digest(tensor: torch.Tensor) -> str:
    value = tensor.detach().to("cpu").contiguous()
    digest = hashlib.sha256()
    digest.update(str(value.dtype).encode())
    digest.update(str(tuple(value.shape)).encode())
    digest.update(value.view(torch.uint8).numpy().tobytes())
    return digest.hexdigest()


@pytest.fixture
def _single_thread():
    """Make the reference digests independent of the host's BLAS threads."""

    previous = torch.get_num_threads()
    torch.set_num_threads(1)
    try:
        yield
    finally:
        torch.set_num_threads(previous)


def _grid_case_id(case):
    kind, group_size, sym, desc_act = case
    return (
        f"{kind}-{'grouped' if group_size != -1 else 'ungrouped'}"
        f"-{'sym' if sym else 'asym'}-{'desc' if desc_act else 'static'}"
    )


@pytest.mark.parametrize(
    "case", _GOLDEN_GRID_CASES, ids=[_grid_case_id(case) for case in _GOLDEN_GRID_CASES]
)
def test_pre_change_grid_parity(_single_thread, case):
    """Pin the ordinary grid to the pre-refactor implementation byte-for-byte."""

    kind, group_size, sym, desc_act = case
    _, result = _run_task(
        kind,
        _live_weight(),
        group_size=group_size,
        sym=sym,
        corrections=kind != "gptq",
        desc_act=desc_act,
        x=_live_inputs(),
    )

    expected = _GOLDEN_GRID[case]
    for name, actual, digest in zip(("q", "scale", "zero", "g_idx"), result[:4], expected):
        assert _tensor_digest(actual) == digest, (
            f"{_grid_case_id(case)} {name} drifted from the 2d3261d reference"
        )


@pytest.mark.parametrize(
    "case",
    _GOLDEN_PACK_CASES,
    ids=[f"{kind}-{dtype_name}" for kind, dtype_name in _GOLDEN_PACK_CASES],
)
def test_pre_change_packed_output_parity(_single_thread, case):
    """Pin the full prepare -> quantize -> handoff -> pack output to 2d3261d."""

    kind, dtype_name = case
    model, named, processor, qcfg, _source = _prepare_pack_run(getattr(torch, dtype_name), kind)
    processor.process(named)
    _finalize(named, processor, qcfg, model)

    layer = model.linear
    actual = (
        _tensor_digest(layer.qweight),
        _tensor_digest(layer.qzeros),
        _tensor_digest(layer.scales),
    )
    assert actual == _GOLDEN_PACK[case], (
        f"{kind}/{dtype_name} packed output drifted from the 2d3261d reference"
    )
