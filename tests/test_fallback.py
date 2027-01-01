import math
import os
import types
import unittest
from glob import glob
from types import SimpleNamespace

import pytest
import torch
import torch.nn as nn
from module_tree.test_subset import _StubAWQProcessor

from gptqmodel import CalibrationConfig, OffloadConfig
from gptqmodel.looper.named_module import NamedModule
from gptqmodel.quantization.config import (
    FORMAT,
    METHOD,
    AWQConfig,
    Fallback,
    FallbackStrategy,
    GPTQConfig,
    QuantizeConfig,
    SmoothLog,
    SmoothMAD,
    SmoothPercentile,
    SmoothPercentileAsymmetric,
)
from gptqmodel.quantization.fallback_smooth import smooth_block
from gptqmodel.quantization.gptq import GPTQ
from gptqmodel.utils.fallback import normalize_fallback, should_use_fallback
from gptqmodel.utils.load_policy import PlacementConfig


def test_dict_fallback_keeps_the_dataclass_threshold_default():
    """A dict that omits ``threshold`` must not double the default to 1.0%.

    The ``Fallback`` dataclass default is 0.5%. ``fallback={"strategy": ...}``
    and ``fallback={"smooth": ...}`` used to take a separate hard-coded 1.0%
    default, silently moving experts from GPTQ to RTN.
    """

    default = Fallback().threshold
    assert default == "0.5%"

    for config_cls in (GPTQConfig, AWQConfig):
        plain = config_cls(bits=4, group_size=128)
        assert plain.fallback.threshold == default
        for override in ({"strategy": "rtn"},):
            config = config_cls(bits=4, group_size=128, fallback=override)
            assert config.fallback.threshold == default, (config_cls.__name__, override)

    # Only GPTQ/QQQ apply a fallback smoother; AWQ's fallback never did, and
    # its `fallback.smooth` is refused (#5302).
    for override in ({"strategy": "rtn"}, {"smooth": "mad"}):
        config = GPTQConfig(bits=4, group_size=128, fallback=override)
        assert config.fallback.threshold == default, override
    with pytest.raises(ValueError, match="fallback.smooth"):
        AWQConfig(bits=4, group_size=128, fallback={"smooth": "mad"})

    # An explicit threshold still wins.
    explicit = GPTQConfig(bits=4, group_size=128, fallback={"threshold": "2.0%"})
    assert explicit.fallback.threshold == "2.0%"

    # The per-module override path shares the same normalizer and default.
    assert normalize_fallback({"strategy": "rtn"}, Fallback()).threshold == default


def test_normalize_fallback_merges_every_field_including_smooth():
    """A dict override must keep its own smoother and the inherited one.

    Issue #4121 item 5: forwarding only ``strategy`` and ``threshold`` to the
    config normalizer silently dropped ``smooth`` from both the override and
    the inherited default.
    """

    inherited = Fallback(
        strategy=FallbackStrategy.MEAN,
        threshold="2%",
        smooth=SmoothMAD(k=2.0),
    )

    # No smoother in the override: the inherited one survives.
    merged = normalize_fallback({"threshold": "3%"}, inherited)
    assert merged.strategy is FallbackStrategy.MEAN
    assert merged.threshold == "3%"
    assert isinstance(merged.smooth, SmoothMAD)
    assert merged.smooth.k == 2.0

    # The override's own smoother wins over the inherited one.
    replaced = normalize_fallback({"smooth": SmoothPercentile(percentile=99.5)}, inherited)
    assert isinstance(replaced.smooth, SmoothPercentile)
    assert replaced.smooth.percentile == 99.5

    # A smoother named through one of the alias keys also replaces it.
    aliased = normalize_fallback({"smooth_percentile": 99.9}, inherited)
    assert isinstance(aliased.smooth, SmoothPercentile)
    assert aliased.smooth.percentile == 99.9

    # Nothing inherited, nothing named: still no smoother.
    assert normalize_fallback({"threshold": "1%"}, Fallback()).smooth is None


def _build_tiny_dense_fixture(model_dir):
    """Save a one-layer Llama checkpoint that a real CPU quantize can finish."""

    from tokenizers import Tokenizer
    from tokenizers.models import WordLevel
    from tokenizers.pre_tokenizers import Whitespace
    from tokenizers.trainers import WordLevelTrainer
    from transformers import LlamaConfig, LlamaForCausalLM, PreTrainedTokenizerFast

    texts = [
        "tiny fallback calibration sample one with enough tokens to survive minimum length filtering",
        "tiny fallback calibration sample two exercising the dynamic fallback override path",
        "another synthetic calibration example that is intentionally verbose so filtering keeps it",
    ] * 2

    tokenizer = Tokenizer(WordLevel(unk_token="[UNK]"))
    tokenizer.pre_tokenizer = Whitespace()
    trainer = WordLevelTrainer(special_tokens=["[PAD]", "[UNK]", "[BOS]", "[EOS]"])
    tokenizer.train_from_iterator(texts, trainer=trainer)
    fast_tokenizer = PreTrainedTokenizerFast(
        tokenizer_object=tokenizer,
        bos_token="[BOS]",
        eos_token="[EOS]",
        unk_token="[UNK]",
        pad_token="[PAD]",
    )
    fast_tokenizer.save_pretrained(model_dir)

    config = LlamaConfig(
        num_hidden_layers=1,
        hidden_size=64,
        intermediate_size=96,
        num_attention_heads=4,
        num_key_value_heads=4,
        vocab_size=128,
        max_position_embeddings=128,
        pad_token_id=0,
        bos_token_id=2,
        eos_token_id=3,
    )
    LlamaForCausalLM(config).save_pretrained(model_dir)

    calibration = []
    for text in texts:
        encoded = fast_tokenizer(text, return_tensors="pt")
        calibration.append(
            {"input_ids": encoded["input_ids"], "attention_mask": encoded["attention_mask"]}
        )
    return calibration


@pytest.mark.cpu
def test_dynamic_fallback_override_survives_a_real_quantize(tmp_path, monkeypatch):
    """The real looper must resolve a per-module fallback override.

    Issue #4121 item 4: ``clone_gptq_config_for_module`` applied the override
    and then overwrote it with the processor-level fallback. The looper always
    passes ``quantize_config.fallback`` (``stage_subset`` -> ``preprocess``),
    so the override never reached quantization. The unit test in
    ``tests/test_dynamic.py`` called ``preprocess(module)`` without a
    ``fallback`` argument, which is why it missed this.
    """

    from gptqmodel import BACKEND, GPTQModel, QuantizeConfig
    from gptqmodel.looper.gptq_processor import GPTQProcessor

    model_dir = tmp_path / "native"
    model_dir.mkdir()
    calibration = _build_tiny_dense_fixture(model_dir)

    resolved = {}
    original = GPTQProcessor.preprocess

    def recording_preprocess(self, module, fallback=None, **kwargs):
        original(self, module, fallback=fallback, **kwargs)
        task = self.tasks.get(module.name)
        if task is not None:
            resolved[module.full_name] = (fallback, task.fallback)

    monkeypatch.setattr(GPTQProcessor, "preprocess", recording_preprocess)

    quantize_config = QuantizeConfig(
        bits=4,
        group_size=32,
        desc_act=False,
        placement=PlacementConfig(device="cpu"),
        dynamic={
            r"+:.*\.mlp\.down$": {
                "fallback": {"strategy": "median", "threshold": 1e9},
            },
        },
    )
    model = GPTQModel.load(str(model_dir), quantization=quantize_config, backend=BACKEND.TORCH)
    model.quantize(
        CalibrationConfig(
            dataset=calibration,
            batch_size=1,
            min_length=1,
        ),
        backend=BACKEND.TORCH,
    )

    down_proj = "model.layers.0.mlp.down"
    assert down_proj in resolved, sorted(resolved)
    # The looper really passed a processor-level fallback.
    processor_fallback, down_proj_fallback = resolved[down_proj]
    assert isinstance(processor_fallback, Fallback)
    assert processor_fallback.strategy is FallbackStrategy.RTN
    # ... and the per-module override still won.
    assert down_proj_fallback.strategy is FallbackStrategy.MEDIAN
    assert float(down_proj_fallback.threshold) == 1e9

    # Sibling modules keep the processor fallback.
    gate_fallback = resolved["model.layers.0.mlp.gate"][1]
    assert gate_fallback.strategy is FallbackStrategy.RTN
    assert gate_fallback.threshold == "0.5%"


def _processor_and_config(method):
    """Return the processor class and config constructor for one method."""

    from gptqmodel.looper.gptq_processor import GPTQProcessor
    from gptqmodel.looper.macaq_processor import MacaqProcessor
    from gptqmodel.looper.qqq_processor import QQQProcessor
    from gptqmodel.looper.vptq_processor import VPTQProcessor
    from gptqmodel.quantization.config import (
        GPTQConfig,
        MacaqConfig,
        QQQConfig,
        VPTQConfig,
    )

    cases = {
        "gptq": (GPTQProcessor, GPTQConfig, {"bits": 4, "group_size": 32}),
        "qqq": (QQQProcessor, QQQConfig, {"bits": 4, "group_size": 32}),
        "vptq": (VPTQProcessor, VPTQConfig, {"bits": 2, "group_size": -1}),
        "macaq": (MacaqProcessor, MacaqConfig, {"bits": 4, "group_size": 32}),
    }
    return cases[method]


@pytest.mark.cpu
@pytest.mark.parametrize("method", ["gptq", "qqq"])
def test_processor_merges_the_processor_fallback_under_the_override(method, monkeypatch):
    """GPTQ and QQQ must resolve `dynamic` > processor > config.

    Issue #4121 item 4: the processors applied the per-module override and then
    overwrote it with the processor-level fallback. QQQ also never applied the
    override at all.
    """

    from gptqmodel.looper.loop_processor import LoopProcessor
    from gptqmodel.looper.named_module import NamedModule
    from gptqmodel.quantization.config import CalibrationConfig

    monkeypatch.setattr(LoopProcessor, "_init_device_smi_handles", lambda _self: {})

    processor_cls, config_cls, config_kwargs = _processor_and_config(method)
    qcfg = config_cls(
        **config_kwargs,
        placement=PlacementConfig(device="cpu"),
        fallback=Fallback(strategy="rtn", threshold="0.5%"),
        dynamic={"model.proj": {"fallback": {"strategy": "median", "threshold": "2%"}}},
    )
    processor = processor_cls(
        tokenizer=None,
        qcfg=qcfg,
        calibration=CalibrationConfig(dataset=[{"input_ids": [0], "attention_mask": [1]}]).bind(lambda calibration_dataset, **_kwargs: calibration_dataset),
    )
    processor_fallback = Fallback(strategy="rtn", threshold="5%")

    # QQQ rejects module shapes its tiled kernels cannot pack at preprocess
    # time, so the fixture uses a 64x256 shape both methods can pack.
    overridden = NamedModule(
        nn.Linear(64, 256, bias=False), name="proj", full_name="model.proj", layer_index=0
    )
    processor.preprocess(overridden, fallback=processor_fallback)
    resolved = processor.tasks["proj"].fallback
    assert resolved.strategy == "median"
    assert resolved.threshold == "2%"

    sibling = NamedModule(
        nn.Linear(64, 256, bias=False), name="other", full_name="model.other", layer_index=0
    )
    processor.preprocess(sibling, fallback=processor_fallback)
    inherited = processor.tasks["other"].fallback
    assert inherited.strategy == "rtn"
    assert inherited.threshold == "5%"


@pytest.mark.cpu
@pytest.mark.parametrize("method", ["vptq", "macaq"])
def test_vptq_and_macaq_apply_the_processor_fallback_without_dynamic_overrides(method, monkeypatch):
    """VPTQ and MACaQ configs reject per-module `fallback`, so only two layers exist.

    ``VPTQConfig._normalize_dynamic_layer_config`` rejects every dynamic key and
    ``MacaqConfig`` only accepts ``_DYNAMIC_FIELDS``, so a per-module fallback
    cannot be expressed through the public config. Their `preprocess` used the
    same overwrite as GPTQ, so the fix is applied for uniformity and the
    processor-level fallback must still land on the task.
    """

    from gptqmodel.looper.loop_processor import LoopProcessor
    from gptqmodel.looper.named_module import NamedModule
    from gptqmodel.quantization.config import CalibrationConfig

    monkeypatch.setattr(LoopProcessor, "_init_device_smi_handles", lambda _self: {})

    processor_cls, config_cls, config_kwargs = _processor_and_config(method)
    qcfg = config_cls(
        **config_kwargs,
        placement=PlacementConfig(device="cpu"),
        fallback=Fallback(strategy="rtn", threshold="0.5%"),
    )
    processor = processor_cls(
        tokenizer=None,
        qcfg=qcfg,
        calibration=CalibrationConfig(dataset=[{"input_ids": [0], "attention_mask": [1]}]).bind(lambda calibration_dataset, **_kwargs: calibration_dataset),
    )
    module = NamedModule(
        nn.Linear(32, 32, bias=False), name="proj", full_name="model.proj", layer_index=0
    )
    processor.preprocess(module, fallback=Fallback(strategy="rtn", threshold="5%"))
    resolved = processor.tasks["proj"].fallback
    assert resolved.strategy == "rtn"
    assert resolved.threshold == "5%"

    with pytest.raises(ValueError):
        config_cls(
            **config_kwargs,
            placement=PlacementConfig(device="cpu"),
            dynamic={"model.proj": {"fallback": {"strategy": "median"}}},
        )


def test_smooth_mad_uses_sigma_normalized_window():
    torch.manual_seed(0)

    # For Gaussian-like rows, SmoothMAD(k=2.75) should clip only far-tail
    # outliers. Without sigma normalization, the same `k` clips near 1.85 sigma
    # and removes several times more weights than intended.
    block = torch.randn(2048, 128)
    clipped, _ = smooth_block(
        block,
        Fallback(strategy=FallbackStrategy.RTN, threshold=True, smooth=SmoothMAD(k=2.75)),
        group_size=128,
    )

    clip_ratio = (clipped != block).float().mean().item()
    assert clip_ratio < 0.03, f"clip_ratio={clip_ratio:.4f} is too high for sigma-normalized MAD smoothing"


def test_smooth_mad_preserves_llm_outlier_channels():
    """The documented ``SmoothMAD(k=2.75)`` default must not clip super weights.

    LLM weight rows are heavy tailed: a handful of channels carry most of the
    row's dot product. The sigma window replaced every one of them with the
    window edge, before any rounding happened, and RTN PPL collapsed (#6174).
    A clipping smoother may only trim a weight inside the quantizer's own
    rounding error (half of one 4-bit step of the row's range); a larger move
    is not smoothing the grid, so the original weight has to survive.
    """

    torch.manual_seed(0)
    block = torch.randn(6, 128) * 0.02
    # A few genuine "super weights" far outside each row's robust window, plus
    # one untouched Gaussian control row (row 3).
    super_weights = {
        (0, 17): 0.8,
        (0, 90): -0.7,
        (1, 3): 1.2,
        (2, 64): -0.9,
        (4, 0): 0.6,
        (4, 127): 0.5,
        (5, 100): -1.5,
    }
    for (row, col), value in super_weights.items():
        block[row, col] = value

    smoothed, scale_factor = smooth_block(
        block,
        Fallback(strategy=FallbackStrategy.RTN, threshold=True, smooth=SmoothMAD(k=2.75)),
        group_size=128,
    )
    assert scale_factor is None

    # The fixture has to reach the old clamp: every super weight is many robust
    # sigmas outside its row's window.
    median = block.median(dim=1, keepdim=True).values
    mad = (block - median).abs().median(dim=1, keepdim=False).values * 1.4826
    for (row, col), value in super_weights.items():
        assert abs(value - median[row, 0].item()) > 5.0 * 2.75 * mad[row].item()
        original = block[row, col].item()
        assert smoothed[row, col].item() == original, (row, col, smoothed[row, col].item(), original)

    # No element may move by more than half of one 4-bit step of its row's
    # range, which is the grid's own rounding error.
    span = (block.amax(dim=1) - block.amin(dim=1)).unsqueeze(1)
    moved = (smoothed - block).abs()
    assert torch.all(moved <= 0.5 * span / 15.0 + 1e-12), (moved / (span / 15.0)).max().item()

    # Control: an ordinary Gaussian row is still trimmed, so the bound did not
    # simply disable the smoother.
    assert (smoothed[3] != block[3]).any()


def test_smooth_mad_bound_uses_the_callers_grid_width():
    """The trim bound must follow the quantization step the caller will fit.

    A fixed 4-bit bound would let an 8-bit grid clip ten times more than its
    own rounding error. ``smooth_block`` therefore takes the caller's ``maxq``
    and uses the same step (``range / maxq``) the quantizer will fit.
    """

    torch.manual_seed(0)
    block = torch.randn(4, 128) * 0.02
    block[0, 17] = 0.8
    fallback = Fallback(strategy=FallbackStrategy.RTN, threshold=True, smooth=SmoothMAD(k=2.75))

    four_bit, _ = smooth_block(block, fallback, group_size=128, maxq=15)
    eight_bit, _ = smooth_block(block, fallback, group_size=128, maxq=255)

    assert four_bit[0, 17].item() == block[0, 17].item()
    assert eight_bit[0, 17].item() == block[0, 17].item()
    # The finer grid allows strictly fewer moves, and this fixture contains
    # near-tail values between the two bounds.
    changed_four = four_bit != block
    changed_eight = eight_bit != block
    assert (changed_eight <= changed_four).all()
    assert changed_eight.sum().item() < changed_four.sum().item()

    span = (block.amax(dim=1) - block.amin(dim=1)).unsqueeze(1)
    assert torch.all((eight_bit - block).abs() <= 0.5 * span / 255.0 + 1e-12)


def test_smooth_mad_preserves_outliers_through_the_fallback_quantizer():
    """The consumer must pass its grid width, not only the helper test it.

    ``smooth_block`` defaults to a 4-bit step for direct callers, so a unit
    test cannot prove the GPTQ/RTN fallback forwards ``2 ** bits - 1``. The
    dequantized super weight stays near the plain-RTN value instead of
    collapsing to the clamp window.
    """

    torch.manual_seed(0)
    weight = torch.randn(16, 128) * 0.02
    weight[0, 17] = 0.8

    plain = _fallback_quantize(weight, 128, FallbackStrategy.RTN)
    smoothed = _fallback_quantize(
        weight, 128, FallbackStrategy.RTN, smooth=SmoothMAD(k=2.75)
    )

    # The super weight survives; it is not replaced by the ~0.05 window edge.
    assert smoothed[0, 17].abs().item() > 0.5 * weight[0, 17].abs().item()
    # The bounded smoother is a small perturbation of plain RTN, not a
    # different grid.
    assert torch.allclose(smoothed[0, 17], plain[0, 17], rtol=0.1, atol=0.1)


class TestGPTQHessianSimilarity(unittest.TestCase):
    """
    This test verifies that Hessian-based GPTQ produces quantized weights
    that remain numerically close to RTN fallback, while still introducing
    minimal corrective differences.

    The test intentionally checks *similarity*, not equality.
    """

    def _run_test(self, device: str):
        torch.manual_seed(0)

        # Large dimensions are intentionally used to:
        # - avoid degenerate small-layer behavior
        # - amplify Hessian effects in a stable manner
        in_features = 1024
        out_features = 2048
        batch = 4
        seq = 16

        inp = torch.randn(batch, seq, in_features, device=device)
        linear = nn.Linear(in_features, out_features, bias=False).to(device)

        qcfg = QuantizeConfig(
            bits=4,
            group_size=128,
            fallback={"strategy": "rtn", "threshold": False},
        )

        # ============================================================
        # Hessian-based GPTQ (use_hessian = True)
        # ============================================================
        gptq_h = GPTQ(linear, qcfg)
        gptq_h.quantizer.configure(perchannel=True)
        gptq_h.fallback = False

        # Accumulate Hessian via the public API
        gptq_h.add_batch(inp, None)

        Q_h, scale_h, zero_h, gidx_h, *_ = gptq_h.quantize()

        # ============================================================
        # RTN fallback (use_hessian = False)
        # ============================================================
        qcfg.fallback={"strategy": "rtn", "threshold": True}
        gptq_r = GPTQ(linear, qcfg)
        gptq_r.quantizer.configure(perchannel=True)
        gptq_r.fallback = qcfg.fallback

        # IMPORTANT:
        # We intentionally do NOT call add_batch here,
        # so nsamples == 0 and the code falls back to RTN-style quantization.
        Q_r, scale_r, zero_r, gidx_r, *_ = gptq_r.quantize()

        # ============================================================
        # Assertions
        # ============================================================

        # ------------------------------------------------------------
        # 1. Quantized weights should remain numerically close
        #
        # GPTQ tries to stay very close to the RTN baseline while reducing
        # global error using Hessian-based correction. The RTN scale tensor
        # stores the uniform quantizer step size for each group; its mean
        # stands in for a single-bin width when we decide what counts as "close".
        # ------------------------------------------------------------
        quant_step = torch.mean(scale_r).item()
        self.assertGreater(quant_step, 0.0, msg="RTN-derived quantization step must be positive")

        close_mask = torch.isclose(Q_h, Q_r, atol=quant_step)
        close_ratio = close_mask.float().mean().item()

        self.assertGreater(
            close_ratio,
            0.95,
            msg="At least 95% of quantized values should stay within one average RTN quantization step",
        )

        # ------------------------------------------------------------
        # 2. Quantized weights must NOT be exactly identical
        #
        # At least some discrete corrections are expected when
        # Hessian-based error propagation is active.
        # ------------------------------------------------------------
        self.assertFalse(
            torch.equal(Q_h, Q_r),
            msg="Quantized weights should not be exactly identical",
        )

        self.assertGreater(
            torch.count_nonzero(Q_h != Q_r).item(),
            0,
            msg="At least one quantized element should differ due to Hessian correction",
        )

        # ------------------------------------------------------------
        # 3. Group indices must be identical
        #
        # Group assignment depends only on group_size and ordering,
        # and must NOT be affected by Hessian usage.
        # ------------------------------------------------------------
        self.assertTrue(
            torch.equal(gidx_h, gidx_r),
            msg="Group indices (g_idx) must be identical regardless of Hessian usage",
        )

        # ------------------------------------------------------------
        # 4. Scale tensors: shape must match and values must remain stable
        #
        # Scale is allowed to change slightly due to redistribution
        # of weights, but should remain within a small relative bound.
        # ------------------------------------------------------------
        self.assertEqual(scale_h.shape, scale_r.shape)
        self.assertEqual(zero_h.shape, zero_r.shape)

        scale_rel_diff = torch.mean(
            torch.abs(scale_h - scale_r) / scale_r
        ).item()

        self.assertLess(
            scale_rel_diff,
            0.05,
            msg="Relative scale deviation should remain below 5%",
        )

        # ------------------------------------------------------------
        # 5. Zero-points may shift slightly, but the shift must be bounded
        #
        # A bounded zero-point shift corresponds to less than one
        # quantization bin and is expected behavior.
        # ------------------------------------------------------------
        zero_diff = torch.mean(torch.abs(zero_h - zero_r)).item()

        self.assertLess(
            zero_diff * quant_step,
            quant_step,
            msg="Zero-point shift should correspond to less than one quantization bin",
        )

    def test_cpu(self):
        self._run_test("cpu")

    @unittest.skipIf(not torch.cuda.is_available(), "CUDA not available")
    def test_cuda(self):
        self._run_test("cuda")


class TestFailsafeConfig(unittest.TestCase):
    def test_fallback_none_round_trip(self):
        qcfg = QuantizeConfig(fallback=None)
        payload = qcfg.to_dict()

        self.assertIn("fallback", payload.get("meta", {}))
        self.assertIsNone(payload["meta"]["fallback"])

        loaded = QuantizeConfig.from_quant_config(payload)
        self.assertIsNone(loaded.fallback)

######## test_fallback_awq.py ########

def _dummy_prepare_dataset(
        *,
        calibration_dataset,
        calibration_dataset_concat_size,
        calibration_dataset_sort,
        batch_size,
        calibration_concat_separator=None,
):
    return calibration_dataset


class _DummyProgressBar:
    def title(self, _):
        return self

    def subtitle(self, _):
        return self

    def draw(self):
        return None


def test_awq_fallback_falls_back_to_rtn_when_no_activations(monkeypatch):
    model = nn.Module()
    model.linear = nn.Linear(8, 8, bias=False)

    gptq_model = SimpleNamespace(model=model, lm_head=None, quant_region_timer=None)

    qcfg = QuantizeConfig(
        bits=4,
        group_size=-1,
        fallback={"strategy": "rtn", "threshold": "1.0%"},
        format=FORMAT.GEMM,
        method=METHOD.AWQ,
    )
    processor = _StubAWQProcessor(
        qcfg=qcfg,
    )
    processor.pb = _DummyProgressBar()

    named = NamedModule(model.linear, name="linear", full_name="linear", layer_index=0)
    processor.preprocess(named, fallback=qcfg.fallback)

    calls = {}

    def fake_pack(self, nm):
        calls["called"] = True
        calls["name"] = nm.full_name
        nm.state["wq"] = nm.module.weight.detach().clone()

    processor.pack_module = types.MethodType(fake_pack, processor)

    processor.process(named)

    processor.submodule_finalize(named, gptq_model)

    layer_state = processor._get_layer_state(0)

    assert calls.get("called") is True
    assert calls.get("name") == "linear"
    assert layer_state.quantized is True
    assert "wq" in named.state

######### test_fallback_strategies.py #############


def _fallback_quantize(
        weights: torch.Tensor,
        group_size: int,
        strategy: FallbackStrategy,
        *,
        bits: int = 4,
        sym: bool = False,
        smooth=None,
) -> torch.Tensor:
    module = torch.nn.Linear(weights.shape[1], weights.shape[0], bias=False)
    module = module.to(device=weights.device, dtype=weights.dtype)
    with torch.no_grad():
        module.weight.copy_(weights)

    qcfg = QuantizeConfig(
        bits=bits,
        group_size=group_size,
        sym=sym,
        fallback=Fallback(strategy=strategy, smooth=smooth),
        offload=OffloadConfig(enabled=False),
    )
    gptq = GPTQ(module=module, qcfg=qcfg)
    gptq.quantizer.configure(perchannel=True)
    dequant, *_ = gptq._fallback_quantize(strategy, blocksize=group_size)
    return dequant


@pytest.mark.parametrize(
    "strategy",
    [
        FallbackStrategy.MIDPOINT,
        FallbackStrategy.MEAN,
        FallbackStrategy.MEDIAN,
        FallbackStrategy.STDCLIP,
    ],
)
@pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16])
def test_fallback_sanitizes_zero_scale_before_low_precision_division(
        monkeypatch, strategy, dtype
):
    weights = torch.tensor(
        [
            [0.0] * 8,
            [1.0] * 8,
            [-1.0] * 8,
            [0.5] * 8,
        ],
        dtype=dtype,
    )
    module = nn.Linear(weights.shape[1], weights.shape[0], bias=False).to(dtype)
    with torch.no_grad():
        module.weight.copy_(weights)

    qcfg = QuantizeConfig(
        bits=4,
        group_size=4,
        sym=False,
        fallback=Fallback(strategy=strategy),
        offload=OffloadConfig(enabled=False),
    )
    gptq = GPTQ(module=module, qcfg=qcfg)
    gptq.quantizer.configure(perchannel=True)

    def clone_preserving_dtype(self, copy=True, device=None):
        return self.module.weight.data.to(copy=copy, device=device)

    monkeypatch.setattr(GPTQ, "clone_module", clone_preserving_dtype)

    quantized, scale, zero, *_ = gptq._fallback_quantize(
        strategy, blocksize=4, target_device=torch.device("cpu")
    )

    assert quantized.dtype == dtype
    assert torch.isfinite(quantized).all()
    assert torch.isfinite(scale).all()
    assert torch.isfinite(zero).all()
    assert (scale != 0).all()


def _scenarios():
    torch.manual_seed(0)
    base = torch.randn(8, 32)
    return {
        "centered_pos": base * 0.1 + 2.5,      # cluster away from zero
        "zero_centered": base * 0.1,           # symmetric around zero
        "pos_lean": base * 0.05 + 0.5,         # small positive leaning
        "neg_lean": base * 0.05 - 0.5,         # small negative leaning
        "wide_range": base * 2.5,              # wider spread / outliers
        "uniform": torch.linspace(-1, 1, 32).repeat(8, 1),  # evenly spread
    }


def _assert_fallback_bounds(
        label: str,
        weights: torch.Tensor,
        group_size: int,
        rtn_err: float,
        midpoint_err: float,
        mean_err: float,
        median_err: float,
        std_err: float,
        asym_err: float,
) -> None:
    for name, err in (
            ("rtn", rtn_err),
            ("midpoint", midpoint_err),
            ("mean", mean_err),
            ("median", median_err),
            ("stdclip", std_err),
            ("asym", asym_err),
    ):
        assert math.isfinite(err), f"{label}, group={group_size}: {name}_err is not finite ({err})"

    # Every strategy fits a range that includes zero, so a one-sided group uses
    # the same representable grid as RTN instead of being shifted by roughly its
    # group minimum. The former "one-sided is at least 5x worse than RTN" floor
    # encoded that group-offset bug (fixed for #3978).
    ceiling = rtn_err * 3.0
    assert midpoint_err <= ceiling, f"{label}, group={group_size}: midpoint_err={midpoint_err}, rtn_err={rtn_err}"
    assert mean_err <= ceiling, f"{label}, group={group_size}: mean_err={mean_err}, rtn_err={rtn_err}"
    assert median_err <= ceiling, f"{label}, group={group_size}: median_err={median_err}, rtn_err={rtn_err}"
    assert std_err <= ceiling, f"{label}, group={group_size}: std_err={std_err}, rtn_err={rtn_err}"
    assert asym_err <= ceiling, f"{label}, group={group_size}: asym_err={asym_err}, rtn_err={rtn_err}"


def _assert_finite_errors(label: str, group_size: int, errors: dict) -> None:
    for name, err in errors.items():
        assert math.isfinite(err), f"{label}, group={group_size}: {name} err is not finite ({err})"


def _assert_percentile_smoother_matches_reference(device: str) -> None:
    torch.manual_seed(0)
    block = torch.randn(64, 128, device=device, dtype=torch.float32)

    percentile = Fallback(smooth=SmoothPercentile(percentile=99.0))
    percentile_out, _ = smooth_block(block, percentile, group_size=128)
    percentile_ref_threshold = torch.quantile(block.abs(), 0.99, dim=1, keepdim=True)
    percentile_ref = torch.clamp(block, -percentile_ref_threshold, percentile_ref_threshold)
    torch.testing.assert_close(percentile_out, percentile_ref, atol=1e-5, rtol=1e-5)

    asym = Fallback(smooth=SmoothPercentileAsymmetric(low=0.5, high=99.5))
    asym_out, _ = smooth_block(block, asym, group_size=128)
    asym_lo = torch.quantile(block, 0.005, dim=1, keepdim=True)
    asym_hi = torch.quantile(block, 0.995, dim=1, keepdim=True)
    asym_ref = torch.max(torch.min(block, asym_hi), asym_lo)
    torch.testing.assert_close(asym_out, asym_ref, atol=1e-5, rtol=1e-5)

    log = Fallback(smooth=SmoothLog(percentile=99.0, mu=8.0))
    log_out, _ = smooth_block(block, log, group_size=128)
    log_mu = math.log1p(8.0)
    log_vals = torch.log1p(block.abs() * 8.0) / log_mu
    log_threshold = torch.quantile(log_vals, 0.99, dim=1, keepdim=True)
    log_linear_threshold = torch.expm1(log_threshold * log_mu) / 8.0
    log_ref = torch.clamp(block, -log_linear_threshold, log_linear_threshold)
    torch.testing.assert_close(log_out, log_ref, atol=1e-5, rtol=1e-5)


def test_percentile_smoothers_match_quantile_reference_cpu():
    _assert_percentile_smoother_matches_reference("cpu")


@unittest.skipIf(not torch.cuda.is_available(), "CUDA not available")
def test_percentile_smoothers_match_quantile_reference_cuda():
    _assert_percentile_smoother_matches_reference("cuda")


def test_midpoint_vs_rtn_across_distributions():
    scenarios = _scenarios()
    rows = _collect_synthetic_rows(scenarios)
    for scenario_name, group_size, rtn_err, midpoint_err, mean_err, median_err, std_err, asym_err in rows:
        weights = scenarios[scenario_name]
        _assert_fallback_bounds(
            scenario_name,
            weights,
            group_size,
            rtn_err,
            midpoint_err,
            mean_err,
            median_err,
            std_err,
            asym_err,
        )


def _load_weight_slice(model_dir: str, tensor_name: str, *, max_rows: int = 256, max_cols: int = 256) -> torch.Tensor:
    from safetensors import safe_open

    shards = sorted(glob(os.path.join(model_dir, "model-*.safetensors")))
    if not shards:
        raise FileNotFoundError(f"No safetensor shards found under {model_dir}")

    for shard_path in shards:
        with safe_open(shard_path, framework="pt", device="cpu") as f:
            if tensor_name in f.keys():
                tensor = f.get_tensor(tensor_name)
                return tensor[:max_rows, :max_cols].clone()
    raise FileNotFoundError(f"Tensor `{tensor_name}` not found in {model_dir}")


def test_midpoint_vs_rtn_on_qwen3_real_weights():
    model_dir = "/monster/data/model/Qwen3-30B-A3B"
    if not os.path.isdir(model_dir):
        import pytest
        pytest.skip(f"Model path missing: {model_dir}")

    targets = [
        "model.layers.0.mlp.experts.10.up_proj.weight",
        "model.layers.0.mlp.experts.10.down_proj.weight",
        "model.layers.0.mlp.experts.10.gate_proj.weight",
    ]
    group_sizes = (32, 64, 128)
    rows = []
    rows_mad = []

    for name in targets:
        try:
            w = _load_weight_slice(model_dir, name, max_rows=256, max_cols=256)
        except FileNotFoundError:
            import pytest
            pytest.skip(f"Tensor `{name}` not found in model shards at {model_dir}")

        for group_size in group_sizes:
            rtn = _fallback_quantize(w, group_size, FallbackStrategy.RTN)
            mid = _fallback_quantize(w, group_size, FallbackStrategy.MIDPOINT)
            mean_c = _fallback_quantize(w, group_size, FallbackStrategy.MEAN)
            median_c = _fallback_quantize(w, group_size, FallbackStrategy.MEDIAN)
            std_c = _fallback_quantize(w, group_size, FallbackStrategy.STDCLIP)
            asym_c = _fallback_quantize(
                w,
                group_size,
                FallbackStrategy.MIDPOINT,
                smooth=SmoothPercentileAsymmetric(low=0.5, high=99.5),
            )

            rtn_err = torch.mean((w - rtn).abs()).item()
            mid_err = torch.mean((w - mid).abs()).item()
            mean_err = torch.mean((w - mean_c).abs()).item()
            median_err = torch.mean((w - median_c).abs()).item()
            std_err = torch.mean((w - std_c).abs()).item()
            asym_err = torch.mean((w - asym_c).abs()).item()
            _assert_fallback_bounds(
                name,
                w,
                group_size,
                rtn_err,
                mid_err,
                mean_err,
                median_err,
                std_err,
                asym_err,
            )
            rows.append((name, group_size, rtn_err, mid_err, mean_err, median_err, std_err, asym_err))

            rtn_mad = _fallback_quantize(w, group_size, FallbackStrategy.RTN, smooth=SmoothMAD())
            mid_mad = _fallback_quantize(w, group_size, FallbackStrategy.MIDPOINT, smooth=SmoothMAD())
            mean_mad = _fallback_quantize(w, group_size, FallbackStrategy.MEAN, smooth=SmoothMAD())
            median_mad = _fallback_quantize(w, group_size, FallbackStrategy.MEDIAN, smooth=SmoothMAD())
            std_mad = _fallback_quantize(w, group_size, FallbackStrategy.STDCLIP, smooth=SmoothMAD())

            rtn_mad_err = torch.mean((w - rtn_mad).abs()).item()
            mid_mad_err = torch.mean((w - mid_mad).abs()).item()
            mean_mad_err = torch.mean((w - mean_mad).abs()).item()
            median_mad_err = torch.mean((w - median_mad).abs()).item()
            std_mad_err = torch.mean((w - std_mad).abs()).item()
            _assert_finite_errors(
                f"{name} (mad)",
                group_size,
                {
                    "rtn_mad": rtn_mad_err,
                    "mid_mad": mid_mad_err,
                    "mean_mad": mean_mad_err,
                    "median_mad": median_mad_err,
                    "stdclip_mad": std_mad_err,
                },
            )
            rows_mad.append(
                (
                    name,
                    group_size,
                    rtn_mad_err,
                    mid_mad_err,
                    mean_mad_err,
                    median_mad_err,
                    std_mad_err,
                )
            )

    scenarios = _scenarios()
    synthetic_rows = _collect_synthetic_rows(scenarios)
    combined = [("synthetic:" + s, gs, re, me, mne, mde, se, ae) for s, gs, re, me, mne, mde, se, ae in synthetic_rows]
    combined += [("real:" + m, gs, re, me, mne, mde, se, ae) for m, gs, re, me, mne, mde, se, ae in rows]
    native_map = {
        (name, group_size): {
            "rtn": rtn_err,
            "mid": mid_err,
            "mean": mean_err,
            "median": median_err,
            "std": std_err,
        }
        for name, group_size, rtn_err, mid_err, mean_err, median_err, std_err, _ in rows
    }

    header = "+-------------------------------+------------+---------+--------------+--------------+--------------+--------------+--------------+"
    try:
        from logbar import LogBar

        cols = LogBar.shared().columns(
            cols=[
                {"label": "case", "width": "fit"},
                {"label": "group_size", "width": "fit"},
                {"label": "rtn_err", "width": "fit"},
                {"label": "mid_err", "width": "fit"},
                {"label": "mean_err", "width": "fit"},
                {"label": "median_err", "width": "fit"},
                {"label": "stdclip_err", "width": "fit"},
                {"label": "asym_err", "width": "fit"},
            ],
            padding=1,
        )
        cols.info.header()
        for label, gs, rtn_err, mid_err, mean_err, median_err, std_err, asym_err in combined:
            errors = {
                "rtn": rtn_err,
                "mid": mid_err,
                "mean": mean_err,
                "median": median_err,
                "std": std_err,
                "asym": asym_err,
            }
            sorted_methods = sorted(errors.items(), key=lambda kv: kv[1])
            palette = ["\033[32m", "\033[33m", "\033[35m", "\033[34m", "\033[36m", "\033[31m"]
            color_map = {name: palette[min(idx, len(palette) - 1)] for idx, (name, _) in enumerate(sorted_methods)}
            reset = "\033[0m"
            cols.info(
                label,
                str(gs),
                f"{color_map['rtn']}{rtn_err:.5f}{reset}",
                f"{color_map['mid']}{mid_err:.5f}{reset}",
                f"{color_map['mean']}{mean_err:.5f}{reset}",
                f"{color_map['median']}{median_err:.5f}{reset}",
                f"{color_map['std']}{std_err:.5f}{reset}",
                f"{color_map['asym']}{asym_err:.5f}{reset}",
            )
        cols.info.header()
    except Exception:
        print(header)
        print("| case                          | group_size | rtn_err | midpoint_err | mean_err     | median_err   | stdclip_err  | asym_err     |")
        print(header)
        for label, gs, rtn_err, mid_err, mean_err, median_err, std_err, asym_err in combined:
            print(f"| {label:29} | {gs:10d} | {rtn_err:7.5f} | {mid_err:12.5f} | {mean_err:12.5f} | {median_err:12.5f} | {std_err:12.5f} | {asym_err:12.5f} |")
        print(header)

    if rows_mad:
        mad_header = (
            "+-------------------------------+------------+-------------+-------------+-------------+-------------+"
            "-------------+-------------+-------------+-------------+-------------+-------------+-------------+"
        )
        try:
            from logbar import LogBar

            cols = LogBar.shared().columns(
                cols=[
                    {"label": "case (mad)", "width": "fit"},
                    {"label": "group_size", "width": "fit"},
                    {"label": "rtn_mad", "width": "fit"},
                    {"label": "rtn_vs", "width": "fit"},
                    {"label": "mid_mad", "width": "fit"},
                    {"label": "mid_vs", "width": "fit"},
                    {"label": "mean_mad", "width": "fit"},
                    {"label": "mean_vs", "width": "fit"},
                    {"label": "median_mad", "width": "fit"},
                    {"label": "median_vs", "width": "fit"},
                    {"label": "stdclip_mad", "width": "fit"},
                    {"label": "stdclip_vs", "width": "fit"},
                ],
                padding=1,
            )
            cols.info.header()
            for label, gs, rtn_err, mid_err, mean_err, median_err, std_err in rows_mad:
                errors = {
                    "rtn": rtn_err,
                    "mid": mid_err,
                    "mean": mean_err,
                    "median": median_err,
                    "std": std_err,
                }
                sorted_methods = sorted(errors.items(), key=lambda kv: kv[1])
                palette = ["\033[32m", "\033[33m", "\033[35m", "\033[34m", "\033[36m", "\033[31m"]
                color_map = {name: palette[min(idx, len(palette) - 1)] for idx, (name, _) in enumerate(sorted_methods)}
                reset = "\033[0m"
                native = native_map.get((label, gs), {})
                deltas = {
                    "rtn": rtn_err - native.get("rtn", rtn_err),
                    "mid": mid_err - native.get("mid", mid_err),
                    "mean": mean_err - native.get("mean", mean_err),
                    "median": median_err - native.get("median", median_err),
                    "std": std_err - native.get("std", std_err),
                }
                def _color_delta(value: float) -> str:
                    if value > 0:
                        return f"\033[31m{value:+.5f}\033[0m"
                    if value < 0:
                        return f"\033[32m{value:+.5f}\033[0m"
                    return f"{value:+.5f}"

                cols.info(
                    f"mad:{label}",
                    str(gs),
                    f"{color_map['rtn']}{rtn_err:.5f}{reset}",
                    _color_delta(deltas["rtn"]),
                    f"{color_map['mid']}{mid_err:.5f}{reset}",
                    _color_delta(deltas["mid"]),
                    f"{color_map['mean']}{mean_err:.5f}{reset}",
                    _color_delta(deltas["mean"]),
                    f"{color_map['median']}{median_err:.5f}{reset}",
                    _color_delta(deltas["median"]),
                    f"{color_map['std']}{std_err:.5f}{reset}",
                    _color_delta(deltas["std"]),
                )
            cols.info.header()
        except Exception:
            print(mad_header)
            print(
                "| case (mad)                   | group_size | rtn_mad     | rtn_vs      | mid_mad     | mid_vs      | mean_mad    | mean_vs     |"
                " median_mad  | median_vs   | stdclip_mad | stdclip_vs  |"
            )
            print(mad_header)
            for label, gs, rtn_err, mid_err, mean_err, median_err, std_err in rows_mad:
                native = native_map.get((label, gs), {})
                deltas = {
                    "rtn": rtn_err - native.get("rtn", rtn_err),
                    "mid": mid_err - native.get("mid", mid_err),
                    "mean": mean_err - native.get("mean", mean_err),
                    "median": median_err - native.get("median", median_err),
                    "std": std_err - native.get("std", std_err),
                }
                def _color_delta_plain(value: float) -> str:
                    if value > 0:
                        return f"\033[31m{value:+.5f}\033[0m"
                    if value < 0:
                        return f"\033[32m{value:+.5f}\033[0m"
                    return f"{value:+.5f}"

                print(
                    f"| mad:{label:24} | {gs:10d} | {rtn_err:11.5f} | {_color_delta_plain(deltas['rtn']):11} |"
                    f" {mid_err:11.5f} | {_color_delta_plain(deltas['mid']):11} | {mean_err:11.5f} |"
                    f" {_color_delta_plain(deltas['mean']):11} | {median_err:11.5f} | {_color_delta_plain(deltas['median']):11} |"
                    f" {std_err:11.5f} | {_color_delta_plain(deltas['std']):11} |"
                )
            print(mad_header)


def _collect_synthetic_rows(scenarios=None):
    if scenarios is None:
        scenarios = _scenarios()
    rows = []
    for scenario_name, weights in scenarios.items():
        for group_size in (16, 32, 64, 128):
            rtn = _fallback_quantize(weights, group_size, FallbackStrategy.RTN)
            midpoint = _fallback_quantize(weights, group_size, FallbackStrategy.MIDPOINT)
            mean_centered = _fallback_quantize(weights, group_size, FallbackStrategy.MEAN)
            median_centered = _fallback_quantize(weights, group_size, FallbackStrategy.MEDIAN)
            std_clip = _fallback_quantize(weights, group_size, FallbackStrategy.STDCLIP)
            asym_clip = _fallback_quantize(
                weights,
                group_size,
                FallbackStrategy.MIDPOINT,
                smooth=SmoothPercentileAsymmetric(low=0.5, high=99.5),
            )

            rtn_err = torch.mean((weights - rtn).abs()).item()
            midpoint_err = torch.mean((weights - midpoint).abs()).item()
            mean_err = torch.mean((weights - mean_centered).abs()).item()
            median_err = torch.mean((weights - median_centered).abs()).item()
            std_err = torch.mean((weights - std_clip).abs()).item()
            asym_err = torch.mean((weights - asym_clip).abs()).item()
            rows.append((scenario_name, group_size, rtn_err, midpoint_err, mean_err, median_err, std_err, asym_err))
    return rows



######### test_fallback_thresholds.py #############


def test_should_use_fallback_parses_numeric_and_percent():
    assert should_use_fallback(True, observed_samples=0, expected_total_samples=100)
    assert not should_use_fallback(True, observed_samples=1, expected_total_samples=100)

    assert should_use_fallback("10", observed_samples=5, expected_total_samples=100)
    assert not should_use_fallback("10", observed_samples=11, expected_total_samples=100)

    assert should_use_fallback("10%", observed_samples=8, expected_total_samples=90)
    assert should_use_fallback("10%", observed_samples=10, expected_total_samples=200)


@pytest.mark.parametrize("threshold", ["0.5%%", "nonsense", "%", "1x", "   "])
def test_should_use_fallback_rejects_malformed_threshold(threshold):
    with pytest.raises(ValueError, match="Invalid fallback threshold"):
        should_use_fallback(threshold, observed_samples=0, expected_total_samples=100)


@pytest.mark.parametrize("threshold", [None, False, 0, 0.0, "", "0"])
def test_should_use_fallback_keeps_disabled_thresholds(threshold):
    assert not should_use_fallback(threshold, observed_samples=0, expected_total_samples=100)


@pytest.mark.parametrize("threshold", [" 10 ", "1e1", "10 %", " 10 % "])
def test_should_use_fallback_accepts_padded_and_exponent_thresholds(threshold):
    assert should_use_fallback(threshold, observed_samples=9, expected_total_samples=100)
    assert not should_use_fallback(threshold, observed_samples=11, expected_total_samples=100)


def test_gptq_fallback_threshold_triggers_rtn_when_samples_below_percent():
    torch.manual_seed(0)
    layer = nn.Linear(8, 8, bias=False)

    qcfg = QuantizeConfig(bits=4, group_size=4, fallback="75%")
    gptq = GPTQ(layer, qcfg)
    gptq.fallback = qcfg.fallback
    gptq.expected_nsamples = 4  # pretend we expected 4 token rows
    gptq.quantizer.configure(perchannel=True)

    # Capture only a single token worth of activations (< 75% of expected total)
    inp = torch.randn(1, 1, 8)
    gptq.add_batch(inp, None)

    Q, _, _, _, _, avg_loss, _, nsamples = gptq.quantize(blocksize=4)

    assert nsamples == 1
    assert avg_loss.startswith("fallback(rtn): ")
    assert (Q - layer.weight.data).abs().mean().item() == pytest.approx(0.0120230, abs=1e-7)


@pytest.mark.parametrize("device", ["cpu"] + [f"cuda:{i}" for i in range(torch.cuda.device_count())])
@pytest.mark.parametrize("strategy", list(FallbackStrategy))
@pytest.mark.parametrize("smoothing", [None, "mse", "row", "col"])
@pytest.mark.parametrize("sym", [False, True])
def test_fallback_near_dead_scale_survives_smoothing_and_packing(device, strategy, smoothing, sym):
    from gptqmodel.nn_modules.qlinear import _scales_for_storage
    from gptqmodel.nn_modules.qlinear.torch import TorchLinear
    from gptqmodel.quantization.config import SmoothMSE, SmoothRowCol

    smooth = (SmoothMSE() if smoothing == "mse" else
              SmoothRowCol(axis=smoothing) if smoothing in ("row", "col") else None)
    module = nn.Linear(128, 32, bias=False, device=device)
    with torch.no_grad():
        module.weight.copy_(torch.linspace(-0.8, 0.9, 128, device=device).repeat(32, 1) * 2.0**-24)
    config = QuantizeConfig(bits=4, group_size=128, sym=sym,
                            fallback=Fallback(strategy=strategy, smooth=smooth), offload=OffloadConfig(enabled=False))
    task = GPTQ(module, config)
    task.quantizer.configure(perchannel=True)
    quantized, scale, zero, groups, *_ = task._fallback_quantize(strategy, blocksize=128)

    # Independent FP64 fallback math in the original weight domain. Each range
    # is narrower than one scale step, even after std clipping; every MSE
    # candidate has the same floored scale and affine zero point for this case.
    source = module.weight.detach().double()
    expected_scale = torch.full_like(scale, 2.0**-24, dtype=torch.float64)
    if smoothing == "mse" or strategy == FallbackStrategy.RTN:
        expected_zero = (-source.amin(1, keepdim=True) / expected_scale).round()
    elif strategy == FallbackStrategy.STDCLIP:
        lo = source.mean(1, keepdim=True) - 3 * source.std(1, keepdim=True, unbiased=False)
        expected_zero = (-lo / expected_scale).round().clamp(0, 15)
    else:
        if strategy == FallbackStrategy.MIDPOINT:
            lo = source.amin(1, keepdim=True)
            hi = source.amax(1, keepdim=True)
        elif strategy == FallbackStrategy.MEAN:
            center = source.mean(1, keepdim=True)
            dev = (source - center).abs().amax(1, keepdim=True).clamp(min=1e-8)
            lo, hi = center - dev, center + dev
        else:
            center = source.median(1, keepdim=True).values
            dev = (source - center).abs().amax(1, keepdim=True).clamp(min=1e-8)
            lo, hi = center - dev, center + dev
        # The fitted range includes zero, so a group that does not cross zero
        # keeps a representable zero point instead of clamping to a boundary.
        lo = torch.minimum(lo, torch.zeros_like(lo))
        hi = torch.maximum(hi, torch.zeros_like(hi))
        expected_zero = (-lo / expected_scale).round().clamp(0, 15)
    if sym:
        # Every symmetric kernel assumes zero == 2 ** (bits - 1); the fallback
        # fits the zero-centered ``[-max|x|, max|x|]`` range for all strategies
        # instead of the asymmetric endpoints used above.
        expected_zero = torch.full_like(expected_scale, 8)
    if smoothing == "mse" or strategy != FallbackStrategy.RTN:
        codes = (source / expected_scale + expected_zero).round().clamp(0, 15)
    else:
        codes = ((source / expected_scale).round() + expected_zero).clamp(0, 15)
    expected = (codes - expected_zero) * expected_scale
    torch.testing.assert_close(scale.double(), expected_scale, rtol=1e-6, atol=0)
    torch.testing.assert_close(zero.double(), expected_zero, rtol=0, atol=0)
    torch.testing.assert_close(quantized.double(), expected, rtol=1e-6, atol=0)
    assert torch.all(_scales_for_storage(scale, name="fallback.scales") > 0)

    with torch.no_grad():
        module.weight.copy_(quantized)
    packed = TorchLinear(bits=4, group_size=128, sym=sym, desc_act=False,
                         in_features=128, out_features=32, bias=False)
    if device == "cpu":
        packed.pack_block(module, scale, zero, groups, workers=1)
    else:
        packed.pack_gpu(module, scale, zero, groups, device=torch.device(device))

    def reference_words(values):
        values = values.long().cpu().reshape(values.shape[0], -1, 8)
        return sum(values[..., i] << (4 * i) for i in range(8)).to(torch.int32)

    assert torch.equal(packed.qweight.cpu(), reference_words(codes).T)
    assert torch.equal(packed.qzeros.cpu(), reference_words(expected_zero.T))
