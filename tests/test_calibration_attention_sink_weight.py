# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0

"""`AttentionSinkConfig.weight`.

Every later token attends to the BOS attention sink. ``AttentionSinkConfig.exclude``
drops the sink rows from the calibration statistics (issue #4393); this option
keeps them in the GPTQ Hessian with a larger row weight instead, so GPTQ fits
the sink outputs more closely. These tests pin:

* the config contract and the resolution against the model default;
* the per-batch row weights (padding, a mid-row BOS, a batch and a tokenizer
  without BOS), the keep-mask (unchanged with padding, the full grid without)
  and the unchanged token total;
* that processors without support refuse the option;
* the GPTQ Hessian against a float64 oracle for every row-aligned capture
  layout (``[B, S, H]``, flattened ``[B*S, H]``, MLA ``[B, 1, S, H]``), with and
  without padding, and weight 1 for natively routed expert rows;
* an end-to-end CPU quantization and its checkpoint provenance record.
"""

import threading
from types import SimpleNamespace

import pytest
import torch
import torch.nn as nn
from tokenizers import Tokenizer, models, pre_tokenizers, trainers
from transformers import LlamaConfig, LlamaForCausalLM, PreTrainedTokenizerFast

from gptqmodel import GPTQModel
from gptqmodel.looper.g2ptq_processor import G2PTQProcessor
from gptqmodel.looper.gptq_processor import GPTQProcessor
from gptqmodel.looper.loop_processor import LoopProcessor
from gptqmodel.looper.module_looper import ModuleLooper
from gptqmodel.looper.twla_processor import TwlaProcessor
from gptqmodel.models.base import resolve_calibration_attention_sinks
from gptqmodel.models.definitions.llama import LlamaQModel
from gptqmodel.quantization.config import (
    META_FIELD_CALIBRATION_ATTENTION_SINK_WEIGHT,
    AttentionSinkConfig,
    AWQConfig,
    CalibrationConfig,
    GPTQConfig,
    QuantizeConfig,
)
from gptqmodel.quantization.gptq import GPTQ
from gptqmodel.utils.attn_mask import sink_token_positions


BOS = 7
HIDDEN = 8
WEIGHT = 16.0
SINKS = ((0, 0), (1, 2), (2, 2))  # leading BOS (right pad), leading BOS (left pad), mid-row BOS
LLAMA3 = SimpleNamespace(rope_parameters={"rope_type": "llama3", "factor": 32.0})


def _identity_prepare(calibration_dataset, **_kwargs):
    return calibration_dataset


def _batch():
    input_ids = torch.tensor(
        [
            [BOS, 11, 12, 13, 0],
            [0, 0, BOS, 21, 22],
            [31, 32, BOS, 34, 35],
        ]
    )
    attention_mask = torch.tensor(
        [
            [1, 1, 1, 1, 0],
            [0, 0, 1, 1, 1],
            [1, 1, 1, 1, 1],
        ]
    )
    return input_ids, attention_mask


def _expected_weights() -> torch.Tensor:
    weights = torch.ones(3, 5)
    for row, column in SINKS:
        weights[row, column] = WEIGHT
    return weights


class _Supported(LoopProcessor):
    supports_attention_sink_weight = True

    def name(self) -> str:
        return "sink-weight-test"


class _Unsupported(LoopProcessor):
    def name(self) -> str:
        return "sink-weight-unsupported"


def _loop_processor(cls=_Supported, *, weight=WEIGHT, exclude=None, token_ids=None, bos_token_id=BOS):
    input_ids, attention_mask = _batch()
    dataset = [
        {"input_ids": input_ids, "attention_mask": attention_mask},
        {"input_ids": torch.tensor([[4, 5, 6]]), "attention_mask": torch.tensor([[1, 1, 1]])},
    ]
    return cls(
        tokenizer=SimpleNamespace(bos_token_id=bos_token_id),
        qcfg=QuantizeConfig(bits=4, group_size=8),
        calibration=CalibrationConfig(
            dataset=dataset,
            attention_sink=AttentionSinkConfig(exclude=exclude, weight=weight, token_ids=token_ids),
        ).bind(_identity_prepare),
    )


# --------------------------------------------------------------------------
# Config and resolution
# --------------------------------------------------------------------------


@pytest.mark.parametrize("value", [True, "64", [64.0]])
def test_weight_type_is_checked(value):
    with pytest.raises(TypeError, match="weight"):
        AttentionSinkConfig(weight=value)


@pytest.mark.parametrize("value", [1, "exclude"])
def test_exclude_type_is_checked(value):
    with pytest.raises(TypeError, match="exclude"):
        AttentionSinkConfig(exclude=value)


@pytest.mark.parametrize("value", [0, 0.0, -1.0, float("nan"), float("inf")])
def test_weight_must_be_finite_and_positive(value):
    with pytest.raises(ValueError, match="finite and positive"):
        AttentionSinkConfig(weight=value)


def test_weight_and_exclusion_are_exclusive():
    with pytest.raises(ValueError, match="cannot be combined"):
        AttentionSinkConfig(weight=WEIGHT, exclude=True)
    config = AttentionSinkConfig(weight=64, exclude=False)
    assert config.weight == 64
    assert CalibrationConfig(attention_sink=config).attention_sink == config


def test_calibration_rejects_the_old_flat_fields():
    with pytest.raises(TypeError, match="attention_sink_weight"):
        CalibrationConfig(attention_sink_weight=WEIGHT)
    with pytest.raises(TypeError, match="exclude_attention_sinks"):
        CalibrationConfig(exclude_attention_sinks=True)


def test_weight_turns_off_the_model_default_exclusion():
    gptq = GPTQConfig(bits=4, group_size=128)
    default = resolve_calibration_attention_sinks(LlamaQModel, gptq, CalibrationConfig(), LLAMA3)
    assert default.attention_sink.exclude is True
    weighted = resolve_calibration_attention_sinks(
        LlamaQModel,
        gptq,
        CalibrationConfig(attention_sink=AttentionSinkConfig(weight=WEIGHT)),
        LLAMA3,
    )
    assert weighted.attention_sink.exclude is False
    assert weighted.attention_sink.weight == WEIGHT


def test_weight_is_refused_outside_gptq():
    with pytest.raises(ValueError, match="calibrated GPTQ only; it is not supported with method `awq`"):
        resolve_calibration_attention_sinks(
            LlamaQModel,
            AWQConfig(bits=4, group_size=128),
            CalibrationConfig(attention_sink=AttentionSinkConfig(weight=WEIGHT)),
            LLAMA3,
        )


@pytest.mark.parametrize(
    ("token_ids", "error", "match"),
    [
        ([], ValueError, "must not be empty"),
        ([-1], ValueError, "non-negative"),
        ((True,), TypeError, "ints"),
        (("64",), TypeError, "ints"),
        ("64", TypeError, "sequence"),
        (64, TypeError, "sequence"),
    ],
)
def test_token_ids_validation(token_ids, error, match):
    with pytest.raises(error, match=match):
        AttentionSinkConfig(weight=WEIGHT, token_ids=token_ids)


def test_token_ids_require_a_policy():
    with pytest.raises(ValueError, match="requires an explicit exclude or weight policy"):
        AttentionSinkConfig(token_ids=(11,))


def test_token_ids_are_normalized_and_deduplicated():
    config = AttentionSinkConfig(weight=WEIGHT, token_ids=[11, 11, 21])
    assert config.token_ids == (11, 21)


def test_custom_token_ids_keep_the_model_default_off():
    gptq = GPTQConfig(bits=4, group_size=128)
    weighted = resolve_calibration_attention_sinks(
        LlamaQModel,
        gptq,
        CalibrationConfig(attention_sink=AttentionSinkConfig(weight=WEIGHT, token_ids=(11,))),
        LLAMA3,
    )
    assert weighted.attention_sink.exclude is False
    assert weighted.attention_sink.token_ids == (11,)
    excluded = resolve_calibration_attention_sinks(
        LlamaQModel,
        gptq,
        CalibrationConfig(attention_sink=AttentionSinkConfig(exclude=True, token_ids=(11,))),
        LLAMA3,
    )
    assert excluded.attention_sink.exclude is True


# --------------------------------------------------------------------------
# Row weights
# --------------------------------------------------------------------------


def test_sink_token_positions_selects_every_requested_token():
    input_ids, attention_mask = _batch()
    positions = sink_token_positions(input_ids, attention_mask, (11, 21))
    assert positions is not None
    assert torch.nonzero(positions).tolist() == [[0, 1], [1, 3]]
    assert sink_token_positions(input_ids, attention_mask, (99,)) is None


def test_row_weights_follow_explicit_token_ids():
    processor = _loop_processor(token_ids=(11, 21))
    expected = torch.ones(3, 5)
    expected[0, 1] = WEIGHT
    expected[1, 3] = WEIGHT
    torch.testing.assert_close(processor.calibration_row_weights(0), expected)


def test_exclusion_drops_explicit_token_ids_not_bos():
    processor = _loop_processor(weight=None, exclude=True, token_ids=(11,))
    assert processor.total_calibration_tokens == 14
    padding = _batch()[1].bool()
    keep = processor.calibration_keep_mask(padding, batch_index=0, layer_input=[torch.zeros(3, 5, HIDDEN)])
    assert bool(keep[0, 0])  # BOS is kept
    assert not bool(keep[0, 1])  # selected token is dropped


def test_row_weights_mark_every_attended_bos():
    processor = _loop_processor()
    # Weighting keeps every attended row: 4 + 3 + 5 in batch 0, 3 in batch 1.
    assert processor.total_calibration_tokens == 15
    torch.testing.assert_close(processor.calibration_row_weights(0), _expected_weights())
    assert processor.calibration_row_weights(1) is None  # no BOS in this batch
    # With padding, the keep-mask is the padding mask, object for object.
    padding = _batch()[1].bool()
    keep = processor.calibration_keep_mask(padding, batch_index=0, layer_input=[torch.zeros(3, 5, HIDDEN)])
    assert keep is padding


def test_unpadded_weighted_batch_gets_the_full_grid_mask():
    processor = _loop_processor()
    keep = processor.calibration_keep_mask(None, batch_index=0, layer_input=[torch.zeros(3, 5, HIDDEN)])
    assert keep.dtype == torch.bool and keep.shape == (3, 5) and bool(keep.all())
    # No BOS in the batch, or a replayed grid that does not match (VLM expansion): unchanged.
    assert processor.calibration_keep_mask(None, batch_index=1, layer_input=[torch.zeros(1, 3, HIDDEN)]) is None
    assert processor.calibration_keep_mask(None, batch_index=0, layer_input=[torch.zeros(3, 7, HIDDEN)]) is None
    assert _loop_processor(weight=None).calibration_keep_mask(
        None, batch_index=0, layer_input=[torch.zeros(3, 5, HIDDEN)]
    ) is None


def test_no_row_weights_without_the_option_or_a_bos_token():
    off = _loop_processor(weight=None)
    assert off.attention_sink_positions is None
    assert off.calibration_row_weights(0) is None
    no_bos = _loop_processor(bos_token_id=None)
    assert no_bos.total_calibration_tokens == 15
    assert no_bos.calibration_row_weights(0) is None


def test_processors_without_support_refuse_the_weight():
    with pytest.raises(ValueError, match="does not support AttentionSinkConfig.weight"):
        _loop_processor(cls=_Unsupported)
    assert _loop_processor(cls=_Unsupported, weight=None).calibration_row_weights(0) is None
    assert GPTQProcessor.supports_attention_sink_weight is True
    assert G2PTQProcessor.supports_attention_sink_weight is False
    assert TwlaProcessor.supports_attention_sink_weight is False


# --------------------------------------------------------------------------
# GPTQ Hessian
# --------------------------------------------------------------------------


def _inputs() -> torch.Tensor:
    torch.manual_seed(0)
    x = torch.randn(3, 5, HIDDEN, dtype=torch.float32)
    for row, column in SINKS:
        x[row, column] *= 300.0  # the sinks dominate, as in a real model
    return x


def _linear() -> nn.Linear:
    torch.manual_seed(1)
    return nn.Linear(HIDDEN, 4, bias=False, dtype=torch.float32).eval()


def _gptq_processor(task: GPTQ, weight=WEIGHT) -> GPTQProcessor:
    processor = object.__new__(GPTQProcessor)
    processor.calibration = CalibrationConfig(attention_sink=AttentionSinkConfig(weight=weight))
    processor.tokenizer = SimpleNamespace(bos_token_id=BOS)
    input_ids, attention_mask = _batch()
    processor.attention_sink_positions = processor._compute_attention_sink_positions(
        [{"input_ids": input_ids, "attention_mask": attention_mask}], BOS
    )[0]
    processor._batch_tls = SimpleNamespace(index=0)
    processor._routed_sink_weight_warned = False
    processor.lock = threading.Lock()
    processor.tasks = {"proj": task}
    processor.qcfg = task.qcfg
    return processor


def _weighted_oracle(rows: torch.Tensor, weights: torch.Tensor) -> torch.Tensor:
    rows64, weights64 = rows.to(torch.float64), weights.to(torch.float64)
    return (2.0 * (rows64 * weights64[:, None]).T @ rows64 / rows64.shape[0]).to(torch.float32)


def _capture(x: torch.Tensor, *, padded: bool, layout: str, weight=WEIGHT) -> GPTQ:
    """Run one calibration batch through the GPTQ capture hook as the looper binds it."""

    layer = _linear()
    task = GPTQ(layer, qcfg=QuantizeConfig(bits=4, group_size=4))
    processor = _gptq_processor(task, weight)
    padding = _batch()[1].bool() if padded else None
    keep = processor.calibration_keep_mask(padding, batch_index=0, layer_input=[x])
    ModuleLooper.__new__(ModuleLooper)._set_processor_mask(processor, keep, padding_mask=padding)
    captured = {"grid": x, "flattened": x.reshape(-1, HIDDEN), "mla": x.unsqueeze(1)}[layout]
    processor.pre_process_fwd_hook("proj")(layer, (captured,), None)
    return task


@pytest.mark.parametrize("layout", ["grid", "flattened", "mla"])
@pytest.mark.parametrize("padded", [True, False], ids=["padded", "unpadded"])
def test_gptq_hessian_weights_the_sink_rows(layout, padded):
    x = _inputs()
    task = _capture(x, padded=padded, layout=layout)
    rows = _batch()[1].bool() if padded else torch.ones(3, 5, dtype=torch.bool)
    assert task.nsamples == int(rows.sum())
    expected = _weighted_oracle(x[rows], _expected_weights()[rows])
    torch.testing.assert_close(task.finalize_hessian(), expected, rtol=1e-5, atol=1e-5)


def test_weight_one_matches_the_unweighted_hessian():
    x = _inputs()
    padding = _batch()[1].bool()
    weighted = _capture(x, padded=True, layout="grid", weight=1.0).finalize_hessian()
    expected = _weighted_oracle(x[padding], torch.ones(int(padding.sum())))
    torch.testing.assert_close(weighted, expected, rtol=1e-5, atol=1e-5)


def test_routed_expert_rows_keep_weight_one():
    layer = _linear()
    task = GPTQ(layer, qcfg=QuantizeConfig(bits=4, group_size=4))
    processor = _gptq_processor(task)
    x = _inputs()
    keep = processor.calibration_keep_mask(None, batch_index=0, layer_input=[x])
    ModuleLooper.__new__(ModuleLooper)._set_processor_mask(processor, keep, padding_mask=None)
    routed = x.reshape(-1, HIDDEN)[:7]  # router-selected rows: not a sequence grid
    processor.pre_process_fwd_hook("proj")(layer, (routed,), None)

    assert processor._routed_sink_weight_warned is True
    expected = _weighted_oracle(routed, torch.ones(7))
    torch.testing.assert_close(task.finalize_hessian(), expected, rtol=1e-5, atol=1e-5)


# --------------------------------------------------------------------------
# End to end
# --------------------------------------------------------------------------


@pytest.fixture(scope="module")
def tiny_llama_bos_dir(tmp_path_factory) -> str:
    torch.manual_seed(0)
    config = LlamaConfig(
        vocab_size=128,
        hidden_size=64,
        intermediate_size=96,
        num_hidden_layers=2,
        num_attention_heads=4,
        num_key_value_heads=2,
        max_position_embeddings=128,
        bos_token_id=0,
    )
    path = tmp_path_factory.mktemp("tiny_llama_sink_weight")
    LlamaForCausalLM(config).save_pretrained(path)
    specials = ["<s>", "</s>", "<unk>", "<pad>"]
    tok = Tokenizer(models.WordLevel(unk_token="<unk>"))
    tok.pre_tokenizer = pre_tokenizers.Whitespace()
    tok.add_special_tokens(specials)
    tok.train_from_iterator(
        ["the quick brown fox jumps over the lazy dog"] * 20,
        trainer=trainers.WordLevelTrainer(special_tokens=specials, vocab_size=128),
    )
    PreTrainedTokenizerFast(tokenizer_object=tok, bos_token="<s>", pad_token="<pad>").save_pretrained(path)
    return str(path)


def _quantize(path, weight, stale_meta=False):
    model = GPTQModel.load(path, QuantizeConfig(bits=4, group_size=32), device="cpu")
    assert model.tokenizer.bos_token_id == 0
    if stale_meta:
        model.quantize_config.meta_set(key=META_FIELD_CALIBRATION_ATTENTION_SINK_WEIGHT, value=2.0)
    # Every row starts with BOS (id 0); 12 rows of 16 tokens.
    rows = [{"input_ids": [0] + [4 + (index + step) % 60 for step in range(15)]} for index in range(12)]
    model.quantize(
        CalibrationConfig(
            dataset=rows,
            batch_size=4,
            attention_sink=AttentionSinkConfig(weight=weight),
        )
    )
    assert model.quantized
    return model


def test_provenance_meta_round_trips():
    qcfg = GPTQConfig(bits=4, group_size=128)
    qcfg.meta_set(key=META_FIELD_CALIBRATION_ATTENTION_SINK_WEIGHT, value=WEIGHT)
    payload = qcfg.to_dict()
    assert payload["meta"][META_FIELD_CALIBRATION_ATTENTION_SINK_WEIGHT] == WEIGHT
    restored = GPTQConfig.from_quant_config(payload)
    assert restored.meta_get(META_FIELD_CALIBRATION_ATTENTION_SINK_WEIGHT) == WEIGHT
    default_payload = GPTQConfig(bits=4, group_size=128).to_dict()
    assert META_FIELD_CALIBRATION_ATTENTION_SINK_WEIGHT not in default_payload.get("meta", {})


def test_quantize_end_to_end_weights_the_sinks_and_records_provenance(tiny_llama_bos_dir, tmp_path, monkeypatch):
    # Spy: the unpadded batches must take the all-True grid mask, so the weights reach the Hessian.
    grid_masks = []
    keep_mask = LoopProcessor.calibration_keep_mask

    def spy(self, *args, **kwargs):
        mask = keep_mask(self, *args, **kwargs)
        if isinstance(mask, torch.Tensor) and mask.dtype == torch.bool and bool(mask.all()):
            grid_masks.append(tuple(mask.shape))
        return mask

    monkeypatch.setattr(LoopProcessor, "calibration_keep_mask", spy)
    weighted = _quantize(tiny_llama_bos_dir, WEIGHT)
    assert grid_masks and all(shape[1] == 16 for shape in grid_masks)
    monkeypatch.undo()
    assert weighted.quantize_config.meta_get(META_FIELD_CALIBRATION_ATTENTION_SINK_WEIGHT) == WEIGHT
    plain = _quantize(tiny_llama_bos_dir, None, stale_meta=True)
    assert META_FIELD_CALIBRATION_ATTENTION_SINK_WEIGHT not in (plain.quantize_config.meta or {})

    weighted_q = {k: v for k, v in weighted.model.state_dict().items() if k.endswith("qweight")}
    plain_q = {k: v for k, v in plain.model.state_dict().items() if k.endswith("qweight")}
    assert weighted_q and weighted_q.keys() == plain_q.keys()
    assert any(not torch.equal(weighted_q[k], plain_q[k]) for k in weighted_q)

    weighted.save(str(tmp_path))
    reloaded = GPTQModel.load(str(tmp_path), device="cpu")
    assert reloaded.quantize_config.meta_get(META_FIELD_CALIBRATION_ATTENTION_SINK_WEIGHT) == WEIGHT
    with torch.inference_mode():
        assert torch.isfinite(reloaded.model(input_ids=torch.tensor([[0, 4, 5, 6]])).logits).all()
