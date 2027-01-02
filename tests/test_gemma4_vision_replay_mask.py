# SPDX-License-Identifier: Apache-2.0
# GPU=-1

"""Text calibration remains causal under Gemma 4's vision attention policy."""

import pytest
import torch

from gptqmodel import BACKEND, CalibrationConfig, DtypeConfig, GPTQModel, OffloadConfig, QuantizeConfig
from gptqmodel.models.base import _LAYER_TYPE_REPLAY_KWARGS_KEY
from gptqmodel.models.definitions.gemma3 import Gemma3QModel
from gptqmodel.models.ports.native.gemma3.configuration_gemma3 import Gemma3TextConfig
from gptqmodel.models.ports.runtime import ALL_ATTN_FUNCTIONS, BatchFeature
from gptqmodel.nn_modules.qlinear import BaseQuantLinear
from gptqmodel.utils.load_policy import PlacementConfig
from gptqmodel_torch.attention import softcapped_eager_attn
from tests.tiny_tokenizer import write_tiny_tokenizer


def _text_model(unified, policy, layer_types=None):
    if unified:
        from gptqmodel.models.ports.native.gemma4_unified.configuration_gemma4_unified import (
            Gemma4UnifiedConfig as Config,
        )
        from gptqmodel.models.ports.native.gemma4_unified.modeling_gemma4_unified import (
            Gemma4UnifiedForConditionalGeneration as Model,
        )
    else:
        from gptqmodel.models.ports.native.gemma4.configuration_gemma4 import Gemma4Config as Config
        from gptqmodel.models.ports.native.gemma4.modeling_gemma4 import Gemma4ForConditionalGeneration as Model

    resolved_layer_types = list(layer_types or ["sliding_attention", "full_attention"])
    text_config = {
        "vocab_size": 64, "hidden_size": 32, "intermediate_size": 32,
        "num_hidden_layers": len(resolved_layer_types),
        "num_attention_heads": 2, "num_key_value_heads": 1, "head_dim": 16,
        "max_position_embeddings": 64, "sliding_window": 4,
        "layer_types": resolved_layer_types,
        "pad_token_id": 0, "bos_token_id": 1, "eos_token_id": 2, "use_bidirectional_attention": policy,
    }
    if not unified:
        text_config["hidden_size_per_layer_input"] = 0
    torch.manual_seed(0)
    return Model(Config(text_config=text_config, vision_config=None, audio_config=None)).eval()


def _expected_gemma4_visibility(
    *,
    seq_len: int,
    layer_type: str,
    sliding_window: int,
    unified: bool,
    padding_mask: torch.Tensor | None = None,
    mm_token_type_ids: torch.Tensor | None = None,
) -> torch.Tensor:
    query = torch.arange(seq_len)[:, None]
    key = torch.arange(seq_len)[None, :]
    allowed = key <= query
    if layer_type == "sliding_attention":
        allowed = allowed & (query - key < sliding_window)
    if mm_token_type_ids is not None:
        token_types = mm_token_type_ids[0]
        vision = (token_types == 1) | (token_types == 2)
        starts = vision & ~torch.nn.functional.pad(vision[:-1], (1, 0))
        groups = (starts.long().cumsum(-1) - 1).masked_fill(~vision, -1)
        same_group = (groups[:, None] >= 0) & (groups[:, None] == groups[None, :])
        if unified:
            allowed = allowed | same_group
        elif layer_type == "sliding_attention":
            allowed = allowed | (same_group & (query - key < sliding_window))
    if padding_mask is not None:
        allowed = allowed & padding_mask[0].bool()[None, :]
    return allowed


def _load_gemma4_for_replay(tmp_path, unified, implementation, layer_types=None):
    source = tmp_path / "source"
    _text_model(unified, "vision", layer_types=layer_types).save(source)
    write_tiny_tokenizer(source, vocab_size=64)
    qmodel = GPTQModel.load(
        str(source),
        quantization=QuantizeConfig(
            bits=4, group_size=16, desc_act=False, placement=PlacementConfig(device="cpu"), offload=OffloadConfig(enabled=False),
        ),
        dtypes=DtypeConfig(compute=torch.float32),
    )
    qmodel.model.set_attn_implementation(implementation)
    return qmodel


def _attach_visibility_hooks(qmodel, implementation):
    layers = qmodel.model.model.language_model.layers
    visible = {layer.self_attn.layer_idx: [] for layer in layers}

    def record_attn(module, args):
        length = args[0].shape[1]
        # Uniform scores and identity values expose every visible token, without
        # confusing underflow in the model's logits with masked attention.
        query = torch.zeros(1, 2, length, length)
        key = torch.zeros(1, 1, length, length)
        value = torch.eye(length)[None, None]
        attend = ALL_ATTN_FUNCTIONS.get_interface(implementation, softcapped_eager_attn)
        output, _ = attend(module, query, key, value, args[2], scaling=1.0, dropout=0.0)
        visible[module.layer_idx].append((output > 0).transpose(1, 2).detach().cpu())

    handles = [layer.self_attn.register_forward_pre_hook(record_attn) for layer in layers]
    return visible, handles


def _assert_visibility(actual, expected, padding_mask=None):
    # Check every head and query; skip all-masked padded query rows so softmax NaN
    # cannot turn a masked padding row into a spurious failure.
    if padding_mask is not None:
        valid_q = padding_mask[0].bool()
        actual = actual[:, :, valid_q, :]
        expected = expected[valid_q, :]
    assert torch.equal(actual, expected.expand_as(actual))


@pytest.mark.parametrize("unified", [False, True], ids=["gemma4", "gemma4_unified"])
@pytest.mark.parametrize("implementation", ["eager", "sdpa"])
@pytest.mark.parametrize("padded", [False, True], ids=["dense", "padded"])
@pytest.mark.parametrize(
    "layer_types",
    [
        ["sliding_attention", "full_attention"],
        ["full_attention", "sliding_attention", "full_attention"],
    ],
    ids=["sliding_first", "full_first"],
)
def test_quantize_preserves_text_attention_visibility(
    tmp_path, unified, implementation, padded, layer_types
):
    qmodel = _load_gemma4_for_replay(tmp_path, unified, implementation, layer_types=layer_types)
    visible, handles = _attach_visibility_hooks(qmodel, implementation)
    ids = torch.arange(3, 15).unsqueeze(0)
    attention_mask = torch.ones_like(ids)
    if padded:
        attention_mask[0, :2] = 0
        dataset = [BatchFeature({"input_ids": ids, "attention_mask": attention_mask})]
        qmodel.prepare_dataset = lambda calibration_dataset, **_: list(calibration_dataset)
    else:
        dataset = [{"input_ids": ids[0].tolist(), "attention_mask": attention_mask[0].tolist()}]
    try:
        with torch.no_grad():
            qmodel.model(input_ids=ids, attention_mask=attention_mask, use_cache=False)
        native = {index: records.pop() for index, records in visible.items()}
        qmodel.quantize(
            CalibrationConfig(
                dataset=dataset,
                batch_size=1, min_length=1,
            ),
            backend=BACKEND.GPTQ_TORCH,
        )
    finally:
        for handle in handles:
            handle.remove()

    assert qmodel.quantized
    assert any(isinstance(module, BaseQuantLinear) for module in qmodel.model.modules())
    for index, layer_type in enumerate(qmodel.model.config.text_config.layer_types):
        assert visible[index], f"No calibration attention observed for layer {index}"
        expected = _expected_gemma4_visibility(
            seq_len=ids.shape[1],
            layer_type=layer_type,
            sliding_window=4,
            unified=unified,
            padding_mask=attention_mask if padded else None,
        )
        _assert_visibility(native[index], expected, padding_mask=attention_mask if padded else None)
        for actual in visible[index]:
            _assert_visibility(actual, expected, padding_mask=attention_mask if padded else None)


@pytest.mark.parametrize("unified", [False, True], ids=["gemma4", "gemma4_unified"])
@pytest.mark.parametrize("implementation", ["eager", "sdpa"])
def test_quantize_preserves_multimodal_attention_visibility(tmp_path, unified, implementation):
    qmodel = _load_gemma4_for_replay(
        tmp_path,
        unified,
        implementation,
        layer_types=["sliding_attention", "full_attention"],
    )
    visible, handles = _attach_visibility_hooks(qmodel, implementation)
    mm_token_type_ids = torch.tensor(
        [[0, 1, 1, 1, 1, 1, 0, 0, 1, 1, 1, 1, 0, 0]], dtype=torch.long
    )
    seq_len = mm_token_type_ids.shape[1]
    ids = torch.arange(3, 3 + seq_len).unsqueeze(0)
    attention_mask = torch.ones_like(ids)
    batch = BatchFeature(
        {
            "input_ids": ids,
            "attention_mask": attention_mask,
            "mm_token_type_ids": mm_token_type_ids,
        }
    )
    qmodel.prepare_dataset = lambda calibration_dataset, **_: list(calibration_dataset)
    try:
        with torch.no_grad():
            qmodel.model(**batch, use_cache=False)
        native = {index: records.pop() for index, records in visible.items()}
        qmodel.quantize(
            CalibrationConfig(
                dataset=[batch],
                batch_size=1,
                min_length=1,
            ),
            backend=BACKEND.GPTQ_TORCH,
        )
    finally:
        for handle in handles:
            handle.remove()

    assert qmodel.quantized
    for index, layer_type in enumerate(qmodel.model.config.text_config.layer_types):
        assert visible[index], f"No calibration attention observed for layer {index}"
        expected = _expected_gemma4_visibility(
            seq_len=seq_len,
            layer_type=layer_type,
            sliding_window=4,
            unified=unified,
            mm_token_type_ids=mm_token_type_ids,
        )
        # Future key inside the same span (q=1, k=4)
        assert bool(expected[1, 4]) is (unified or layer_type == "sliding_attention")
        # Future key across spans (q=2, k=9)
        assert bool(expected[2, 9]) is False
        # Past key outside the sliding window inside the same span (q=5, k=1)
        assert bool(expected[5, 1]) is (unified or layer_type == "full_attention")
        # Past key outside the sliding window across spans (q=9, k=2)
        assert bool(expected[9, 2]) is (layer_type == "full_attention")
        # Text future keys remain causal for both ports
        assert bool(expected[6, 7]) is False
        assert bool(expected[12, 13]) is False

        _assert_visibility(native[index], expected)
        for actual in visible[index]:
            _assert_visibility(actual, expected)


@pytest.mark.parametrize("unified", [False, True], ids=["gemma4", "gemma4_unified"])
def test_quantize_multibatch_different_padding_and_explicit_implicit_transition(tmp_path, unified):
    layer_types = ["full_attention", "sliding_attention", "full_attention"]
    qmodel = _load_gemma4_for_replay(tmp_path, unified, "sdpa", layer_types=layer_types)
    visible, handles = _attach_visibility_hooks(qmodel, "sdpa")
    captured_entries = []
    original_capture = qmodel.capture_layer_type_replay_kwargs

    def record_capture(*args, **kwargs):
        result = original_capture(*args, **kwargs)
        entry = result.get(_LAYER_TYPE_REPLAY_KWARGS_KEY)
        if entry is not None:
            captured_entries.append(entry)
        return result

    qmodel.capture_layer_type_replay_kwargs = record_capture
    ids = torch.arange(3, 15).unsqueeze(0)
    masks = [
        torch.ones(1, 12, dtype=torch.long),
        torch.tensor([[0, 0, 0, 1, 1, 1, 1, 1, 1, 1, 1, 1]], dtype=torch.long),
    ]
    batches = [BatchFeature({"input_ids": ids, "attention_mask": mask}) for mask in masks]
    native = []
    qmodel.prepare_dataset = lambda calibration_dataset, **_: list(calibration_dataset)
    try:
        with torch.no_grad():
            for batch in batches:
                qmodel.model(**batch, use_cache=False)
                native.append({index: records.pop() for index, records in visible.items()})
        qmodel.quantize(
            CalibrationConfig(
                dataset=batches,
                batch_size=1,
                min_length=1,
                sort=None,
            ),
            backend=BACKEND.GPTQ_TORCH,
        )
    finally:
        for handle in handles:
            handle.remove()

    assert qmodel.quantized
    assert qmodel._layer_type_replay_source is None
    assert len(captured_entries) == 2
    for entry in captured_entries:
        assert len(entry["by_type"]) == 2
        assert set(entry["by_type"]) == {"full_attention", "sliding_attention"}
    # Batch 0 is unpadded: full_attention uses implicit None while sliding_attention is explicit.
    assert captured_entries[0]["by_type"]["full_attention"]["attention_mask"] is None
    assert torch.is_tensor(captured_entries[0]["by_type"]["sliding_attention"]["attention_mask"])
    # Batch 1 is left-padded: both patterns materialize explicit masks.
    assert torch.is_tensor(captured_entries[1]["by_type"]["full_attention"]["attention_mask"])
    assert torch.is_tensor(captured_entries[1]["by_type"]["sliding_attention"]["attention_mask"])

    for index, layer_type in enumerate(qmodel.model.config.text_config.layer_types):
        assert visible[index], f"No calibration attention observed for layer {index}"
        expected_by_batch = [
            _expected_gemma4_visibility(
                seq_len=ids.shape[1],
                layer_type=layer_type,
                sliding_window=4,
                unified=unified,
                padding_mask=masks[0] if batch_idx == 0 else masks[1],
            )
            for batch_idx in range(2)
        ]
        # Native check for each batch with its exact padding mask.
        _assert_visibility(native[0][index], expected_by_batch[0])
        _assert_visibility(native[1][index], expected_by_batch[1], padding_mask=masks[1])

        valid_q_b1 = masks[1][0].bool()
        hits = [0, 0]
        for actual in visible[index]:
            matches_b0 = torch.equal(actual, expected_by_batch[0].expand_as(actual))
            matches_b1 = torch.equal(
                actual[:, :, valid_q_b1, :],
                expected_by_batch[1][valid_q_b1, :].expand_as(actual[:, :, valid_q_b1, :]),
            )
            assert matches_b0 ^ matches_b1, (index, layer_type, matches_b0, matches_b1)
            hits[0 if matches_b0 else 1] += 1
        assert hits[0] >= 1 and hits[1] >= 1 and hits[0] == hits[1], (index, hits)


@pytest.mark.parametrize("policy,padded", [
    (False, False), (True, False), (None, False), ("absent", False), ("all", False), (True, True),
])
def test_all_boolean_and_disabled_replay_policies_are_unchanged(policy, padded):
    config = _text_model(False, "all").config.text_config if policy == "all" else Gemma3TextConfig(hidden_size=16)
    config.sliding_window = 2
    config.resolved_attn = "eager"
    if policy == "absent":
        del config.use_bidirectional_attention
    else:
        config.use_bidirectional_attention = policy
    padding = torch.ones(1, 6, dtype=torch.long)
    if padded:
        padding[0, :2] = 0
    positions = torch.arange(6)
    query, key = positions[:, None], positions[None, :]
    qmodel = object.__new__(Gemma3QModel)
    for layer_type in ("sliding_attention", "full_attention"):
        mask = qmodel._build_layer_type_attn_mask(
            config, layer_type, torch.zeros(1, 6, 16), padding, positions.unsqueeze(0)
        )
        bidirectional = policy is True or policy == "all"
        expected = torch.ones(6, 6, dtype=torch.bool) if bidirectional else key <= query
        if layer_type == "sliding_attention":
            expected = expected & ((query - key).abs() <= 2 if bidirectional else query - key < 2)
        expected = expected & padding.bool()
        allowed = mask if mask.dtype == torch.bool else mask == 0
        assert torch.equal(allowed, expected[None, None])


@pytest.mark.parametrize("unified", [False, True])
def test_vision_group_scope_is_independent_of_checkpoint_alias(unified):
    from gptqmodel.models.ports.native.gemma4_unified.modeling_gemma4_unified import resolve_gemma4_attn_masks

    config = _text_model(unified, "vision").config
    states = torch.zeros(1, 5, 32)
    ids = torch.tensor([[0, 1, 1, 1, 0]])
    positions = torch.arange(5).unsqueeze(0)
    masks = resolve_gemma4_attn_masks(config, states, None, position_ids=positions, mm_token_type_ids=ids)
    config.model_type = "alias"
    config.text_config.model_type = "alias"
    actual = resolve_gemma4_attn_masks(config, states, None, position_ids=positions, mm_token_type_ids=ids)
    torch.testing.assert_close(actual, masks)
    assert config.text_config.local_only_vision_bidirectionality is not unified
