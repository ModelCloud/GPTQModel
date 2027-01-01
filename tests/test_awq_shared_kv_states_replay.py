# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0

"""AWQ replay must give KV-shared Gemma consumers a usable shared KV state.

Gemma 3n / Gemma 4 / Gemma 4-Unified mark the decoder tail as KV-sharing: the
last non-sharing layer of each attention type projects K/V and stores it in
``shared_kv_states``; the tail layers own no K/V projections and read
``shared_kv_states[layer_type]``. AWQ captures only the first decoder layer's
kwargs, so the captured dict is the empty (or last-batch) state. Replaying a
consumer attention with it raised ``KeyError: 'sliding_attention'`` (or
broadcast another sample's K/V).

These tests drive the definition's ``awq_module_replay_inputs`` hook with the
packed capture the AWQ processor builds, and require the consumer to receive
the producer's K/V for exactly those rows.
"""

import json
from pathlib import Path

import pytest
import torch
from torch import nn
from transformers.cache_utils import KVSharingDict

from gptqmodel import OffloadConfig
from gptqmodel.models.definitions.gemma3n import Gemma3nTextQModel
from gptqmodel.models.definitions.gemma4 import (
    Gemma4ForConditionalGenerationGPTQ,
    Gemma4TextQModel,
)
from gptqmodel.models.definitions.gemma4_unified import Gemma4UnifiedTextQModel
from gptqmodel.models.ports.native.gemma3n.configuration_gemma3n import Gemma3nTextConfig
from gptqmodel.models.ports.native.gemma3n.modeling_gemma3n import Gemma3nForCausalLM
from gptqmodel.models.ports.native.gemma4.configuration_gemma4 import Gemma4TextConfig
from gptqmodel.models.ports.native.gemma4.modeling_gemma4 import Gemma4ForCausalLM
from gptqmodel.models.ports.native.gemma4_unified.configuration_gemma4_unified import (
    Gemma4UnifiedTextConfig,
)
from gptqmodel.models.ports.native.gemma4_unified.modeling_gemma4_unified import (
    Gemma4UnifiedForCausalLM,
)
from gptqmodel.quantization.awq.quantize.scale import apply_scale
from gptqmodel.quantization.awq.utils.module import get_op_name
from gptqmodel.utils.load_policy import PlacementConfig


GEMMA3N_LAYER_TYPES = [
    "sliding_attention",
    "full_attention",
    "sliding_attention",
    "full_attention",
    "sliding_attention",
    "full_attention",
]
GEMMA4_LAYER_TYPES = ["sliding_attention", "full_attention"] * 2
ROWS = 8


def _tiny_gemma3n():
    config = Gemma3nTextConfig(
        vocab_size=64,
        vocab_size_per_layer_input=64,
        hidden_size=32,
        intermediate_size=48,
        num_hidden_layers=6,
        num_attention_heads=2,
        num_key_value_heads=1,
        head_dim=16,
        sliding_window=4,
        layer_types=GEMMA3N_LAYER_TYPES,
        num_kv_shared_layers=2,
        hidden_size_per_layer_input=16,
        altup_num_inputs=2,
        laurel_rank=8,
        attn_implementation="eager",
    )
    torch.manual_seed(0)
    return Gemma3nForCausalLM(config).eval()


def _tiny_gemma4():
    config = Gemma4TextConfig(
        vocab_size=64,
        hidden_size=32,
        intermediate_size=64,
        num_hidden_layers=4,
        num_attention_heads=2,
        num_key_value_heads=1,
        num_global_key_value_heads=1,
        head_dim=16,
        global_head_dim=16,
        layer_types=GEMMA4_LAYER_TYPES,
        sliding_window=4,
        num_kv_shared_layers=2,
        hidden_size_per_layer_input=0,
        attn_implementation="eager",
    )
    torch.manual_seed(0)
    return Gemma4ForCausalLM(config).eval()


def _tiny_gemma4_unified():
    config = Gemma4UnifiedTextConfig(
        vocab_size=64,
        hidden_size=32,
        intermediate_size=64,
        num_hidden_layers=4,
        num_attention_heads=2,
        num_key_value_heads=1,
        head_dim=16,
        global_head_dim=16,
        num_global_key_value_heads=1,
        layer_types=GEMMA4_LAYER_TYPES,
        sliding_window=4,
        num_kv_shared_layers=2,
        attention_k_eq_v=False,
        attn_implementation="eager",
    )
    torch.manual_seed(0)
    return Gemma4UnifiedForCausalLM(config).eval()


def _tiny_gemma4_conditional_generation():
    from gptqmodel.models.ports.native.gemma4.configuration_gemma4 import (
        Gemma4AudioConfig,
        Gemma4Config,
    )
    from gptqmodel.models.ports.native.gemma4.modeling_gemma4 import (
        Gemma4ForConditionalGeneration,
    )

    fixture = json.loads(
        (
            Path(__file__).resolve().parent
            / "fixtures"
            / "ports"
            / "native_parity"
            / "gemma4.json"
        ).read_text()
    )
    text_payload = dict(fixture["config"]["text_config"])
    text_payload.update(
        num_hidden_layers=4,
        layer_types=GEMMA4_LAYER_TYPES,
        num_kv_shared_layers=2,
        enable_moe_block=False,
        num_experts=None,
        hidden_size=32,
        intermediate_size=32,
        num_attention_heads=2,
        num_key_value_heads=2,
        head_dim=16,
        per_layer_config={},
        max_position_embeddings=64,
        sliding_window=16,
    )
    audio_payload = dict(fixture["config"]["audio_config"])
    audio_payload.update(
        num_hidden_layers=1,
        hidden_size=32,
        num_attention_heads=2,
        output_proj_dims=32,
        subsampling_conv_channels=[16, 8],
        conv_kernel_size=3,
        attention_chunk_size=4,
        attention_context_left=5,
    )
    config = Gemma4Config(
        text_config=Gemma4TextConfig.from_dict(text_payload),
        audio_config=Gemma4AudioConfig.from_dict(audio_payload),
        vision_config=None,
    )
    config._attn_implementation = "eager"
    torch.manual_seed(0)
    return Gemma4ForConditionalGeneration(config).eval()


def _definition(definition_cls, model):
    definition = definition_cls.__new__(definition_cls)
    nn.Module.__init__(definition)
    definition.model = model
    return definition


def _causal_mask(seq_len, dtype):
    mask = torch.zeros(1, 1, seq_len, seq_len, dtype=dtype)
    mask.masked_fill_(
        torch.triu(torch.ones(seq_len, seq_len, dtype=torch.bool), diagonal=1),
        torch.finfo(dtype).min,
    )
    return mask


def _packed_capture(language_model, attention):
    """The capture boundary the AWQ processor replays: packed rows + stale kwargs."""

    x = torch.randn(1, ROWS, language_model.config.hidden_size)
    positions = torch.arange(ROWS, dtype=torch.long).unsqueeze(0)
    cos, sin = language_model.rotary_emb(x, positions, attention.layer_type)
    return x, {
        # The first-layer capture sees the forward's live dict before any
        # producer ran, so it is empty here.
        "shared_kv_states": {},
        "position_embeddings": (cos, sin),
        "position_ids": positions,
        "attention_mask": _causal_mask(ROWS, x.dtype),
    }


def _assert_consumer_replay_uses_producer_kv(
    definition_cls,
    model,
    language_model,
    consumer_idx,
    producer_idx,
):
    definition = _definition(definition_cls, model)
    attn = language_model.layers[consumer_idx].self_attn
    producer = language_model.layers[producer_idx].self_attn
    assert attn.is_kv_shared_layer
    assert producer.store_full_length_kv
    assert attn.layer_type == producer.layer_type

    x, captured = _packed_capture(language_model, attn)
    out_x, kwargs = definition.awq_module_replay_inputs(attn, x, captured)

    assert out_x is x
    # Before the fix this stayed the captured `{}` and the next line raised
    # `KeyError: '<layer_type>'`.
    output, _ = attn(x, **kwargs)
    assert output.shape == x.shape

    key, value = kwargs["shared_kv_states"][attn.layer_type]
    assert key.shape[-2] == ROWS
    assert value.shape[-2] == ROWS

    # The rebuilt state must be the producer's K/V for these rows, not a
    # fabricated or stale sample.
    reference = KVSharingDict()
    producer(
        x,
        position_embeddings=captured["position_embeddings"],
        attention_mask=captured["attention_mask"],
        shared_kv_states=reference,
    )
    ref_key, ref_value = reference[attn.layer_type]
    torch.testing.assert_close(key, ref_key)
    torch.testing.assert_close(value, ref_value)


@pytest.mark.parametrize(
    ("consumer_idx", "producer_idx"),
    [(4, 2), (5, 3)],
    ids=["sliding-consumer", "full-consumer"],
)
def test_gemma3n_consumer_replay_rebuilds_producer_kv(consumer_idx, producer_idx):
    model = _tiny_gemma3n()
    _assert_consumer_replay_uses_producer_kv(
        Gemma3nTextQModel, model, model.model, consumer_idx, producer_idx
    )


@pytest.mark.parametrize(
    ("consumer_idx", "producer_idx"),
    [(2, 0), (3, 1)],
    ids=["sliding-consumer", "full-consumer"],
)
def test_gemma4_consumer_replay_rebuilds_producer_kv(consumer_idx, producer_idx):
    model = _tiny_gemma4()
    _assert_consumer_replay_uses_producer_kv(
        Gemma4TextQModel, model, model.model, consumer_idx, producer_idx
    )


@pytest.mark.parametrize(
    ("consumer_idx", "producer_idx"),
    [(2, 0), (3, 1)],
    ids=["sliding-consumer", "full-consumer"],
)
def test_gemma4_unified_consumer_replay_rebuilds_producer_kv(
    consumer_idx, producer_idx
):
    model = _tiny_gemma4_unified()
    _assert_consumer_replay_uses_producer_kv(
        Gemma4UnifiedTextQModel, model, model.model, consumer_idx, producer_idx
    )


@pytest.mark.parametrize(
    ("consumer_idx", "producer_idx"),
    [(2, 0), (3, 1)],
    ids=["sliding-consumer", "full-consumer"],
)
def test_gemma4_composite_consumer_replay_rebuilds_producer_kv(
    consumer_idx, producer_idx
):
    model = _tiny_gemma4_conditional_generation()
    _assert_consumer_replay_uses_producer_kv(
        Gemma4ForConditionalGenerationGPTQ,
        model,
        model.model.language_model,
        consumer_idx,
        producer_idx,
    )


def _consumer_nodes(definition, model, consumer_idx):
    layer = model.model.layers[consumer_idx]
    hidden = model.config.hidden_size
    features = {
        "self_attn.q": torch.randn(4, hidden),
        "self_attn.out": torch.randn(4, hidden),
        "mlp.gate": torch.randn(4, hidden),
        "mlp.up": torch.randn(4, hidden),
        "mlp.down": torch.randn(4, model.config.intermediate_size),
    }
    return layer, definition.awq_get_modules_for_scaling(layer, features, {})


@pytest.mark.parametrize(
    ("definition_cls", "model_factory"),
    [(Gemma4TextQModel, _tiny_gemma4)],
    ids=["gemma4-text"],
)
def test_gemma4_consumer_fold_scores_only_the_norm_fed_projection(
    definition_cls, model_factory
):
    """The output projection reads the attention output, so it must not join the norm fold."""

    model = model_factory()
    definition = _definition(definition_cls, model)
    layer, nodes = _consumer_nodes(definition, model, 2)
    assert layer.self_attn.is_kv_shared_layer

    input_norm_nodes = [
        node for node in nodes if node.get("prev_op") is layer.input_layernorm
    ]
    assert len(input_norm_nodes) == 1
    node = input_norm_nodes[0]
    assert [get_op_name(layer, member) for member in node["layers"]] == [
        "self_attn.q"
    ]
    # Replaying the attention block needs the producer's K/V; scoring the
    # single norm-fed projection needs no cross-layer state.
    assert node["module2inspect"] is layer.self_attn.q


@pytest.mark.parametrize(
    ("definition_cls", "model_factory"),
    [(Gemma4TextQModel, _tiny_gemma4)],
    ids=["gemma4-text"],
)
def test_gemma4_consumer_fold_is_neutral(definition_cls, model_factory):
    """A non-uniform fold must leave the consumer decoder layer output unchanged."""

    model = model_factory()
    definition = _definition(definition_cls, model)
    layer, nodes = _consumer_nodes(definition, model, 2)
    node = next(
        node for node in nodes if node.get("prev_op") is layer.input_layernorm
    )

    x = torch.randn(1, ROWS, model.config.hidden_size)
    positions = torch.arange(ROWS, dtype=torch.long).unsqueeze(0)
    cos, sin = model.model.rotary_emb(x, positions, layer.self_attn.layer_type)
    mask = _causal_mask(ROWS, x.dtype)
    shared = KVSharingDict()
    model.model.layers[0].self_attn(
        x,
        position_embeddings=(cos, sin),
        attention_mask=mask,
        shared_kv_states=shared,
    )

    prev_name = get_op_name(layer, node["prev_op"])
    layer_names = [get_op_name(layer, member) for member in node["layers"]]
    scales = 1.0 + 0.05 * torch.arange(
        node["prev_op"].weight.numel(), dtype=torch.float32
    )

    with torch.no_grad():
        before = layer(
            x,
            position_embeddings=(cos, sin),
            attention_mask=mask,
            shared_kv_states=shared,
        )
        apply_scale(
            layer,
            [(prev_name, layer_names, scales, None)],
            consumer_map={},
        )
        after = layer(
            x,
            position_embeddings=(cos, sin),
            attention_mask=mask,
            shared_kv_states=shared,
        )

    relative_change = float((after - before).norm() / before.norm())
    assert relative_change < 1e-5, (
        f"fold {prev_name} -> {layer_names} changed the layer output by "
        f"{relative_change:.3e}"
    )


def _write_tiny_tokenizer(path):
    from tokenizers import Tokenizer
    from tokenizers.models import WordLevel
    from tokenizers.pre_tokenizers import Whitespace
    from tokenizers.trainers import WordLevelTrainer
    from transformers import PreTrainedTokenizerFast

    tokenizer = Tokenizer(WordLevel(unk_token="[UNK]"))
    tokenizer.pre_tokenizer = Whitespace()
    tokenizer.train_from_iterator(
        ["the quick brown fox jumps over the lazy dog"] * 8,
        trainer=WordLevelTrainer(
            special_tokens=["[PAD]", "[UNK]", "[BOS]", "[EOS]"]
        ),
    )
    PreTrainedTokenizerFast(
        tokenizer_object=tokenizer,
        bos_token="[BOS]",
        eos_token="[EOS]",
        unk_token="[UNK]",
        pad_token="[PAD]",
    ).save_pretrained(path)


def test_gemma4_kv_shared_awq_quantize_keeps_consumer_projections_quantized(tmp_path):
    """End to end: leaving the norm fold still quantizes every consumer projection."""

    from gptqmodel import DtypeConfig, GPTQModel
    from gptqmodel.nn_modules.qlinear.torch_awq import AwqTorchLinear
    from gptqmodel.quantization.config import AWQConfig, CalibrationConfig

    _tiny_gemma4().save(tmp_path)
    _write_tiny_tokenizer(tmp_path)

    qmodel = GPTQModel.load(
        str(tmp_path),
        quantization=AWQConfig(
            bits=4,
            group_size=16,
            placement=PlacementConfig(device="cpu"),
            offload=OffloadConfig(enabled=False),
        ),
        dtypes=DtypeConfig(compute=torch.float16),
    )
    generator = torch.Generator().manual_seed(0)
    calibration = [
        {
            "input_ids": torch.randint(4, 64, (1, ROWS), generator=generator),
            "attention_mask": torch.ones(1, ROWS, dtype=torch.long),
        }
        for _ in range(4)
    ]
    qmodel.quantize(CalibrationConfig(dataset=calibration, batch_size=1, min_length=1))

    for layer_idx in (2, 3):
        attn = qmodel.model.model.layers[layer_idx].self_attn
        assert attn.is_kv_shared_layer
        assert isinstance(attn.q, AwqTorchLinear)
        # The output projection no longer joins the input-norm fold, but it
        # must still be quantized: the group retarget must not leave a consumer
        # dense.
        assert isinstance(attn.out, AwqTorchLinear)
