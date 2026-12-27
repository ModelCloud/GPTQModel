# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0

"""AWQ replays must rebuild per-batch kwargs for the packed token rows.

The first-layer capture records one calibration batch's kwargs. AWQ replays
one synthetic batch assembled from several documents' rows, so a captured
tensor whose length follows the batch is stale. These are the two families
where the tensor reaches the module under a name the generic packer does not
own (`positions`/`ntk_alpha`, `scale_position_ids`), so the definition must
recompute it from the replay's own rows.
"""

import pytest
import torch
from torch import nn

from gptqmodel.looper.awq_processor import AWQProcessor
from gptqmodel.models.definitions.nemotron_labs_diffusion import (
    NemotronLabsDiffusionQModel,
)
from gptqmodel.models.definitions.qwen import QwenQModel
from gptqmodel.models.ports.nemotron_labs_diffusion import (
    NemotronLabsDiffusionConfig,
    NemotronLabsDiffusionModel,
)
from gptqmodel.models.ports.qwen.configuration_qwen import QWenConfig
from gptqmodel.models.ports.qwen.modeling_qwen import QWenLMHeadModel


def _qwen_model(**overrides):
    values = {
        "vocab_size": 64,
        "hidden_size": 32,
        "kv_channels": 8,
        "num_attention_heads": 4,
        "intermediate_size": 128,
        "num_hidden_layers": 2,
        "seq_length": 8,
        "max_position_embeddings": 32,
        "use_dynamic_ntk": False,
        "use_logn_attn": False,
        "pad_token_id": 0,
        "eos_token_id": 1,
        "use_flash_attn": False,
        "attn_implementation": "eager",
    }
    values.update(overrides)
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(42)
        return QWenLMHeadModel(QWenConfig(**values)).eval()


def _qwen_definition(model):
    definition = QwenQModel.__new__(QwenQModel)
    nn.Module.__init__(definition)
    definition.model = model
    return definition


def _nemotron_model():
    config = NemotronLabsDiffusionConfig(
        vocab_size=48,
        hidden_size=24,
        intermediate_size=48,
        num_hidden_layers=2,
        num_attention_heads=4,
        num_key_value_heads=2,
        head_dim=8,
        mask_token_id=47,
        pad_token_id=0,
        bos_token_id=1,
        eos_token_id=None,
        max_position_embeddings=64,
        attn_implementation="eager",
    )
    torch.manual_seed(750)
    return NemotronLabsDiffusionModel(config).eval()


def _nemotron_definition(model):
    definition = NemotronLabsDiffusionQModel.__new__(NemotronLabsDiffusionQModel)
    nn.Module.__init__(definition)
    definition.model = model
    return definition


@pytest.mark.parametrize("dynamic_ntk", [False, True], ids=["static-ntk", "dynamic-ntk"])
def test_qwen_awq_replay_rebuilds_positions_and_ntk_alpha(dynamic_ntk):
    """Qwen-1 must not replay the last batch's 9 positions for 15 packed rows.

    The hook runs after ``AWQProcessor._sanitize_kwargs`` in production, which
    drops ``position_ids`` for ``QWenAttention`` (it has no ``**kwargs``). This
    test therefore feeds the hook the production-shaped kwargs and asserts the
    dense ``arange`` path that production takes.
    """

    model = _qwen_model(use_dynamic_ntk=dynamic_ntk)
    definition = _qwen_definition(model)
    attention = model.transformer.h[0].self_attn

    packed_rows = 15
    x = torch.randn(1, packed_rows, model.config.hidden_size)
    # Two documents: 9 rows of one and 6 rows of another. The captured
    # positions/alpha describe only the first document.
    position_ids = torch.tensor(
        [[0, 1, 2, 3, 4, 5, 6, 7, 8, 0, 1, 2, 3, 4, 5]], dtype=torch.long
    )
    stale = {
        "positions": torch.arange(9),
        "ntk_alpha": torch.tensor([7.0]),
        "position_ids": position_ids,
        "_awq_rotary_position_ids": position_ids,
    }
    kwargs = AWQProcessor._sanitize_kwargs(None, stale, attention)

    # Production drops the per-document ids: `positions` must index the
    # replay's own key axis, and `QWenAttention` ANDs its causal grid into the
    # replay's block-diagonal mask.
    assert "position_ids" not in kwargs
    assert "_awq_rotary_position_ids" in kwargs

    out_x, kwargs = definition.awq_module_replay_inputs(attention, x, kwargs)

    assert out_x is x
    torch.testing.assert_close(
        kwargs["positions"], torch.arange(packed_rows)
    )
    # The real per-document ids are *not* replayed: document B's positions
    # restart at zero, which would break the causal grid.
    assert not torch.equal(kwargs["positions"], position_ids[0])
    assert kwargs["ntk_alpha"].shape == (1,)
    if dynamic_ntk:
        # 2 ** ceil(log2(15 / 8) + 1) - 1 == 3
        torch.testing.assert_close(kwargs["ntk_alpha"], torch.tensor([3.0]))
    else:
        torch.testing.assert_close(kwargs["ntk_alpha"], torch.ones(1))
    # The rebuilt context must run at the packed length instead of raising in
    # `apply_rotary_pos_emb` on the stale 9-position vector.
    output, _ = attention(
        x, positions=kwargs["positions"], ntk_alpha=kwargs["ntk_alpha"]
    )
    assert output.shape == x.shape


def test_qwen_awq_replay_leaves_non_attention_modules_alone():
    model = _qwen_model()
    definition = _qwen_definition(model)
    x = torch.randn(1, 5, model.config.hidden_size)
    kwargs = {"positions": torch.arange(5), "ntk_alpha": torch.ones(1)}

    out_x, out_kwargs = definition.awq_module_replay_inputs(
        model.transformer.h[0].mlp, x, kwargs
    )

    assert out_x is x
    assert out_kwargs == kwargs


def test_nemotron_labs_diffusion_awq_replay_rebuilds_scale_position_ids():
    """The Llama-4 query scale must follow the packed rows, not the last batch."""

    model = _nemotron_model()
    definition = _nemotron_definition(model)
    attention = model.encoder.layers[0].self_attn

    packed_rows = 11
    x = torch.randn(1, packed_rows, model.config.hidden_size)
    position_ids = torch.tensor(
        [[0, 1, 2, 3, 4, 0, 1, 2, 3, 4, 5]], dtype=torch.long
    )
    position_embeddings = model.encoder.rotary_emb(x, position_ids)
    stale = {
        "position_ids": position_ids,
        "position_embeddings": position_embeddings,
        "scale_position_ids": torch.arange(7).unsqueeze(0),
        "diffusion_lm": True,
        "block_training": False,
        "_awq_rotary_position_ids": position_ids,
    }
    kwargs = AWQProcessor._sanitize_kwargs(None, stale, attention)

    # `Ministral3Attention.forward` takes `**kwargs`, so the packed ids reach
    # the hook; this is the branch production uses.
    assert "position_ids" in kwargs

    out_x, kwargs = definition.awq_module_replay_inputs(attention, x, kwargs)

    assert out_x is x
    torch.testing.assert_close(kwargs["scale_position_ids"], position_ids)
    # 11 query rows times a 7-position scale is the exact broadcast failure
    # the stale capture produced; the rebuilt context must run.
    output, _ = attention(x, **kwargs)
    assert output.shape == x.shape
