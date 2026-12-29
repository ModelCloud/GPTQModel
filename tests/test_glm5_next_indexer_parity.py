# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0
"""GLM-5 Next pooled indexer precision parity."""

import pytest
import torch

from gptqmodel.models.ports.native.glm5_next.configuration_glm5_next import Glm5NextTextConfig
from gptqmodel.models.ports.native.glm5_next.modeling_glm5_next import Glm5NextTextIndexer
from gptqmodel_torch.glm5_next_attention import _Glm5KPool
from gptqmodel_torch.mla_config import LatentProjectionConfig


def _settings():
    return {
        "index_kpool": 4,
        "index_n_heads": 4,
        "index_head_dim": 8,
        "index_topk": 4,
        "index_kpool_always_select_tail": False,
        "hidden_size": 16,
        "latent_projection": LatentProjectionConfig(
            rotary_dim=0,
            content_dim=8,
            value_dim=4,
            key_value_rank=8,
            query_rank=8,
        ),
    }


def _models():
    transformers = pytest.importorskip("transformers", minversion="5.26.0")
    from transformers.models.glm5_next.modeling_glm5_next import Glm5NextTextIndexer as ReferenceIndexer

    config = Glm5NextTextConfig(
        vocab_size=96,
        hidden_size=16,
        intermediate_size=24,
        num_hidden_layers=1,
        num_attention_heads=2,
        num_key_value_heads=2,
        q_lora_rank=8,
        kv_lora_rank=8,
        qk_nope_head_dim=8,
        qk_rope_head_dim=0,
        v_head_dim=4,
        qk_head_dim=8,
        index_n_heads=4,
        index_head_dim=8,
        index_topk=4,
        index_kpool=4,
        index_kpool_always_select_tail=False,
        indexer_types=["full"],
        max_position_embeddings=64,
    )
    native = Glm5NextTextIndexer(config, 0)
    reference = ReferenceIndexer(config, 0)
    standalone = _Glm5KPool(_settings(), 0)
    with torch.no_grad():
        torch.manual_seed(3)
        for parameter in native.parameters():
            parameter.normal_(0, 0.2)
        native.index_kpool_compress_ape.normal_(0, 0.2)
        native.index_kpool_compress_gate.normal_(0, 0.2)

    reference.load_state_dict(native.state_dict(), strict=True)
    standalone.load_state_dict(native.state_dict(), strict=True)
    return transformers, native, reference, standalone


@pytest.mark.parametrize(
    ("dtype", "seed"),
    [
        (torch.float16, 2),
        (torch.bfloat16, 2),
    ],
)
def test_glm5_next_indexer_selection_matches_reference(dtype, seed):
    _, native, reference, standalone = _models()
    native = native.to(dtype).eval()
    reference = reference.to(dtype).eval()

    length = 32
    mask = torch.arange(0, length + 1, dtype=torch.long)[None]
    torch.manual_seed(seed)
    hidden = torch.randn(1, length, 16, dtype=dtype)
    latent = torch.randn(1, length, 8, dtype=dtype)
    with torch.inference_mode():
        expected = reference(hidden, latent, mask)
        actual = native(hidden, latent, mask)

    assert torch.equal(actual, expected)


def test_glm5_next_standalone_indexer_selection_matches_reference():
    _, _, reference, standalone = _models()
    dtype = torch.bfloat16
    standalone = standalone.to(dtype).eval()
    reference = reference.to(dtype).eval()

    length = 32
    mask = torch.arange(0, length + 1, dtype=torch.long)[None]
    torch.manual_seed(20)
    hidden = torch.randn(1, length, 16, dtype=dtype)
    latent = torch.randn(1, length, 8, dtype=dtype)
    with torch.inference_mode():
        expected = reference(hidden, latent, mask)
        selected = standalone(hidden, latent, mask, None, length)
        selected = torch.where(selected >= length, -1, selected)

    assert torch.equal(selected, expected)
