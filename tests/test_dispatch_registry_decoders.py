# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0
import pytest
import torch
from eager_ssm_kernels import eager_torch_ssm_kernels
from test_decoder_checkpoint_roundtrip import DECODERS
from test_decoder_variants_local import CASES as VARIANTS
from test_native_definition_loading_1 import CASES

from gptqmodel.models.auto import MODEL_MAP
from gptqmodel.models.dispatch import resolve_dispatch_model
from gptqmodel.models.local import _local_class
from gptqmodel.models.ports.native.auto import CONFIG_MAPPING
from gptqmodel_torch.dispatch import _BatchCache, _Page, _Request


VARIANT_OPTIONS = {name: {"head_dim": 8, "num_key_value_heads": 2, **options} for name, _, options in VARIANTS}
ADDITIONAL = {
    "recurrent_gemma",
    "glm4v_moe_text",
    "glm4v_moe",
    "ctrl",
    "modernbert-decoder",
    "openai-gpt",
    "moshi",
    "lara_mini",
}


@pytest.mark.parametrize("family", sorted(set(DECODERS) | set(VARIANT_OPTIONS) | ADDITIONAL))
@torch.inference_mode()
def test_registered_decoder_preserves_logits_across_page_boundaries(family):
    torch.manual_seed(831)
    loader = MODEL_MAP[family].loader
    if family in {"glm4v_moe_text", "glm4v_moe"}:
        config = CONFIG_MAPPING[family].from_dict(CASES[family]())
    else:
        options = {
            "hidden_size": 32,
            "vocab_size": 64,
            "intermediate_size": 64,
            "num_hidden_layers": 2,
            "num_attention_heads": 4,
            "num_key_value_heads": 4,
            "max_position_embeddings": 64,
            "pad_token_id": 0,
            "bos_token_id": 1,
            "eos_token_id": 2,
        }
        options.update(DECODERS.get(family, {}))
        options.update(VARIANT_OPTIONS.get(family, {}))
        if family == "lara_mini":
            from test_lara_minicpm5_ports import dimensions

            options.update(dimensions(family))
        if family == "recurrent_gemma":
            options.update(block_types=["recurrent", "attention"], attention_window_size=4)
        config = _local_class(loader.config_class)(**options)
    if family in {"doge", "jetmoe", "lara_mini"}:
        # A previously loaded Qwen MoE caches its grouped-expert capability on its LM class.
        from gptqmodel.models.ports.native.qwen3_moe.modeling_qwen3_moe import Qwen3MoeForCausalLM

        assert Qwen3MoeForCausalLM._can_set_experts_implementation()
    model = loader.from_config(config, attn_implementation="eager").eval()
    call = resolve_dispatch_model(model)
    if family == "glm4v_moe_text":
        assert type(model).__name__ == "Glm4vMoeTextModel"
        assert not model.can_generate() and call is None
        assert model(input_ids=torch.tensor([[3, 5]])).last_hidden_state.shape == (1, 2, config.hidden_size)
        return
    assert call is not None and not call.replay_prefix
    ids = torch.tensor([[3, 5, 7, 8, 4, 2, 9], [3, 5, 6, 9, 7, 4, 8]])
    rows = [_Request(tokens=row.tolist(), remaining=3, eos=frozenset(), prompt_length=3) for row in ids]
    with eager_torch_ssm_kernels():
        for pos in range(ids.shape[1]):
            order = [1, 0] if pos % 2 else [0, 1]
            for row in rows:
                row.position = pos
                if pos % 2 == 0:
                    row.pages.append(_Page())
            cache = _BatchCache([rows[j] for j in order], 2, config.get_text_config().num_hidden_layers)
            mask = torch.ones_like(ids[:, : pos + 1])
            actual = call(ids[order, pos : pos + 1], attention_mask=mask, cache=cache, use_cache=True)
            expected = model(input_ids=ids[order, : pos + 1], attention_mask=mask, use_cache=False)
            torch.testing.assert_close(actual.logits[:, -1], expected.logits[:, -1], atol=5e-6, rtol=2e-5)
        assert all(row.sequence_state or row.pages[-1].layers for row in rows)
