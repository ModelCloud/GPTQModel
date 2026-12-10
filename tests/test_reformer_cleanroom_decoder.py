# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0
import pytest
import torch
from transformers import AutoConfig, AutoModelForCausalLM

from gptqmodel.models.definitions.reformer import ReformerQModel
from gptqmodel.models.ports.reformer import ReformerCache, ReformerConfig, ReformerModelWithLMHead


def test_reformer_decoder_requires_autoregressive_checkpoint():
    with pytest.raises(ValueError, match="is_decoder=True"):
        ReformerModelWithLMHead(ReformerConfig())


@pytest.mark.parametrize("positional", [True, False])
def test_chunked_autoregressive_reformer_checkpoint(tmp_path, positional):
    config = AutoConfig.for_model("reformer", is_decoder=True, vocab_size=64, hidden_size=32, feed_forward_size=64,
                                  attn_layers=["local", "lsh"], num_attention_heads=4, attention_head_size=8,
                                  local_attn_chunk_length=4, lsh_attn_chunk_length=4, hash_seed=17, num_hashes=2,
                                  num_buckets=[2, 4], axial_pos_shape=[4, 8], axial_pos_embds_dim=[16, 16],
                                  max_position_embeddings=32, axial_pos_embds=positional)
    ref = AutoModelForCausalLM.from_config(config).eval()
    ref.save_pretrained(tmp_path)
    model = ReformerQModel.loader.from_pretrained(tmp_path).eval()
    ids = torch.tensor([[1, 6, 4, 3, 8, 3, 4, 7, 2], [0, 0, 1, 4, 7, 3, 8, 9, 5]])
    with torch.inference_mode():
        full = model(ids, attention_mask=ids.ne(0))
        torch.testing.assert_close(full.logits, ref(ids, attention_mask=ids.ne(0)).logits)
        # The short-prefix continuation can be compared to full-context logits.
        prefix = model(ids[:, :2], cache=ReformerCache())
        actual = model(ids[:, 2:3], past_buckets_states=prefix.past_buckets_states)
        torch.testing.assert_close(actual.logits, ref(ids[:, :3]).logits[:, -1:])
        assert model.generate(ids[:1], max_new_tokens=2).shape == (1, 11)


def test_reformer_hash_config_preserves_checkpoint_counts():
    from gptqmodel_torch.dimensions import checkpoint_dimensions, model_dimensions
    from gptqmodel_torch.reformer_config import LshHashConfig

    source = {"model_type": "reformer", "num_hashes": 3, "num_buckets": [4, 8], "hash_seed": 77}
    group = LshHashConfig(rounds=3, buckets=[4, 8], seed=77)
    runtime = model_dimensions(source)
    assert runtime["lsh_hash"] == group
    assert not {"num_hashes", "hashes", "num_buckets", "buckets", "hash_seed"} & runtime.keys()
    assert checkpoint_dimensions(runtime, source=source) == source
    assert model_dimensions({"model_type": "reformer", "hashes": 3, "buckets": [4, 8], "hash_seed": 77}) == runtime
    assert model_dimensions({"model_type": "reformer", "lsh_hash": group}) == runtime
    typed = ReformerConfig(lsh_hash=group)
    assert typed.lsh_hash == group
    assert {key: typed.to_dict()[key] for key in source} == source
    with pytest.raises(ValueError, match="positive even"):
        ReformerConfig(lsh_hash={"buckets": 3})
