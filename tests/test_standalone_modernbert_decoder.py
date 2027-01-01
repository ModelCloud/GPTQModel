# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0

import json

import pytest
import torch

from tests.test_standalone_llama import compare_decoding, convert_sharded
from tests.tiny_tokenizer import write_tiny_tokenizer


@pytest.fixture(scope="module", params=[
    (True, "convert"),
    (False, "convert"),
    (True, "convert_gptq_v2"),
    (True, "calibrate_gptq_v2"),
], ids=["explicit-tied", "periodic-untied", "explicit-tied-gptq", "explicit-tied-calibrated"])
def packed(request, tmp_path_factory):
    from transformers import AutoConfig, AutoModelForCausalLM

    explicit, mode = request.param
    root = tmp_path_factory.mktemp("modernbert")
    source = root / "source"
    config = AutoConfig.for_model(
        "modernbert-decoder", vocab_size=96, hidden_size=64, intermediate_size=128, num_hidden_layers=3,
        num_attention_heads=4, max_position_embeddings=128, local_attention=6,
        layer_types=["sliding_attention", "full_attention", "sliding_attention"] if explicit else None,
        local_rope_theta=37.0, global_rope_theta=16000.0, pad_token_id=0, bos_token_id=1, eos_token_id=2,
        cls_token_id=1, sep_token_id=2, tie_word_embeddings=explicit, mlp_bias=explicit, norm_bias=explicit,
        attention_bias=explicit, classifier_bias=explicit, classifier_activation="relu" if explicit else "gelu",
    )
    torch.manual_seed(227)
    model = AutoModelForCausalLM.from_config(config)
    with torch.no_grad():
        for module in model.modules():
            if isinstance(module, (torch.nn.Linear, torch.nn.LayerNorm)) and module.bias is not None:
                module.bias.uniform_(-0.02, 0.02)
    model.half().save_pretrained(source, max_shard_size="40KB")
    write_tiny_tokenizer(source, vocab_size=96)
    target = convert_sharded(source, root / "packed", mode)
    index = json.loads((target / "model.safetensors.index.json").read_text())
    assert {key for key in index["weight_map"] if key.endswith(".qweight")} == {
        f"model.layers.{layer}.{projection}.qweight"
        for layer in range(config.num_hidden_layers)
        for projection in ("self_attn.q", "self_attn.k", "self_attn.v", "self_attn.Wo", "mlp.Wi", "mlp.Wo")
    }
    return target


@pytest.mark.parametrize("device", [
    "cpu", pytest.param("cuda:0", marks=pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA")),
])
def test_modernbert_mixed_attention(packed, tmp_path, device):
    compare_decoding(packed, tmp_path, device)


@pytest.mark.parametrize("keep", [0, 2])
def test_aligned_loss_and_accumulation_count(keep):
    from gptqmodel.models.ports.modernbert_decoder import ModernBertDecoderConfig, ModernBertDecoderForCausalLM

    config = ModernBertDecoderConfig(
        vocab_size=96, hidden_size=64, intermediate_size=128, num_hidden_layers=2, num_attention_heads=4,
        max_position_embeddings=128, local_attention=6, pad_token_id=0, bos_token_id=1, eos_token_id=2,
    )
    model = ModernBertDecoderForCausalLM(config).eval()
    ids = torch.tensor([[1, 4, 5, 2]])
    targets = torch.tensor([[4, 5, 2, -100]])[:, -keep:]
    output = model(ids, labels=ids, shift_labels=targets, logits_to_keep=keep, num_items_in_batch=6)
    expected = torch.nn.functional.cross_entropy(output.logits.transpose(1, 2), targets, reduction="sum") / 6
    torch.testing.assert_close(output.loss, expected)
