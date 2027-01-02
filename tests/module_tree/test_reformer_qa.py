# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0

import pytest
import torch

from gptqmodel import (
    BACKEND,
    AWQConfig,
    CalibrationConfig,
    DtypeConfig,
    GPTQConfig,
    GPTQModel,
    HubConfig,
    PlacementConfig,
)
from gptqmodel.models.definitions.reformer_qa import ReformerQuestionAnsweringQModel
from gptqmodel.models.ports.reformer.qa import ReformerForQuestionAnswering
from gptqmodel.nn_modules.qlinear import BaseQuantLinear
from tests.tiny_tokenizer import write_tiny_tokenizer


@pytest.fixture
def reference(tmp_path):
    oracle = pytest.importorskip("transformers", minversion="5.26.0")
    config = oracle.ReformerConfig(
        is_decoder=False, vocab_size=64, hidden_size=32, feed_forward_size=64,
        attn_layers=["local", "lsh"], num_attention_heads=4, attention_head_size=8,
        local_attn_chunk_length=4, lsh_attn_chunk_length=4, hash_seed=17, num_hashes=2,
        num_buckets=[2, 4], axial_pos_shape=[4, 8], axial_pos_embds_dim=[16, 16], max_position_embeddings=32,
    )
    model = oracle.ReformerForQuestionAnswering(config).eval()
    model.save_pretrained(tmp_path)
    return model


@torch.inference_mode()
def test_reformer_span_scores(tmp_path, reference):
    model = ReformerQuestionAnsweringQModel.loader.load(tmp_path).eval()
    ids = torch.tensor([[1, 6, 4, 3, 8, 3, 4, 7, 2], [1, 4, 7, 3, 8, 9, 5, 0, 0]])
    mask = ids.ne(0).long()
    targets = {"start_positions": torch.tensor([1, 2]), "end_positions": torch.tensor([4, 6])}
    expected = reference(ids, attention_mask=mask, **targets)
    actual = model(ids, None, mask, **targets)
    torch.testing.assert_close(dict(actual), dict(expected))
    embeddings = model.get_input_embeddings()(ids)
    spans = model(inputs_embeds=embeddings, attention_mask=mask, return_dict=False)
    torch.testing.assert_close(spans, (actual.start_logits, actual.end_logits))


@pytest.mark.parametrize("method", [GPTQConfig, AWQConfig])
def test_reformer_span_reload(tmp_path, reference, method):
    write_tiny_tokenizer(tmp_path)
    cpu = PlacementConfig(device="cpu")
    options = {"backend": BACKEND.TORCH, "hub": HubConfig(offline=True), "dtypes": DtypeConfig(compute=torch.bfloat16)}
    quant = method(bits=4, group_size=16, placement=cpu, fallback=None)
    wrapper = GPTQModel.load(tmp_path, quantization=quant, **options)
    batch = {"input_ids": torch.tensor([[1, 6, 4, 3, 8, 3, 4, 7]])}
    wrapper.quantize(CalibrationConfig(dataset=[batch], batch_size=1, min_length=1), backend=BACKEND.TORCH)
    wrapper.save(tmp_path / "packed")
    packed = GPTQModel.load(tmp_path / "packed", placement=cpu, **options)
    assert type(packed.model) is ReformerForQuestionAnswering
    targets = {k for k, v in packed.model.named_modules() if isinstance(v, BaseQuantLinear)}
    common = {"self_attn.attn.v", "self_attn.output.out", "mlp.dense.up", "mlp.output.down"}
    assert targets == {
        f"reformer.encoder.layers.{i}.{leaf}"
        for i, projections in enumerate(({"self_attn.attn.q", "self_attn.attn.k"}, {"self_attn.attn.fused_qk"}))
        for leaf in common | projections
    }
    torch.testing.assert_close(packed.model.qa_outputs.weight, reference.qa_outputs.weight.bfloat16(), rtol=0, atol=0)
    with torch.inference_mode():
        torch.testing.assert_close(dict(packed(**batch)), dict(wrapper(**batch)), atol=0, rtol=0)
