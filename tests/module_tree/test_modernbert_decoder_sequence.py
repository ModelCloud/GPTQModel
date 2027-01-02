# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0

import pytest
import torch

from gptqmodel import (
    BACKEND,
    AWQConfig,
    CalibrationConfig,
    DtypeConfig,
    EagerAttn,
    GPTQConfig,
    GPTQModel,
    HubConfig,
    PlacementConfig,
)
from gptqmodel.models.definitions.modernbert_decoder import ModernBertDecoderSequenceQModel
from gptqmodel.models.module_plan import ModulePlan
from tests.tiny_tokenizer import write_tiny_tokenizer


@pytest.fixture
def release(tmp_path):
    oracle = pytest.importorskip("transformers", minversion="5.26.0")
    config = oracle.ModernBertDecoderConfig(
        vocab_size=128, hidden_size=64, intermediate_size=128, num_hidden_layers=3, num_attention_heads=4,
        max_position_embeddings=128, local_attention=6, pad_token_id=0, bos_token_id=1, eos_token_id=2,
        cls_token_id=1, sep_token_id=2, num_labels=3, classifier_bias=True, attn_implementation="eager",
    )
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(45)
        reference = oracle.ModernBertDecoderForSequenceClassification(config).eval()
    reference.save_pretrained(tmp_path)
    write_tiny_tokenizer(tmp_path)
    ids = torch.tensor([[1, 8, 9, 2, 0, 0], [0, 1, 4, 5, 6, 2]])
    return reference, {"input_ids": ids, "attention_mask": ids.ne(0).long()}


def _options(dtype):
    return {"backend": BACKEND.TORCH, "attn": EagerAttn(), "dtypes": DtypeConfig(compute=dtype), "hub": HubConfig(offline=True)}


@torch.inference_mode()
def test_modernbert_sequence_scores(release, tmp_path):
    reference, inputs = release
    wrapper = GPTQModel.load(tmp_path, placement=PlacementConfig(device="cpu"), **_options(torch.float32))
    assert isinstance(wrapper, ModernBertDecoderSequenceQModel)
    options = {"labels": torch.tensor([1, 0]), "output_hidden_states": True, "use_cache": False}
    expected = reference(**inputs, **options)
    actual = wrapper.model(**inputs, **options)
    for field in ("logits", "loss", "hidden_states"):
        torch.testing.assert_close(actual[field], expected[field])
    assert actual.logits.shape == (2, 3)
    head = wrapper.model
    logits = head.classifier(head.head(actual.hidden_states[-1]))
    torch.testing.assert_close(actual.logits, logits[[0, 1], [3, 5]])
    ids = inputs["input_ids"][:1, :4]
    prefix = head(input_ids=ids[:, :3], use_cache=True)
    resumed = head(input_ids=ids[:, 3:], cache=prefix.cache, use_cache=True)
    torch.testing.assert_close(resumed.logits, head(input_ids=ids, use_cache=False).logits)


@pytest.mark.parametrize("recipe", [GPTQConfig, AWQConfig])
def test_modernbert_sequence_reload(release, tmp_path, recipe):
    reference, inputs = release
    cpu = PlacementConfig(device="cpu")
    quant = recipe(bits=4, group_size=32, placement=cpu, fallback=None)
    options = _options(torch.bfloat16)
    wrapper = GPTQModel.load(tmp_path, quantization=quant, **options)
    plan = ModulePlan.from_tree(wrapper.module_tree)
    projections = {"self_attn.q", "self_attn.k", "self_attn.v", "self_attn.out", "mlp.fused_gate_up", "mlp.down"}
    for layer in wrapper.model.model.layers:
        owners = {key.rpartition(".")[0] for key in layer.state_dict()}
        assert {name for name in owners if plan.find(name).quantize} == projections
        assert wrapper.awq_fold_declarations(layer) == []
    wrapper.quantize(CalibrationConfig(dataset=[inputs], min_length=1, batch_size=1), backend=BACKEND.TORCH)
    wrapper.save(tmp_path / "packed")
    packed = GPTQModel.load(tmp_path / "packed", placement=cpu, **options)
    targets = {f"model.layers.{i}.{name}" for i in range(3) for name in projections}
    assert {name for name, layer in packed.model.named_modules() if hasattr(layer, "qweight")} == targets
    for name, weight in packed.model.named_parameters():
        if name.startswith(("classifier.", "head.")):
            torch.testing.assert_close(weight, reference.get_parameter(name).bfloat16(), atol=0, rtol=0)
    with torch.inference_mode():
        torch.testing.assert_close(packed(**inputs).logits, wrapper(**inputs).logits, atol=0, rtol=0)
