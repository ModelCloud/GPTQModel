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
from gptqmodel.models.ports.t5.checkpoint import checkpoint_key
from gptqmodel.models.ports.t5.configuration import MT5Config, T5Config, UMT5Config
from gptqmodel.models.ports.t5.mt5 import MT5ForQuestionAnswering
from gptqmodel.models.ports.t5.qa import T5ForQuestionAnswering
from gptqmodel.models.ports.t5.umt5 import UMT5ForQuestionAnswering
from gptqmodel.nn_modules.qlinear import BaseQuantLinear
from tests.module_tree.test_t5_local_port import example, tiny_settings
from tests.tiny_tokenizer import write_tiny_tokenizer


_SPAN_MODELS = pytest.mark.parametrize(("model_cls", "config_cls", "gated"), [
    (MT5ForQuestionAnswering, MT5Config, True),
    (T5ForQuestionAnswering, T5Config, False),
    (T5ForQuestionAnswering, T5Config, True),
    (UMT5ForQuestionAnswering, UMT5Config, True),
])


@_SPAN_MODELS
@torch.inference_mode()
def test_t5_span_reference(model_cls, config_cls, gated):
    reference = pytest.importorskip("transformers", minversion="5.26.0")
    settings = tiny_settings(gated)
    reference_config = getattr(reference, config_cls.__name__)(**settings, attn_implementation="eager")
    oracle = getattr(reference, model_cls.__name__)(reference_config).eval()
    model = model_cls(config_cls(**settings, attn_implementation="eager")).eval()
    model.load_state_dict({checkpoint_key(k): v for k, v in oracle.state_dict().items()})
    row = example()
    labels = row.pop("labels")
    for decoder_ids in (None, labels.clamp_min(0)):
        inputs = dict(row, decoder_input_ids=decoder_ids, start_positions=torch.tensor([1, 2]),
                      end_positions=torch.tensor([2, 3]), output_hidden_states=True)
        actual = model(**inputs)
        expected = oracle(**inputs)
        for key in ("start_logits", "end_logits", "loss", "decoder_hidden_states", "encoder_last_hidden_state"):
            torch.testing.assert_close(actual[key], expected[key])


@pytest.mark.parametrize("method", [GPTQConfig, AWQConfig])
@_SPAN_MODELS
def test_t5_span_packed_reload(tmp_path, method, model_cls, config_cls, gated):
    source = tmp_path / "source"
    model = model_cls(config_cls(**tiny_settings(gated))).eval()
    state = model.state_dict()
    state["shared.weight"] = state.pop("encoder.token_embedding.weight")
    state["decoder.block.0.layer.1.EncDecAttention.o.weight"] = state.pop("decoder.layers.0.cross_attn.out.weight")
    model.save(source, state_dict=state)
    write_tiny_tokenizer(source)
    cpu = PlacementConfig(device="cpu")
    options = {"backend": BACKEND.TORCH, "attn": EagerAttn(), "dtypes": DtypeConfig(compute=torch.bfloat16),
               "hub": HubConfig(offline=True)}
    recipe = method(bits=4, group_size=16, placement=cpu, fallback=None)
    wrapper = GPTQModel.load(source, quantization=recipe, **options)
    row = example()
    row.pop("labels")
    wrapper.quantize(CalibrationConfig(dataset=[row], batch_size=1, min_length=1), backend=BACKEND.TORCH)
    packed = tmp_path / "packed"
    wrapper.save(packed)
    restored = GPTQModel.load(packed, placement=cpu, **options)
    assert type(restored.model) is model_cls
    leaves = {"mlp.up", "mlp.down"} | {f"{kind}.{part}" for kind in ("self_attn", "cross_attn")
                                        for part in ("q", "k", "v", "out")}
    if gated:
        leaves.add("mlp.gate")
    assert {k for k, v in restored.model.named_modules() if isinstance(v, BaseQuantLinear)} == {
        f"decoder.layers.{i}.{leaf}" for i in range(3) for leaf in leaves
    }
    torch.testing.assert_close(restored.model.qa_outputs.weight, model.qa_outputs.weight.bfloat16(), rtol=0, atol=0)
    with torch.inference_mode():
        expected = wrapper.model(**row, use_cache=False)
        actual = restored.model(**row, use_cache=False)
        torch.testing.assert_close(dict(actual), dict(expected), rtol=0, atol=0)
