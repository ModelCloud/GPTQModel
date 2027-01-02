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
from gptqmodel.models.definitions.mt5 import MT5SequenceClassificationQModel
from gptqmodel.models.definitions.t5 import T5SequenceClassificationQModel
from gptqmodel.models.module_plan import ModulePlan
from gptqmodel.models.ports.t5.checkpoint import classification_checkpoint_key
from gptqmodel.models.ports.t5.configuration import MT5Config, T5Config
from gptqmodel.models.ports.t5.mt5 import MT5ForSequenceClassification
from gptqmodel.models.ports.t5.sequence_classification import T5ForSequenceClassification
from tests.module_tree.test_t5_local_port import checkpoint, example, tiny_settings


@pytest.mark.parametrize("config_cls,model_cls,gated", [
    (T5Config, T5ForSequenceClassification, True),
    (T5Config, T5ForSequenceClassification, False),
    (MT5Config, MT5ForSequenceClassification, True),
])
@torch.inference_mode()
def test_t5_final_eos_classification(config_cls, model_cls, gated):
    oracle = pytest.importorskip("transformers", minversion="5.26.0")
    options = {**tiny_settings(gated), "num_labels": 3, "attn_implementation": "eager"}
    ref = getattr(oracle, model_cls.__name__)(getattr(oracle, config_cls.__name__)(**options)).eval()
    model = model_cls(config_cls(**options)).eval()
    model.load_state_dict({classification_checkpoint_key(k): v for k, v in ref.state_dict().items()}, strict=True)
    ids = torch.tensor([[6, 1, 7, 1, 0], [9, 1, 1, 0, 0]])
    batch = {"input_ids": ids, "attention_mask": ids.ne(0).long(), "labels": torch.tensor([0, 2])}
    expected = ref(**batch)
    actual = model(**batch)
    for key in ("logits", "loss", "encoder_last_hidden_state"):
        torch.testing.assert_close(actual[key], expected[key])
    torch.testing.assert_close(model(**batch, return_dict=False)[1], expected.logits)
    for invalid in (ids[:, :1], ids[:, :3]):
        with pytest.raises(ValueError, match="EOS"):
            model(invalid)


@pytest.mark.parametrize("method,gated,definition,model_cls", [
    (GPTQConfig, False, T5SequenceClassificationQModel, T5ForSequenceClassification),
    (AWQConfig, True, T5SequenceClassificationQModel, T5ForSequenceClassification),
    (GPTQConfig, True, MT5SequenceClassificationQModel, MT5ForSequenceClassification),
    (AWQConfig, True, MT5SequenceClassificationQModel, MT5ForSequenceClassification),
])
def test_t5_classifier_packed_reload(tmp_path, method, gated, definition, model_cls):
    checkpoint(tmp_path, gated)
    model = model_cls(model_cls.config_class(**tiny_settings(gated))).eval()
    weights = {
        ("transformer." + key if key.startswith(("encoder.", "decoder.")) else key): tensor
        for key, tensor in model.state_dict().items()
    }
    weights["transformer.shared.weight"] = weights.pop("transformer.encoder.token_embedding.weight")
    model.save(tmp_path, state_dict=weights)
    tree = definition._resolve_effective_module_tree(model, None)
    plan = ModulePlan.from_tree(tree)
    targets = {k for k, v in model.named_modules() if k.startswith("decoder.") and isinstance(v, torch.nn.Linear)}
    assert len(targets) == 3 * (11 if gated else 10)
    assert all(plan.find(k.split(".", 3)[3]).quantize for k in targets)
    cpu = PlacementConfig(device="cpu")
    options = {"backend": BACKEND.TORCH, "hub": HubConfig(offline=True), "dtypes": DtypeConfig(compute=torch.bfloat16)}
    quant = method(bits=4, group_size=16, placement=cpu, fallback=None)
    wrapper = GPTQModel.load(tmp_path, quantization=quant, **options)
    batch = example()
    batch.pop("labels")
    wrapper.quantize(CalibrationConfig(dataset=[batch], batch_size=1, min_length=1), backend=BACKEND.TORCH)
    wrapper.save(tmp_path / "packed")
    packed = GPTQModel.load(tmp_path / "packed", placement=cpu, **options)
    assert type(packed) is definition
    assert type(packed.model) is model_cls
    assert {k for k, v in packed.model.named_modules() if hasattr(v, "qweight")} == targets
    restored = packed.model.state_dict()
    for key, value in model.state_dict().items():
        if key.removesuffix(".weight") not in targets:
            torch.testing.assert_close(restored[key], value.bfloat16(), atol=0, rtol=0)
    with torch.inference_mode():
        torch.testing.assert_close(packed(**batch).logits, wrapper(**batch).logits, atol=0, rtol=0)
