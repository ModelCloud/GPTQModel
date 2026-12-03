# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0
import json

import pytest
import torch
from safetensors.torch import save_file
from transformers import JevConfig as ReferenceConfig
from transformers import JevForDecision as ReferenceModel

from gptqmodel.models.definitions.jev import JevQModel
from gptqmodel.models.ports.jev import JevConfig, JevForDecision


def config():
    return {
        "hidden_size": 16, "num_verbalizers": 24, "softcap": 0.6,
        "text_config": {"model_type": "llama", "vocab_size": 32, "hidden_size": 16, "intermediate_size": 32,
                         "num_attention_heads": 2, "num_key_value_heads": 2, "num_hidden_layers": 1},
    }


@pytest.mark.parametrize("labels", [None, torch.tensor([[0, 1, 2]]), torch.tensor([[0, -100, 1]]),
                                    torch.tensor([[0., 1., 0.1, 0.2, 0.7, 0.25, 0.25, 0.5]])])
def test_decision_logits_and_ranked_loss(labels, tmp_path):
    ref = ReferenceModel(ReferenceConfig(**config())).eval()
    model = JevQModel.loader.from_config(JevConfig(**config())).eval()
    model.load_state_dict(ref.state_dict(), strict=True)
    assert type(model.model).__module__.startswith("gptqmodel.models.ports.")
    kwargs = {"input_ids": torch.tensor([[3, 2, 5, 7]]), "marks": torch.tensor([[1, 4, 3]]),
                  "num_options": torch.tensor([[2, 3, 3]]), "question_type_ids": torch.tensor([[0, 2, 1]]), "labels": labels}
    expected = ref(**kwargs)
    model.save_pretrained(tmp_path)
    restored = JevQModel.loader.from_pretrained(tmp_path)
    for candidate in [model, restored]:
        actual = candidate(**kwargs)
        torch.testing.assert_close(actual.logits, expected.logits)
        if labels is not None:
            torch.testing.assert_close(actual.loss, expected.loss)


def test_legacy_sidecars_keep_weights_and_calibration(tmp_path):
    original = JevForDecision(JevConfig(**config())).eval()
    original.model.save_pretrained(tmp_path)
    # Public JEV checkpoint layout: base weights have the model prefix and the head ships separately.
    save_file({f"model.{key}": value.contiguous() for key, value in original.model.state_dict().items()},
              str(tmp_path / "model.safetensors"))
    labels = [str(i) for i in range(24)]
    labels[:2] = ["false", "true"]
    settings = {"hidden_size": 16, "softcap": 0.6, "slots": {"verbalizers": labels, "num_slots": 24,
                "ranges": {"noul": [0, 2], "score": [2, 8], "choice": [8, 24]}}}
    (tmp_path / "judge_config.json").write_text(json.dumps(settings))
    (tmp_path / "calibration.json").write_text(json.dumps({"per_kind": {"score": 1.5}}))
    save_file({f"proj.{key}": value for key, value in original.proj.state_dict().items()}, tmp_path / "head.safetensors")
    restored = JevQModel.loader.from_pretrained(tmp_path)
    for key, expected in original.state_dict().items():
        torch.testing.assert_close(restored.state_dict()[key], expected)
    assert restored.decision_config.temperature["score"] == 1.5
    assert restored.decision_config.labels["choice"] == labels[8:]
