# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0
import pytest
import torch
from tokenizers import Tokenizer, models, pre_tokenizers
from transformers import JevConfig as OracleConfig
from transformers import PreTrainedTokenizerFast
from transformers.decision import DecisionConfig

from gptqmodel.models.ports.jev import JevConfig


def tokenizer():
    # Every byte is visible so a single changed space also changes the IDs.
    alphabet = sorted(pre_tokenizers.ByteLevel.alphabet())
    raw = Tokenizer(models.BPE({char: idx for idx, char in enumerate(alphabet)}, []))
    raw.pre_tokenizer = pre_tokenizers.ByteLevel(add_prefix_space=False)
    return PreTrainedTokenizerFast(
        tokenizer_object=raw, additional_special_tokens=["<bos>", "<|im_start|>", "<|im_end|>"]
    )


@pytest.mark.parametrize("release", ["jev", "gev", "perplexity", "d3"])
@pytest.mark.parametrize(
    "state",
    [
        "",
        "A café <|mark|> <|im_start|>\n",
        {"scene": "snow", "conditions": ["cloudy", None]},
        ["Part 1", {"type": "text", "text": " — Part 2"}, {"other": 3}],
    ],
)
def test_public_decision_request_ids_and_marks(release, state, tmp_path):
    if release in {"gev", "jev"}:
        settings = {
            "calibration": {"per_kind": {}},
            "judge_config": {
                "slots": {
                    "template_version": "bare-v1",
                    "ranges": {"noul": [0, 2], "score": [2, 5], "choice": [5, 8]},
                    "verbalizers": ["false", "true", "0", "1", "2", "A", "B", "C"],
                }
            },
        }
    else:
        settings = {"decision_config": {"codes": ["A", "B", "C"], "temperature": 1.2}}
        if release == "d3":
            settings["decision_config"].update(prompt="d3", format_id="d3-code-readout-v1")
    backbone = {"model_type": "gemma4" if release == "gev" else "qwen3_5"}
    reference = OracleConfig.decision_config(settings, backbone)
    native = JevConfig.decision_config(settings, backbone)
    native.save_pretrained(tmp_path)
    native = DecisionConfig.from_pretrained(tmp_path)
    request = {
        "state": state,
        "questions": {
            "urgent": {"type": "noul", "criteria": {"true": ""}},
            "safety": {"type": "noul", "instructions": "Review this", "criteria": {"true": "OK", "false": "Wait"}},
            "overall": {"type": "score", "instructions": ["Judge"], "criteria": ["bad", "OK", {"grade": "great"}]},
            "place": {
                "type": "choice",
                "instructions": "Where?",
                "criteria": {"here": None, "there": "", "home": "indoor"},
            },
        },
    }
    tok = tokenizer()
    expected = reference.prepare_inputs(request, tok)
    actual = native.prepare_inputs(request, tok)
    for (batch, group), (target, answers) in zip(actual, expected, strict=True):
        assert group == answers
        torch.testing.assert_close(batch["input_ids"], target["input_ids"])
        torch.testing.assert_close(batch["marks"], target["marks"])
