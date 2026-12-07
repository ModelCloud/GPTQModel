# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0
"""Exercise native decode masks and state through a late, partially shared prompt."""

import importlib
import json
from pathlib import Path

import pytest
import torch

from eager_ssm_kernels import eager_torch_ssm_kernels
from gptqmodel_torch.dispatch import ContinuousDispatch


_FIXTURES = Path(__file__).parent / "fixtures" / "ports" / "native_parity"


def _token_heads():
    for path in sorted(_FIXTURES.glob("*.json")):
        spec = json.loads(path.read_text())
        for module, name in spec["model_classes"]:
            if name.endswith(("ForCausalLM", "LMHeadModel", "ForConditionalGeneration")) or name == "NemotronH_Omni_Reasoning_V3":
                yield pytest.param(path.stem, spec, module, name, id=name)


@pytest.mark.parametrize(("family", "spec", "module", "name"), list(_token_heads()))
def test_interleaved_native_decoder(family, spec, module, name):
    base = f"gptqmodel.models.ports.native.{family}."
    config_class = getattr(importlib.import_module(base + spec["config_module"]), spec["config_class"])
    config = config_class.from_dict(spec["config"])
    config._attn_implementation = "eager"
    torch.manual_seed(128)
    model = getattr(importlib.import_module(base + module), name)(config).eval()
    from gptqmodel.models.dispatch import resolve_dispatch_model

    forward = resolve_dispatch_model(model)
    assert forward is not None
    assert not forward.replay_prefix
    dispatch = ContinuousDispatch(
        forward, model_masks=forward.model_masks, dtype=model.dtype, device="cpu", page_size=2,
        layer_count=getattr(config.get_text_config(decoder=True), "num_hidden_layers", 0),
    )
    prompts = {"first": [3, 7, 4, 6], "late": [3, 7, 5], "twin": [3, 7, 4, 6]}
    with torch.no_grad(), eager_torch_ssm_kernels():
        expected = {}
        for ident, tokens in prompts.items():
            row = torch.tensor([tokens])
            generated = []
            for _ in range(2):
                scores = model(input_ids=row, use_cache=False).logits[:, -1]
                next_id = scores.argmax(-1)
                generated.append(next_id.item())
                row = torch.cat((row, next_id[:, None]), dim=1)
            expected[ident] = generated

        dispatch.submit("first", prompts["first"], max_new_tokens=2)
        assert dispatch.step() == []
        assert dispatch.step() == []
        dispatch.submit("late", prompts["late"], max_new_tokens=2)
        dispatch.submit("twin", prompts["twin"], max_new_tokens=2)
        actual = {key: [] for key in prompts}
        finished = set()
        for _ in range(10):
            for ident, token, done in dispatch.step():
                assert ident not in finished
                actual[ident].append(token)
                if done:
                    finished.add(ident)
        assert actual == expected
        assert finished == set(expected)
