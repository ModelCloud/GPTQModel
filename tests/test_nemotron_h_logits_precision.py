# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0
"""NemotronH returns FP32 logits and computes loss from FP32 logits."""

import json

import pytest
import torch

from tests.test_native_port_parity import FIXTURES, _class_inputs, _classes, _copy_oracle_state, _inputs


DTYPES = (torch.float16, torch.bfloat16)


@pytest.mark.parametrize("dtype", DTYPES)
def test_nemotron_h_logits_and_loss_are_float32(dtype):
    spec = json.loads((FIXTURES / "nemotron_h.json").read_text())
    native_config_class, local_config_class = _classes("nemotron_h", spec["config_module"], spec["config_class"])
    module, name = next(item for item in spec["model_classes"] if item[1].endswith("ForCausalLM"))
    native_class, local_class = _classes("nemotron_h", module, name)
    torch.manual_seed(0)
    native = native_class(native_config_class.from_dict(dict(spec["config"]))).eval()
    torch.manual_seed(0)
    local = local_class(local_config_class.from_dict(dict(spec["config"]))).eval()
    _copy_oracle_state(native, local)
    native, local = native.to(dtype), local.to(dtype)

    inputs = {
        key: (value.to(dtype) if isinstance(value, torch.Tensor) and value.is_floating_point() else value)
        for key, value in _class_inputs(name, _inputs("nemotron_h", spec)).items()
    }
    inputs["labels"] = inputs["input_ids"].clone()
    with torch.inference_mode():
        expected = native(**inputs)
        actual = local(**inputs)

    assert actual.logits.dtype == torch.float32
    torch.testing.assert_close(actual.logits, expected.logits, atol=0, rtol=0)
    torch.testing.assert_close(actual.loss, expected.loss, atol=0, rtol=0)
