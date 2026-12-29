# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0
"""Mamba2-family mixers keep the scan output in float32 through the gated norm."""

import json

import pytest
import torch
from native_parity_naming import canonical_name

from tests.test_native_port_parity import FIXTURES, _class_inputs, _classes, _copy_oracle_state, _flatten, _inputs


FAMILIES = ("zamba2", "granitemoehybrid", "nemotron_h", "falcon_h1")
DTYPES = (torch.float16, torch.bfloat16)


@pytest.mark.parametrize("family", FAMILIES)
@pytest.mark.parametrize("dtype", DTYPES)
def test_mamba_mixer_norm_preserves_float32_scan_output(family, dtype):
    spec = json.loads((FIXTURES / f"{family}.json").read_text())
    native_config_class, local_config_class = _classes(family, spec["config_module"], spec["config_class"])
    module, name = next(
        item for item in spec["model_classes"] if item[1].endswith(("ForCausalLM", "ForConditionalGeneration"))
    )
    native_class, local_class = _classes(family, module, name)
    torch.manual_seed(0)
    native = native_class(native_config_class.from_dict(dict(spec["config"]))).eval()
    torch.manual_seed(0)
    local = local_class(local_config_class.from_dict(dict(spec["config"]))).eval()
    _copy_oracle_state(native, local)

    local_parameters = {canonical_name(key): value for key, value in local.named_parameters()}
    for native_name, native_parameter in native.named_parameters():
        canonical = canonical_name(native_name)
        if canonical.endswith(".weight") and ("norm" in canonical.split(".")[-2] or "layernorm" in canonical):
            local_parameter = local_parameters.get(canonical)
            if local_parameter is not None and local_parameter.shape == native_parameter.shape:
                with torch.no_grad():
                    value = torch.randn_like(native_parameter) * 0.2 + 1.0
                    native_parameter.copy_(value)
                    local_parameter.copy_(value)

    native, local = native.to(dtype), local.to(dtype)
    inputs = {
        key: (value.to(dtype) if isinstance(value, torch.Tensor) and value.is_floating_point() else value)
        for key, value in _class_inputs(name, _inputs(family, spec)).items()
    }
    with torch.inference_mode():
        expected = _flatten(native(**inputs))
        actual = _flatten(local(**inputs))
    for want, got in zip(expected, actual, strict=True):
        if want.is_floating_point():
            torch.testing.assert_close(got.float(), want.float(), atol=0, rtol=0)
