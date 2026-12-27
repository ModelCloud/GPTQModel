# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0
"""BitBLAS tuning is selected by KernelConfig, never BITBLAS_ENABLE_TUNING."""

from __future__ import annotations

import pytest
import torch
import torch.nn as nn

from gptqmodel.quantization import FORMAT, METHOD, QuantizeConfig
from gptqmodel.utils import bitblas as bitblas_utils
from gptqmodel.utils.kernel import KernelConfig, configure_kernel, reset_kernel_config


@pytest.fixture(autouse=True)
def _clean_policy():
    reset_kernel_config()
    try:
        yield
    finally:
        reset_kernel_config()


def _qcfg(**kwargs):
    return QuantizeConfig(bits=4, group_size=32, desc_act=False, sym=True, **kwargs)


def test_tuning_default_preserves_repack_policy(monkeypatch):
    monkeypatch.delenv("BITBLAS_ENABLE_TUNING", raising=False)

    assert bitblas_utils._should_enable_bitblas_tuning(repack=True) is False
    assert bitblas_utils._should_enable_bitblas_tuning(repack=False) is True


def test_retired_tuning_env_is_ignored(monkeypatch):
    monkeypatch.setenv("BITBLAS_ENABLE_TUNING", "1")
    assert bitblas_utils._should_enable_bitblas_tuning(repack=True) is False

    monkeypatch.setenv("BITBLAS_ENABLE_TUNING", "0")
    assert bitblas_utils._should_enable_bitblas_tuning(repack=False) is True


@pytest.mark.parametrize(("enabled", "repack"), [(True, True), (False, False)])
def test_kernel_config_selects_tuning(enabled, repack, monkeypatch):
    # The opposite ambient value must not override the explicit config.
    monkeypatch.setenv("BITBLAS_ENABLE_TUNING", "0" if enabled else "1")
    qcfg = _qcfg(kernel=KernelConfig(bitblas_enable_tuning=enabled))

    assert bitblas_utils._should_enable_bitblas_tuning(repack=repack, qcfg=qcfg) is enabled


def test_process_policy_applies_when_no_owner():
    configure_kernel(KernelConfig(bitblas_enable_tuning=True))

    assert bitblas_utils._should_enable_bitblas_tuning(repack=True) is True


def test_convert_to_bitblas_passes_configured_tuning(monkeypatch):
    captured = {}

    class _SourceQuantLinear(nn.Module):
        def __init__(self):
            super().__init__()
            self.in_features = 32
            self.out_features = 64
            self.bias = None

    class _ReplacementBitblas(nn.Module):
        def __init__(self, **kwargs):
            super().__init__()
            captured.update(kwargs)
            self.in_features = kwargs["in_features"]
            self.out_features = kwargs["out_features"]
            self.bias = None

    monkeypatch.setattr(
        bitblas_utils, "_select_bitblas_kernel_class", lambda qcfg: _ReplacementBitblas
    )
    model = nn.Module()
    model.proj = _SourceQuantLinear()
    qcfg = _qcfg(
        format=FORMAT.BITBLAS,
        quant_method=METHOD.GPTQ,
        pack_dtype=torch.int32,
        # The historical repack=False default is True; the explicit config wins.
        kernel=KernelConfig(bitblas_enable_tuning=False),
    )

    bitblas_utils.convert_to_bitblas(
        model,
        _SourceQuantLinear,
        qcfg,
        sym=True,
        desc_act=False,
        repack=False,
        dtype=torch.bfloat16,
    )

    assert isinstance(model.proj, _ReplacementBitblas)
    assert captured["enable_tuning"] is False


def test_retired_env_var_is_reported(monkeypatch):
    import gptqmodel

    monkeypatch.setattr(gptqmodel, "_WARNED_RETIRED_KERNEL_ENV_VARS", set())
    monkeypatch.setenv("BITBLAS_ENABLE_TUNING", "1")

    assert "BITBLAS_ENABLE_TUNING" in gptqmodel.warn_retired_kernel_env_vars()
