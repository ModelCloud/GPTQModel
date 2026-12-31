from importlib.util import find_spec

import pytest

from gptqmodel.utils.backend import BACKEND, normalize_backend


def test_gptq_triton_is_no_longer_discoverable():
    assert "GPTQ_TRITON" not in BACKEND.__members__
    assert find_spec("gptqmodel.nn_modules.qlinear.tritonv2") is None


@pytest.mark.parametrize("selector", ["gptq_triton", " GPTQ_TRITON ", "TritonV2"])
def test_removed_selector_without_method(selector):
    with pytest.raises(ValueError, match="GPTQ_TORCH"):
        normalize_backend(selector)


@pytest.mark.parametrize("method", ["gptq", "qesc"])
@pytest.mark.parametrize("selector", ["triton", BACKEND.TRITON])
def test_gptq_rejects_shared_triton_alias(method, selector):
    with pytest.raises(ValueError, match="GPTQ_TORCH"):
        normalize_backend(selector, quant_method=method)
    assert normalize_backend("torch", quant_method=method) is BACKEND.GPTQ_TORCH


@pytest.mark.parametrize("method", ["gguf", "mdbf", "macaq"])
def test_other_formats_keep_shared_triton_alias(method):
    assert normalize_backend("triton", quant_method=method) is BACKEND[f"{method.upper()}_TRITON"]
