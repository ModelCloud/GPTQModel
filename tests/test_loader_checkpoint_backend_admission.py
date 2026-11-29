# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0
# GPU=-1
"""Checkpoint-layout -> backend admission keeps the per-format rules the loader wrote out by hand."""

from types import SimpleNamespace

import pytest

from gptqmodel.models.loader import _CHECKPOINT_BACKENDS, _ROTATION_BACKENDS, _admit_checkpoint_backend
from gptqmodel.quantization import FORMAT, METHOD
from gptqmodel.utils.backend import BACKEND


B = BACKEND
GPTQ, AWQ = METHOD.GPTQ, METHOD.AWQ
# layout, quant method -> (backends kept as requested, AUTO's resolution, error type, rejection of GPTQ_EXLLAMA_V2)
EXPECTED = {
    ("Q1_0", GPTQ): ({B.GGUF_TORCH, B.GGUF_TRITON, B.MLX}, B.AUTO, ValueError,
                     "Native Q1_0 GGUF checkpoints support AUTO, GGUF_TORCH, GGUF_TRITON, or MLX. "
                     "Actual backend: `BACKEND.GPTQ_EXLLAMA_V2`."),
    ("Q2_0", GPTQ): ({B.GGUF_TORCH, B.MLX}, B.GGUF_TORCH, ValueError,
                     "Native Q2_0 GGUF checkpoints require GGUF_TORCH or MLX. Actual backend: `BACKEND.GPTQ_EXLLAMA_V2`."),
    (FORMAT.EXL3, GPTQ): ({B.EXL3_EXLLAMA_V3, B.EXL3_TORCH, B.MLX}, B.AUTO, TypeError,
                          "FORMAT.EXL3 requires AUTO, EXL3_EXLLAMA_V3, EXL3_TORCH, or MLX backend."),
    (FORMAT.BITSANDBYTES, GPTQ): ({B.BITSANDBYTES, B.MLX}, B.BITSANDBYTES, TypeError,
                                  "FORMAT.BITSANDBYTES requires AUTO, BITSANDBYTES, or MLX backend."),
    (FORMAT.MARLIN, AWQ): ({B.MARLIN, B.MLX}, B.MARLIN, TypeError,
                           "FORMAT.MARLIN requires BACKEND.AUTO or BACKEND.MARLIN: actual = `BACKEND.GPTQ_EXLLAMA_V2`."),
    (FORMAT.BITBLAS, GPTQ): ({B.GPTQ_BITBLAS, B.MLX}, B.GPTQ_BITBLAS, TypeError,
                             "FORMAT.BITBLAS requires BACKEND.AUTO or BACKEND.GPTQ_BITBLAS: "
                             "actual = `BACKEND.GPTQ_EXLLAMA_V2`."),
    (FORMAT.BITBLAS, AWQ): ({B.AWQ_BITBLAS, B.MLX}, B.AWQ_BITBLAS, TypeError,
                            "FORMAT.BITBLAS requires BACKEND.AUTO or BACKEND.AWQ_BITBLAS: "
                            "actual = `BACKEND.GPTQ_EXLLAMA_V2`."),
    ("rotation", GPTQ): ({B.GPTQ_TORCH, B.GPTQ_TRITON, B.GPTQ_W4AFP8, B.GPTQ_W4A_NVFP4}, B.GPTQ_TORCH,
                         NotImplementedError,
                         "`rotation` is only supported with `gptq_torch`, `gptq_triton`, `gptq_w4afp8`, or "
                         "`gptq_w4a_nvfp4` backend, got `BACKEND.GPTQ_EXLLAMA_V2`."),
}


def test_table_covers_exactly_the_restricted_layouts():
    assert set(_CHECKPOINT_BACKENDS) == {key for key, _ in EXPECTED} - {"rotation"}


@pytest.mark.parametrize(("key", "method"), list(EXPECTED), ids=str)
def test_every_backend_gets_the_old_verdict(key, method):
    kept, auto, error, rejection = EXPECTED[key, method]
    qcfg = SimpleNamespace(quant_method=method)
    entry = _ROTATION_BACKENDS if key == "rotation" else _CHECKPOINT_BACKENDS[key]
    for backend in BACKEND:
        if backend == B.AUTO:
            assert _admit_checkpoint_backend(entry, backend, qcfg) == auto
        elif backend in kept:
            assert _admit_checkpoint_backend(entry, backend, qcfg) == backend
        else:
            with pytest.raises(error) as raised:
                _admit_checkpoint_backend(entry, backend, qcfg)
            assert str(raised.value) == rejection.replace("BACKEND.GPTQ_EXLLAMA_V2", str(backend))
            assert type(raised.value) is error


def test_unrestricted_layout_passes_every_backend_through():
    for backend in BACKEND:
        assert _admit_checkpoint_backend(_CHECKPOINT_BACKENDS.get(FORMAT.GPTQ), backend, None) is backend
