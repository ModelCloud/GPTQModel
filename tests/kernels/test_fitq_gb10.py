# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0
"""GB10 (SM 12.1) FITQ tuning: split selection, native arch flags, MMA tiles."""

from types import SimpleNamespace

import pytest
import torch

from gptqmodel.nn_modules.qlinear import fitq as fitq_module
from gptqmodel.nn_modules.qlinear.fitq import FITQCudaLinear, FITQLinear
from gptqmodel.quantization import fitq_codec as codec
from gptqmodel.quantization.fitq import FITQQuantResult, fitq_rotation_blocks, fitq_signs


def _gb10_available() -> bool:
    if not torch.cuda.is_available() or torch.version.hip is not None:
        return False
    return torch.cuda.get_device_capability(0) == (12, 1)


def _result(name, n, k, seed=0):
    code = codec.get_code(name)
    g = torch.Generator().manual_seed(seed)
    rot_in, rot_out = fitq_rotation_blocks(n, k)
    return FITQQuantResult(
        code=name,
        unit=code.default_unit,
        streams=torch.randint(-2**31, 2**31 - 1, ((n // 16) * (k // 16), code.W), generator=g, dtype=torch.int64).to(torch.int32),
        s_row=(torch.rand(n, generator=g) * 0.05 + 0.01).to(torch.float16),
        sign_in=codec.pack_signs(fitq_signs(k, seed, "in")),
        sign_out=codec.pack_signs(fitq_signs(n, seed, "out")),
        rot_in=rot_in,
        rot_out=rot_out,
    )


def test_gb10_gemv_splits_target_stream_latency(monkeypatch):
    """GB10 needs more K splits than the SM80-era two-blocks-per-SM default."""

    monkeypatch.setattr(torch.cuda, "get_device_properties", lambda device: SimpleNamespace(multi_processor_count=48))
    monkeypatch.setattr(fitq_module, "cuda_capability", lambda device: (12, 1))
    # Split selection uses geometry only. No packed weights or GPU runtime are needed.
    geometry = SimpleNamespace(in_features=8192, out_features=8192)

    # 512 K tiles: 32 per split for a single row, 16 per split once the fp32
    # activation slice is re-read for every row.
    assert FITQCudaLinear._splits(geometry, {}, torch.device("cuda", 0), 1) == 16
    assert FITQCudaLinear._splits(geometry, {}, torch.device("cuda", 0), 8) == 32

    # The same shape on Ada keeps the original two-in-flight formula.
    monkeypatch.setattr(torch.cuda, "get_device_properties", lambda device: SimpleNamespace(multi_processor_count=128))
    monkeypatch.setattr(fitq_module, "cuda_capability", lambda device: (8, 9))
    assert FITQCudaLinear._splits(geometry, {}, torch.device("cuda", 0), 1) == 2


def test_fitq_adds_native_sm121_for_gb10(monkeypatch):
    """The JIT build must carry a sm_121 cubin next to Torch's sm_120 target."""

    from gptqmodel.utils import fitq

    visible = ["-gencode=arch=compute_120,code=sm_120"]
    monkeypatch.setattr(fitq.torch.version, "hip", None, raising=False)
    monkeypatch.setattr(fitq.torch.version, "cuda", "13.2", raising=False)
    monkeypatch.setattr(fitq.torch.cuda, "device_count", lambda: 1)
    monkeypatch.setattr(fitq, "cuda_capability", lambda device: (12, 1))
    monkeypatch.setattr(fitq, "resolved_cuda_arch_flags", lambda: list(visible))

    assert fitq._fitq_cuda_arch_flags() == [
        "-gencode=arch=compute_120,code=sm_120",
        "-gencode=arch=compute_121,code=sm_121",
    ]

    # CUDA 12 toolchains do not know sm_121; let Torch select its own targets.
    monkeypatch.setattr(fitq.torch.version, "cuda", "12.8", raising=False)
    assert fitq._fitq_cuda_arch_flags() == []

    # Non-GB10 hosts keep Torch's arch expansion untouched.
    monkeypatch.setattr(fitq.torch.version, "cuda", "13.2", raising=False)
    monkeypatch.setattr(fitq, "cuda_capability", lambda device: (8, 9))
    assert fitq._fitq_cuda_arch_flags() == []


@pytest.mark.skipif(not _gb10_available(), reason="GB10 (SM 12.1) device required")
@pytest.mark.parametrize("m", (9, 16, 32, 64))
def test_gb10_mma_token_tiles_match_torch(m):
    """The MT-specialized bf16 MMA path must stay within its activation tolerance."""

    n, k = 1024, 2048
    res = _result("t3", n, k)
    lin = torch.nn.Linear(k, n, bias=True)
    ref = FITQLinear(bits=3, in_features=k, out_features=n, bias=True)
    nat = FITQCudaLinear(bits=3, in_features=k, out_features=n, bias=True)
    ref.pack(lin, fitq_result=res)
    nat.pack(lin, fitq_result=res)
    ref, nat = ref.cuda(), nat.cuda()
    # fp32 activations use the fp32 GEMM path, so exercise the bf16 MMA tiles.
    x = torch.randn(m, k, device="cuda", dtype=torch.bfloat16)
    y_ref, y_nat = ref(x), nat(x)
    rel = ((y_nat.float() - y_ref.float()).norm() / y_ref.float().norm()).item()
    assert rel < 1e-2, (m, rel)
