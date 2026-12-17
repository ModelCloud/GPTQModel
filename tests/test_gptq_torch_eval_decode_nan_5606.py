# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0

"""The GPTQ_TORCH eval decode must stay finite for finite inputs (#5606).

The packed fixture decodes to ``(15 - 0) * 8192 = 122880`` on every element.
That weight is finite in FP32 and exactly representable in BF16, but not in
FP16. The eval fast path used to multiply in the stored FP16 scale dtype, so
the linear returned NaN (``0 * inf``) and the embedding returned inf. The
train-mode decode and both embedding lookup routes must agree with an
independently computed BF16 oracle.
"""

import pytest
import torch

from gptqmodel.nn_modules.qlinear.torch import TorchLinear, TorchQuantEmbeddings
from gptqmodel.quantization import FORMAT


BITS = 4
GROUP_SIZE = 32
FEATURES = 32
SCALE = 8192.0
DECODED = ((1 << BITS) - 1) * SCALE  # 122880
X_VALUE = 0.25


def _fixture(cls, *, bits: int = BITS, scale: float = SCALE, compile: bool = False):
    module = cls(
        bits=bits,
        group_size=GROUP_SIZE,
        sym=False,
        desc_act=False,
        in_features=FEATURES,
        out_features=FEATURES,
        bias=False,
        format=FORMAT.GPTQ_V2,
        compile=compile,
    )
    module.qweight.fill_(-1)  # every packed code is at its maximum
    module.qzeros.zero_()
    module.scales.fill_(scale)
    module.post_init()
    return module


def _linear_oracle(dtype: torch.dtype) -> torch.Tensor:
    x = torch.zeros(1, FEATURES, dtype=torch.float64)
    x[:, 0] = X_VALUE
    weight = torch.full((FEATURES, FEATURES), DECODED, dtype=torch.float64)
    return (x @ weight).to(dtype)


@pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float16])
def test_torch_linear_eval_decode_matches_the_wide_oracle(dtype):
    module = _fixture(TorchLinear)
    x = torch.zeros(1, FEATURES, dtype=dtype)
    x[:, 0] = X_VALUE
    oracle = _linear_oracle(dtype)

    module.eval()
    weights = module.dequantize_weight()
    assert torch.isfinite(weights).all(), "eval dequantize returned a non-finite weight"
    torch.testing.assert_close(
        weights.double(),
        torch.full_like(weights.double(), DECODED),
        rtol=0,
        atol=0,
    )
    with torch.inference_mode():
        eval_out = module(x)

    module.train()
    train_out = module(x)

    for name, out in (("eval", eval_out), ("train", train_out)):
        assert torch.isfinite(out).all(), f"{name} forward returned {out.flatten()[:4]}"
        torch.testing.assert_close(out, oracle, rtol=0, atol=0)


@pytest.mark.parametrize("bits", [3, 4])
def test_torch_decode_widens_fp16_request_for_out_of_range_weight(bits):
    scale = 2.0**14
    module = _fixture(TorchLinear, bits=bits, scale=scale).eval()
    expected = torch.full((FEATURES, FEATURES), ((1 << bits) - 1) * scale, dtype=torch.float32)

    weights = module.dequantize_weight(dtype=torch.float16)
    assert torch.isfinite(weights).all()
    torch.testing.assert_close(weights, expected, rtol=0, atol=0)


@pytest.mark.parametrize("bits", [3, 4])
def test_torch_fp64_fallback_widens_fp32_request(bits, monkeypatch):
    scale = 2.0**126
    module = _fixture(TorchLinear, bits=bits).to(dtype=torch.bfloat16).eval()
    module.scales.fill_(scale)
    # Exercise the Torch fallback with Triton eligibility simulated on CPU.
    monkeypatch.setattr(module, "_triton_dequant_enabled", True)
    monkeypatch.setattr(module, "_can_use_triton_dequant", lambda: True)
    expected = torch.full((FEATURES, FEATURES), ((1 << bits) - 1) * scale, dtype=torch.float64)

    weights = module.dequantize_weight(dtype=torch.float32)
    assert torch.isfinite(weights).all()
    torch.testing.assert_close(weights, expected, rtol=0, atol=0)


def test_torch_quant_embeddings_eval_decode_matches_both_lookup_routes():
    module = _fixture(TorchQuantEmbeddings)
    module.set_embedding_output_dtype(torch.bfloat16)
    module.eval()

    input_ids = torch.tensor([0, 7])
    oracle = torch.full((2, FEATURES), DECODED, dtype=torch.bfloat16)

    # Small table: the whole-table F.embedding path.
    whole_table = module(input_ids)
    assert torch.isfinite(whole_table).all(), f"whole-table lookup returned {whole_table.flatten()[:4]}"
    torch.testing.assert_close(whole_table, oracle, rtol=0, atol=0)

    # Force the large-table row gather, which multiplies the gathered scales.
    module.EMBEDDING_ROW_DECODE_MIN_TABLE_BYTES = 0
    module.EMBEDDING_ROW_DECODE_VOCAB_DIVISOR = 1
    assert module._embedding_row_decode_eligible(input_ids)
    row_gather = module(input_ids)
    assert torch.isfinite(row_gather).all(), f"row lookup returned {row_gather.flatten()[:4]}"
    torch.testing.assert_close(row_gather, oracle, rtol=0, atol=0)
