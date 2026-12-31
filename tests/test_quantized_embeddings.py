# SPDX-FileCopyrightText: 2024-2025 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0
# Contact: qubitium@modelcloud.ai, x.com/qubitium

import json
import math
import subprocess
import sys
import warnings
from pathlib import Path

import pytest
import torch
import torch.nn as nn
import torch.nn.functional as F
from safetensors.torch import save_file

from gptqmodel.kernel_capabilities import KERNEL_FEATURE
from gptqmodel.nn_modules.qlinear.torch import TorchQuantEmbeddings
from gptqmodel.quantization import FORMAT
from gptqmodel.utils.model import find_modules, is_embeddings_module_quantized


def test_find_modules_includes_embeddings():
    model = nn.Module()
    model.embed_tokens = nn.Embedding(16, 8)
    model.proj = nn.Linear(8, 8)

    modules = find_modules(model)

    assert modules["embed_tokens"] is model.embed_tokens
    assert modules["proj"] is model.proj


def test_quantized_embedding_detection_reads_safetensors_keys(tmp_path):
    save_file(
        {
            "model.embed_tokens.qweight": torch.zeros((2, 2), dtype=torch.int32),
            "model.embed_tokens.scales": torch.ones((2, 2), dtype=torch.float16),
            "lm_head.weight": torch.zeros((2, 2), dtype=torch.float16),
        },
        tmp_path / "model.safetensors",
    )

    assert is_embeddings_module_quantized(
        model_dir=str(tmp_path),
        input_embed_name="model.embed_tokens",
        output_embed_name="lm_head",
    ) == (True, False)


def test_quantized_embedding_detection_reads_sharded_index(tmp_path):
    index = {
        "weight_map": {
            "model.embed_tokens.weight": "model-00001-of-00002.safetensors",
            "lm_head.qweight": "model-00002-of-00002.safetensors",
            "lm_head.qzeros": "model-00002-of-00002.safetensors",
        }
    }
    (tmp_path / "model.safetensors.index.json").write_text(json.dumps(index), encoding="utf-8")

    assert is_embeddings_module_quantized(
        model_dir=str(tmp_path),
        input_embed_name="model.embed_tokens",
        output_embed_name="lm_head",
    ) == (False, True)


def test_embedding_kernel_is_role_only():
    assert (KERNEL_FEATURE.BACKEND_SELECTION in TorchQuantEmbeddings.SUPPORTS) is False


# The row-decode gate is table-size based; use a table above the measured
# crossover so the tests exercise the row path on both CPU and GPU.
ROW_DECODE_VOCAB = 65536
ROW_DECODE_DIM = 1024


def _pack_embedding(
    bits: int,
    fmt: FORMAT,
    vocab: int,
    dim: int,
    group_size: int = 32,
    pack_dtype: torch.dtype = torch.int32,
):
    torch.manual_seed(787)
    embedding = nn.Embedding(vocab, dim)
    groups = math.ceil(vocab / group_size)
    module = TorchQuantEmbeddings(
        bits=bits,
        group_size=group_size,
        sym=True,
        desc_act=False,
        in_features=vocab,
        out_features=dim,
        pack_dtype=pack_dtype,
        bias=False,
        format=fmt,
    )
    module.pack_original(
        embedding,
        # Keep every nonzero scale in the fp16 normal range; the library
        # rejects scales that would underflow to zero on storage.
        scales=(torch.rand(dim, groups) * 0.02).clamp_min(1e-3),
        zeros=torch.randint(0, 1 << bits, (dim, groups)),
        g_idx=torch.arange(vocab, dtype=torch.int32) // group_size,
    )
    module.optimize = lambda *args, **kwargs: None
    module.post_init()
    return module.eval()


def _boundary_ids(vocab: int, pack_factor: int) -> torch.Tensor:
    """Ids around every storage-word boundary, including the 32-token one."""
    ids = {0, 1, vocab - 1, vocab - 2}
    for boundary in (pack_factor, 2 * pack_factor, 31, 32, 33, 63, 64, 65, 127, 128, 129):
        ids.update(
            token
            for token in (boundary - 1, boundary, boundary + 1)
            if 0 <= token < vocab
        )
    return torch.tensor(sorted(ids), dtype=torch.long).reshape(1, -1)


@pytest.mark.parametrize(
    "bits,fmt",
    [(bits, FORMAT.GPTQ_V2) for bits in (2, 3, 4, 8)]
    + [(bits, FORMAT.GPTQ_P) for bits in (2, 3, 4, 5, 6, 7, 8)],
)
@pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16])
def test_embedding_row_decode_matches_full_table(bits, fmt, dtype):
    vocab = ROW_DECODE_VOCAB if fmt == FORMAT.GPTQ_V2 else ROW_DECODE_DIM
    module = _pack_embedding(bits, fmt, vocab=vocab, dim=ROW_DECODE_DIM).to(dtype)
    reference = module.dequantize_weight()
    row_limit = max(
        1, module.in_features // module.EMBEDDING_ROW_DECODE_VOCAB_DIVISOR
    )

    # Boundaries of every packing width, repeated ids, and a shuffled sample
    # that crosses scale groups.
    cases = [
        torch.tensor([[0, 1, 2, 31, 32, 33, 127, 128, vocab - 1, vocab - 2, 7, 7]]),
        torch.randperm(vocab)[:row_limit].reshape(1, -1),
        torch.randint(0, vocab, (4, 3)),
    ]
    for input_ids in cases:
        torch.testing.assert_close(module(input_ids), F.embedding(input_ids, reference), rtol=0, atol=0)
        assert module(input_ids).dtype == dtype

    # A query wider than the CPU table takes the whole-table path.
    if vocab <= ROW_DECODE_DIM:
        over_limit = torch.randint(0, vocab, (1, vocab + 5))
        torch.testing.assert_close(module(over_limit), F.embedding(over_limit, reference), rtol=0, atol=0)


@pytest.mark.parametrize("pack_dtype", [torch.int8, torch.int16, torch.int32])
@pytest.mark.parametrize("bits", [2, 4, 8])
@pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16])
def test_embedding_row_decode_uses_storage_word_width(bits, pack_dtype, dtype):
    module = _pack_embedding(
        bits,
        FORMAT.GPTQ_V2,
        vocab=ROW_DECODE_VOCAB,
        dim=ROW_DECODE_DIM,
        pack_dtype=pack_dtype,
    ).to(dtype)
    reference = module.dequantize_weight()
    pack_factor = module.pack_factor

    input_ids = _boundary_ids(ROW_DECODE_VOCAB, pack_factor)
    assert (
        input_ids.numel() * module.EMBEDDING_ROW_DECODE_VOCAB_DIVISOR
        <= ROW_DECODE_VOCAB
    )

    torch.testing.assert_close(
        module(input_ids), F.embedding(input_ids, reference), rtol=0, atol=0
    )
    assert module(input_ids).dtype == dtype


@pytest.mark.parametrize("fmt", [FORMAT.GPTQ, FORMAT.GPTQ_V2, FORMAT.GPTQ_P])
@pytest.mark.parametrize("pack_dtype", [torch.int8, torch.int16, torch.int32])
@pytest.mark.parametrize("bits", [2, 4, 8])
@pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16])
def test_embedding_row_decode_all_formats_and_storage_widths(
    bits, fmt, pack_dtype, dtype
):
    # A small table keeps the full format x bits x pack_dtype matrix cheap; the
    # real table-size gate is covered by test_embedding_row_decode_matches_full_table.
    module = _pack_embedding(
        bits, fmt, vocab=512, dim=128, pack_dtype=pack_dtype
    ).to(dtype)
    module.EMBEDDING_ROW_DECODE_MIN_TABLE_BYTES = 0
    reference = module.dequantize_weight()
    input_ids = _boundary_ids(512, module.pack_factor)

    dequant_calls = []
    original = module.dequantize_weight
    module.dequantize_weight = lambda *args, **kwargs: (
        dequant_calls.append(1),
        original(*args, **kwargs),
    )[1]
    result = module(input_ids)

    # The row path, not the whole-table fallback, produced this result.
    assert dequant_calls == []
    torch.testing.assert_close(result, F.embedding(input_ids, reference), rtol=0, atol=0)
    assert result.dtype == dtype


@pytest.mark.skipif(not torch.cuda.is_available(), reason="accelerator required")
@pytest.mark.parametrize("pack_dtype", [torch.int8, torch.int16, torch.int32])
@pytest.mark.parametrize("bits", [2, 4, 8])
@pytest.mark.parametrize(
    "dtype", [torch.float16, torch.bfloat16]
)
def test_embedding_row_decode_matches_full_table_on_device(bits, pack_dtype, dtype):
    device = torch.device("cuda")
    module = _pack_embedding(
        bits, FORMAT.GPTQ_V2, vocab=512, dim=128, pack_dtype=pack_dtype
    ).to(dtype).to(device)
    module.EMBEDDING_ROW_DECODE_MIN_TABLE_BYTES = 0
    # The reference must be the portable Torch decode, not a backend-specific
    # Triton layout, so the test compares the same arithmetic on the device.
    module._triton_dequant_enabled = False
    reference = module.dequantize_weight()
    input_ids = _boundary_ids(512, module.pack_factor).to(device)

    dequant_calls = []
    original = module.dequantize_weight
    module.dequantize_weight = lambda *args, **kwargs: (
        dequant_calls.append(1),
        original(*args, **kwargs),
    )[1]
    result = module(input_ids)

    assert dequant_calls == []
    torch.testing.assert_close(result, F.embedding(input_ids, reference), rtol=0, atol=0)
    assert result.dtype == dtype


@pytest.mark.parametrize(
    "fmt", [FORMAT.GPTQ, FORMAT.GPTQ_V2, FORMAT.GPTQ_P]
)
@pytest.mark.parametrize("pack_dtype", [torch.int8, torch.int16, torch.int32])
@pytest.mark.parametrize("bits", [2, 4, 8])
def test_cpu_embedding_derives_indices_for_each_pack_width(bits, fmt, pack_dtype):
    vocab = 256
    module = _pack_embedding(
        bits, fmt, vocab=vocab, dim=64, pack_dtype=pack_dtype
    )
    state = module._embedding_row_decode_state()

    assert state is not None
    assert module.pack_dtype_bits == {
        torch.int8: 8,
        torch.int16: 16,
        torch.int32: 32,
    }[pack_dtype]
    ids = _boundary_ids(vocab, module.pack_factor)
    expected = F.embedding(ids, module.dequantize_weight())
    assert torch.equal(module(ids), expected)
    assert state.get("word_rows") is None
    assert state.get("shifts") is None


@pytest.mark.parametrize(
    "bits,fmt,pack_dtype",
    [
        (3, FORMAT.GPTQ, torch.int8),
        (3, FORMAT.GPTQ_V2, torch.int16),
        (3, FORMAT.GPTQ_P, torch.int8),
        (5, FORMAT.GPTQ_P, torch.int8),
        (6, FORMAT.GPTQ_P, torch.int16),
        (7, FORMAT.GPTQ_P, torch.int8),
    ],
)
def test_embedding_rejects_storage_widths_outside_layout_contract(
    bits, fmt, pack_dtype
):
    if bits == 3:
        ok, error = TorchQuantEmbeddings.validate(
            bits=bits,
            group_size=32,
            sym=True,
            desc_act=False,
            in_features=256,
            out_features=64,
            pack_dtype=pack_dtype,
            dtype=torch.float16,
        )
        assert not ok
        assert isinstance(error, NotImplementedError)
        return

    with pytest.raises(NotImplementedError):
        _pack_embedding(bits, fmt, vocab=256, dim=64, pack_dtype=pack_dtype)


def test_embedding_row_decode_matrix_covers_declared_support():
    assert set(TorchQuantEmbeddings.CONSTRAINTS.bits) == {2, 3, 4, 5, 6, 7, 8}
    assert set(TorchQuantEmbeddings.CONSTRAINTS.dtypes) == {
        torch.float16,
        torch.bfloat16,
    }
    assert set(TorchQuantEmbeddings.CONSTRAINTS.pack_dtypes) == {
        torch.int8,
        torch.int16,
        torch.int32,
    }


requires_accelerator = pytest.mark.skipif(
    not torch.cuda.is_available(), reason="accelerator required"
)


def _small_row_decode_embedding(device):
    module = _pack_embedding(4, FORMAT.GPTQ_V2, vocab=512, dim=128).to(torch.float16)
    module._triton_dequant_enabled = False
    module.EMBEDDING_ROW_DECODE_MIN_TABLE_BYTES = 0
    return module.to(device)


@pytest.mark.parametrize(
    "invalid_ids",
    [
        [0, 2**32, 1],
        [0, 2**32 + 1, 1],
        [0, -2**32, 1],
        [0, -2**32 + 1, 1],
        [0, 512, 1],
        [0, -1, 1],
    ],
)
def test_embedding_row_decode_rejects_out_of_range_ids(invalid_ids):
    module = _small_row_decode_embedding("cpu")
    reference = module.dequantize_weight()

    dequant_calls = []
    original = module.dequantize_weight
    module.dequantize_weight = lambda *args, **kwargs: (
        dequant_calls.append(1),
        original(*args, **kwargs),
    )[1]

    valid_ids = torch.tensor([[0, 1, 511]], dtype=torch.int64)
    torch.testing.assert_close(
        module(valid_ids), F.embedding(valid_ids, reference), rtol=0, atol=0
    )
    assert dequant_calls == []

    with pytest.raises(IndexError, match="index out of range in self"):
        module(torch.tensor(invalid_ids, dtype=torch.int64))
    assert dequant_calls == []


def test_embedding_rejects_out_of_range_int32_ids():
    module = _small_row_decode_embedding("cpu")
    with pytest.raises(IndexError, match="index out of range in self"):
        module(torch.tensor([0, 512, 1], dtype=torch.int32))


def test_embedding_full_table_rejects_out_of_range_int64_ids():
    # More lookups than vocabulary rows selects the whole-table F.embedding
    # path on CPU. Both decode paths must reject IDs that wrap in int32.
    module = _small_row_decode_embedding("cpu")
    module.EMBEDDING_ROW_DECODE_MIN_TABLE_BYTES = 1 << 60
    input_ids = torch.full((513,), 1, dtype=torch.int64)
    input_ids[1] = 2**32

    with pytest.raises(IndexError, match="index out of range in self"):
        module(input_ids)


@pytest.mark.parametrize(
    ("bits", "fmt"),
    [
        (3, FORMAT.GPTQ_V2),
        (5, FORMAT.GPTQ_P),
        (8, FORMAT.GPTQ_P),
    ],
)
@pytest.mark.parametrize("invalid_id", [512, -1, 2**32])
def test_embedding_packed_layouts_reject_out_of_range_ids(bits, fmt, invalid_id):
    module = _pack_embedding(bits, fmt, vocab=512, dim=64).to(torch.float16)
    module.EMBEDDING_ROW_DECODE_MIN_TABLE_BYTES = 0

    with pytest.raises(IndexError, match="index out of range in self"):
        module(torch.tensor([0, invalid_id, 1], dtype=torch.int64))


_ACCELERATOR_REJECTION_SCRIPT = """
import sys
import torch

from gptqmodel.nn_modules.qlinear.torch import TorchQuantEmbeddings
from gptqmodel.quantization import FORMAT

mode, width, dtype, invalid_id = sys.argv[1:]
width = int(width)
dtype = getattr(torch, dtype)
device = torch.device("cuda:0")
module = TorchQuantEmbeddings(
    bits=4,
    group_size=32,
    sym=False,
    desc_act=False,
    in_features=512,
    out_features=width,
    bias=False,
    format=FORMAT.GPTQ_V2,
    compile=False,
).to(device).eval()
with torch.no_grad():
    module.qweight.fill_(0x1234567)
    module.qzeros.zero_()
    module.scales.fill_(0.5)
module.post_init()
module._triton_dequant_enabled = False
module.EMBEDDING_ROW_DECODE_MIN_TABLE_BYTES = 0 if mode == "row" else 1 << 60
with torch.no_grad():
    output = module(torch.tensor([0, 511, 1], dtype=dtype, device=device))
torch.cuda.synchronize()
assert output.shape == (3, width)
assert output.dtype == module.scales.dtype
print("READY", flush=True)
with torch.no_grad():
    module(torch.tensor([0, int(invalid_id), 1], dtype=dtype, device=device))
torch.cuda.synchronize()
print("UNEXPECTED_SUCCESS", flush=True)
"""


@requires_accelerator
@pytest.mark.parametrize(
    ("mode", "width", "dtype", "invalid_id"),
    [
        ("row", 64, "int64", 2**32),
        ("table", 64, "int64", 2**32),
        ("table", 0, "int32", 512),
        ("table", 0, "int64", 2**32),
    ],
)
def test_embedding_accelerator_rejects_out_of_range_ids(mode, width, dtype, invalid_id):
    # The device-side bounds check poisons the accelerator context, so run
    # the invalid lookup in a child process instead of the pytest worker.
    result = subprocess.run(
        [
            sys.executable, "-c", _ACCELERATOR_REJECTION_SCRIPT,
            mode, str(width), dtype, str(invalid_id),
        ],
        cwd=Path(__file__).resolve().parents[1],
        capture_output=True,
        text=True,
        timeout=300,
    )

    assert "READY" in result.stdout, result.stderr
    assert "UNEXPECTED_SUCCESS" not in result.stdout
    assert result.returncode != 0, result.stderr
    assert (
        "device-side assert" in result.stderr or "unspecified launch failure" in result.stderr
    ), result.stderr


@requires_accelerator
@pytest.mark.parametrize("row_decode", [True, False])
def test_embedding_eager_forward_is_sync_free_on_accelerator(row_decode):
    module = _small_row_decode_embedding("cuda")
    if not row_decode:
        module.EMBEDDING_ROW_DECODE_MIN_TABLE_BYTES = 1 << 60
    input_ids = torch.tensor([[0, 1, 511]], dtype=torch.int64, device="cuda")

    with torch.no_grad():
        module(input_ids)
    torch.cuda.synchronize()

    with warnings.catch_warnings():
        warnings.simplefilter("ignore", UserWarning)
        torch.cuda.set_sync_debug_mode("error")
    try:
        with torch.no_grad():
            output = module(input_ids)
    finally:
        torch.cuda.set_sync_debug_mode("default")

    assert output.shape == (1, 3, 128)


def test_embedding_row_decode_keeps_packed_storage(monkeypatch):
    module = _pack_embedding(
        4, FORMAT.GPTQ_V2, vocab=ROW_DECODE_VOCAB, dim=ROW_DECODE_DIM
    ).to(torch.float16)
    qweight = module.qweight
    packed_bytes = qweight.untyped_storage().nbytes()

    dequant_calls = []
    original = module.dequantize_weight

    def tracked(*args, **kwargs):
        dequant_calls.append(1)
        return original(*args, **kwargs)

    monkeypatch.setattr(module, "dequantize_weight", tracked)
    with torch.inference_mode():
        for _ in range(3):
            module(torch.tensor([[1, 2, 3]]))

    # Row decode must not unpack the whole table, and the packed weights stay
    # resident (the same 4-bit words) between forwards.
    assert dequant_calls == []
    assert module.qweight is qweight
    assert module.qweight.untyped_storage().nbytes() == packed_bytes
    assert module.EMBEDDING_ROW_DECODE_VOCAB_DIVISOR >= 1
    assert module.EMBEDDING_GPU_ROW_DECODE_CHUNK >= 1


def test_embedding_row_decode_follows_weight_mutation():
    module = _pack_embedding(
        4, FORMAT.GPTQ_V2, vocab=ROW_DECODE_VOCAB, dim=ROW_DECODE_DIM
    ).to(torch.float16)
    input_ids = torch.tensor([[5, 6, 7]])
    first = module(input_ids)

    with torch.no_grad():
        module.qweight.zero_()
    second = module(input_ids)

    torch.testing.assert_close(second, F.embedding(input_ids, module.dequantize_weight()), rtol=0, atol=0)
    assert not torch.equal(first, second)
