# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0
"""CDQuant/ReCast forward bounds output assembly and avoids per-tile host reads."""

import weakref

import pytest
import torch
from torch.utils._python_dispatch import TorchDispatchMode

from gptqmodel.nn_modules.qlinear.cdquant import CDQuantLinear
from gptqmodel.nn_modules.qlinear.recast import ReCastLinear
from gptqmodel.quantization import FORMAT


DEVICES = ["cpu"] + (["cuda"] if torch.cuda.is_available() else [])


class _LiveBytesProbe(TorchDispatchMode):
    """Peak live storage bytes of tensors produced by Torch ops during one call."""

    def __init__(self, ignore=()):
        super().__init__()
        self._refs = {}
        self.peak = 0
        self._ignore = {
            tensor.untyped_storage().data_ptr()
            for tensor in ignore
            if isinstance(tensor, torch.Tensor) and tensor.numel() > 0
        }

    def _clean(self):
        for ptr in [ptr for ptr, (ref, _) in self._refs.items() if ref() is None]:
            del self._refs[ptr]

    def _track(self, result):
        if isinstance(result, torch.Tensor):
            items = [result]
        elif isinstance(result, (tuple, list)):
            items = [item for item in result if isinstance(item, torch.Tensor)]
        else:
            items = []
        self._clean()
        for tensor in items:
            if tensor.numel() == 0:
                continue
            storage = tensor.untyped_storage()
            ptr = storage.data_ptr()
            if ptr in self._refs or ptr in self._ignore:
                continue
            self._refs[ptr] = (weakref.ref(storage), storage.nbytes())
        self.peak = max(
            self.peak, sum(size for _, size in self._refs.values())
        )

    def __torch_dispatch__(self, func, types, args=(), kwargs=None):
        result = func(*args, **(kwargs or {}))
        self._track(result)
        return result


class _ScalarReads(TorchDispatchMode):
    """Count host-visible scalar reads (``_local_scalar_dense``) during one call."""

    def __init__(self):
        super().__init__()
        self.count = 0

    def __torch_dispatch__(self, func, types, args=(), kwargs=None):
        self.count += int(func is torch.ops.aten._local_scalar_dense.default)
        return func(*args, **(kwargs or {}))


def _module(kind: str, *, in_features: int, out_features: int, dtype: torch.dtype):
    if kind == "cdquant":
        module = CDQuantLinear(
            bits=2,
            in_features=in_features,
            out_features=out_features,
            group_size=128,
            bias=True,
            format=FORMAT.CDQUANT,
            dtype=dtype,
        )
        module.cdquant_codes.random_(0, 256)
        module.cdquant_scales.uniform_(0.25, 1.0)
        module.cdquant_offsets.uniform_(-1.0, 1.0)
    else:
        module = ReCastLinear(
            bits=2,
            in_features=in_features,
            out_features=out_features,
            group_size=128,
            sym=kind != "asymmetric",
            recast_mode="signed" if kind == "recast" else kind,
            bias=True,
            format=FORMAT.RECAST,
            dtype=dtype,
        )
        if kind == "ternary":
            module.recast_codes.random_(0, 243)
            tail = in_features % 5
            if tail:
                module.recast_codes[:, -1].remainder_(3**tail)
        else:
            module.recast_codes.random_(0, 256)
        module.recast_scales.uniform_(0.25, 1.0)
        if kind == "asymmetric":
            module.recast_zeros.random_(0, 4)
    module.bias.uniform_(-1, 1)
    module.post_init()
    return module


def _tiled_cat_reference(module, x: torch.Tensor) -> torch.Tensor:
    """Decode fixture bytes independently and preserve the old reduction shapes."""

    columns = torch.arange(module.in_features, device=x.device)
    groups = columns // module.group_size
    if isinstance(module, CDQuantLinear):
        codes = (module.cdquant_codes[:, columns // 4] >> (2 * (columns % 4))) & 3
        weight = module.cdquant_scales[:, groups].float() * codes.float()
        weight += module.cdquant_offsets[:, groups].float()
    else:
        if module.recast_mode == "ternary":
            codes = (module.recast_codes[:, columns // 5] // (3 ** (columns % 5))) % 3
            centered = codes.float() - 1
        else:
            codes = (module.recast_codes[:, columns // 4] >> (2 * (columns % 4))) & 3
            zeros = module.recast_zeros
            centered = codes.float() - (2 if zeros is None else zeros[:, groups].float())
        weight = module.recast_scales[:, groups].float() * centered

    rows = module.input_rows(x)
    dtype = x.dtype
    flat = x.reshape(rows, module.in_features).to(torch.float32)
    rows_per_tile = max(1, module.DECODE_TILE_VALUES // max(1, module.in_features))
    chunks = []
    for start in range(0, module.out_features, rows_per_tile):
        stop = min(start + rows_per_tile, module.out_features)
        y = torch.nn.functional.linear(flat, weight[start:stop])
        if module.bias is not None:
            y = y + module.bias[start:stop]
        chunks.append(y)
    out = chunks[0] if len(chunks) == 1 else torch.cat(chunks, dim=-1)
    return out.reshape(*x.shape[:-1], module.out_features).to(dtype)


@pytest.mark.parametrize("kind", ("cdquant", "recast", "asymmetric", "ternary"))
@pytest.mark.parametrize("dtype", (torch.float16, torch.bfloat16, torch.float32))
@pytest.mark.parametrize("device", DEVICES)
@pytest.mark.parametrize("out_features", (96, 101, 9, 3))
def test_tiled_forward_matches_cat_reference_bitwise(
    kind, dtype, device, out_features
):
    torch.manual_seed(11)
    module = _module(
        kind, in_features=64, out_features=out_features, dtype=dtype
    ).to(device)
    module.DECODE_TILE_VALUES = 8 * module.in_features
    x = torch.randn(5, 64, device=device, dtype=dtype)
    with torch.inference_mode():
        actual = module(x)
        expected = _tiled_cat_reference(module, x)
    assert actual.dtype == dtype
    assert torch.equal(actual, expected)


@pytest.mark.parametrize("kind", ("cdquant", "recast", "asymmetric", "ternary"))
@pytest.mark.parametrize("device", DEVICES)
def test_tiled_forward_does_not_read_device_scalars(kind, device):
    module = _module(
        kind, in_features=64, out_features=32, dtype=torch.float16
    ).to(device)
    module.DECODE_TILE_VALUES = 8 * module.in_features
    assert module.out_features > module.DECODE_TILE_VALUES // module.in_features
    x = torch.randn(8, 64, device=device, dtype=torch.float16)
    with torch.no_grad():
        with _ScalarReads() as probe:
            out = module(x)
    assert out.shape == (8, 32)
    assert probe.count == 0, f"{kind} forward read {probe.count} device scalars"


@pytest.mark.parametrize("kind", ("cdquant", "recast", "asymmetric", "ternary"))
@pytest.mark.parametrize("device", DEVICES)
@pytest.mark.parametrize("assign", (False, True))
def test_state_dict_load_revalidates_forward_payload(kind, device, assign):
    module = _module(
        kind, in_features=64, out_features=9, dtype=torch.float32
    ).to(device)
    module.DECODE_TILE_VALUES = 8 * module.in_features
    state = {name: tensor.clone() for name, tensor in module.state_dict().items()}
    scale_name = "cdquant_scales" if kind == "cdquant" else "recast_scales"
    scale = state[scale_name][-1, 0].item()
    state[scale_name][-1, 0] = float("nan")
    x = torch.randn(3, 64, device=device)

    module.load_state_dict(state, assign=assign)
    with torch.no_grad(), pytest.raises(ValueError, match="scales contain.*non-finite"):
        module(x)

    # Retry on a fresh module. A successful forward fixes the module's weights and dtype.
    restored = _module(kind, in_features=64, out_features=9, dtype=torch.float32).to(device)
    restored.DECODE_TILE_VALUES = module.DECODE_TILE_VALUES
    state[scale_name][-1, 0] = scale
    restored.load_state_dict(state, assign=assign)
    with torch.no_grad():
        expected = _tiled_cat_reference(restored, x)
        actual = restored(x)
        with _ScalarReads() as probe:
            repeated = restored(x)
    assert torch.equal(actual, expected)
    assert torch.equal(repeated, expected)
    assert probe.count == 0


@pytest.mark.parametrize("kind", ("cdquant", "recast"))
@pytest.mark.parametrize("device", DEVICES)
def test_tiled_forward_live_output_assembly_is_bounded(kind, device):
    module = _module(
        kind, in_features=128, out_features=512, dtype=torch.bfloat16
    ).to(device)
    module.DECODE_TILE_VALUES = 8 * module.in_features
    x = torch.randn(64, 128, device=device, dtype=torch.bfloat16)
    with torch.no_grad():
        probe = _LiveBytesProbe(ignore=(x,))
        with probe:
            out = module(x)
    assert out.shape == (64, 512)
    # The old chunk list plus concatenated FP32 output held 0.27 MiB live.
    assert probe.peak < 192 * 1024, (
        f"{kind} forward held {probe.peak / 1024:.1f} KiB of live tensors"
    )


@pytest.mark.skipif(not torch.cuda.is_available(), reason="needs a CUDA/ROCm device")
@pytest.mark.parametrize("kind", ("cdquant", "recast"))
def test_tiled_forward_bounds_peak_allocation(kind):
    device = torch.device("cuda")
    in_features, out_features, rows = 1024, 4096, 2048
    module = _module(kind, in_features=in_features, out_features=out_features, dtype=torch.bfloat16).to(device)
    x = torch.randn(rows, in_features, device=device, dtype=torch.bfloat16)

    with torch.inference_mode():
        warm = module(x)
        del warm
        torch.cuda.synchronize()
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats()
        baseline = torch.cuda.memory_allocated()
        out = module(x)
        torch.cuda.synchronize()
        peak = torch.cuda.max_memory_allocated() - baseline

    assert out.shape == (rows, out_features) and out.dtype == x.dtype
    # Retaining every FP32 tile and then concatenating a second FP32 output
    # peaked at 64 MiB on CUDA and 124 MiB on ROCm (including backend scratch).
    # Staging tiles directly into the output removes that extra full copy.
    limit_mib = 120 if torch.version.hip is not None else 56
    assert peak < limit_mib << 20, (
        f"{kind} forward peak {peak / 2**20:.1f} MiB exceeds {limit_mib} MiB"
    )
