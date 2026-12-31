# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0
"""One safetensors header read feeds the loader's shape and dtype consumers."""

import importlib
import json
import pkgutil

import torch
from safetensors.torch import save_file

import gptqmodel.nn_modules.qlinear as qlinear_pkg
import gptqmodel.utils.auto_dtype_cast  # noqa: F401  (registers AutoNF12HookedLinear)
from gptqmodel.nn_modules.qlinear import BaseQuantLinear
from gptqmodel.nn_modules.qlinear.nf12 import NF12Linear
from gptqmodel.utils.model import (
    _checkpoint_tensor_headers,
    _prepare_variable_quant_buffers,
)


# The suffix table `_prepare_variable_quant_buffers` hard-coded before the
# declarations, extended with new layouts whose shapes vary by projection.
# Each entry names the buffers declared by that `QUANT_TYPE`.
_REMOVED_SUFFIX_TABLE = {
    "bitsandbytes": ("weight_quant_state",),
    "nf12": ("nf12_escapes", "nf12_exp_base"),
    "owq": ("owq_weak_weight", "owq_weak_indices"),
    "mixllm": (
        "mixllm_w4_codes", "mixllm_w4_scales", "mixllm_w4_zeros",
        "mixllm_w8_codes", "mixllm_w8_scales", "mixllm_w4_indices", "mixllm_w8_indices",
    ),
    "squeezellm": ("squeezellm_cols", "squeezellm_vals"),
    "spqr": ("spqr_cols", "spqr_vals"),
    "slim_llm": ("slim_codes",),
}


def _all_kernel_classes():
    for info in pkgutil.iter_modules(qlinear_pkg.__path__):
        try:
            importlib.import_module(f"{qlinear_pkg.__name__}.{info.name}")
        except ImportError:
            continue  # optional backends (mlx, tvm) are absent on this host
    seen, stack = set(), [BaseQuantLinear]
    while stack:
        for sub in stack.pop().__subclasses__():
            if sub not in seen:
                seen.add(sub)
                stack.append(sub)
    return seen


def test_variable_shape_buffers_sit_on_exactly_the_old_quant_type_owners():
    classes = _all_kernel_classes()
    owners = {cls.__name__ for cls in classes if cls.VARIABLE_SHAPE_BUFFERS}
    assert {"NF12Linear", "AutoNF12HookedLinear", "BitsAndBytesLinear"} <= owners
    for cls in classes:
        expected = _REMOVED_SUFFIX_TABLE.get(getattr(cls, "QUANT_TYPE", None), ())
        assert cls.VARIABLE_SHAPE_BUFFERS == expected, cls


def test_headers_cover_file_dir_index_and_skip_malformed_shards(tmp_path):
    save_file({"a.w": torch.zeros(2, 3, dtype=torch.bfloat16), "a.u16": torch.zeros(4, dtype=torch.uint16)},
              str(tmp_path / "s1.safetensors"))
    save_file({"b.q": torch.zeros((0, 8), dtype=torch.int16), "b.s": torch.tensor(1.0)},
              str(tmp_path / "s2.safetensors"))
    (tmp_path / "broken.safetensors").write_bytes(b"not a safetensors header")
    (tmp_path / "notes.txt").write_text("not a shard")
    index = tmp_path / "model.safetensors.index.json"
    index.write_text(json.dumps({"weight_map": {
        "a.w": "s1.safetensors", "b.q": "s2.safetensors", "gone": "missing.safetensors", "bad": "broken.safetensors",
    }}))
    (tmp_path / "bad.index.json").write_text("{not json")

    expected = {
        "a.w": ((2, 3), "BF16"),
        "a.u16": ((4,), "U16"),
        "b.q": ((0, 8), "I16"),
        "b.s": ((), "F32"),
    }
    assert _checkpoint_tensor_headers(tmp_path) == expected
    assert _checkpoint_tensor_headers(str(index)) == expected
    assert _checkpoint_tensor_headers(tmp_path / "s1.safetensors") == {k: expected[k] for k in ("a.w", "a.u16")}
    assert _checkpoint_tensor_headers(tmp_path / "broken.safetensors") == {}
    assert _checkpoint_tensor_headers(tmp_path / "bad.index.json") == {}
    assert _checkpoint_tensor_headers(None) == {}


class _QuantStateOwner(torch.nn.Module):
    # A plain module, not a kernel: it stays out of backend discovery.
    VARIABLE_SHAPE_BUFFERS = ("weight_quant_state",)

    def __init__(self):
        super().__init__()
        self.register_buffer("weight_quant_state", torch.zeros(5, dtype=torch.uint8))


def test_only_the_declaring_kernel_gets_its_buffer_resized():
    def nf12():
        return NF12Linear(bits=12, in_features=64, out_features=16, bias=False)

    model = torch.nn.Module()
    model.add_module("owner", nf12())
    model.add_module("decoy", nf12())  # NF12 never declared the BnB QuantState
    model.decoy.register_buffer("weight_quant_state", torch.zeros(5, dtype=torch.uint8))
    model.add_module("state_owner", _QuantStateOwner())  # puts the name in play
    model.add_module("plain", torch.nn.Module())  # not a quant kernel at all
    model.plain.register_buffer("nf12_escapes", torch.zeros((0, 8), dtype=torch.int16))
    headers = {
        "src.owner.nf12_escapes": ((3, 8), "I16"),
        "src.owner.nf12_packed": ((99, 1), "U8"),  # geometry-sized, never resized
        "src.decoy.weight_quant_state": ((9,), "U8"),
        "src.state_owner.weight_quant_state": ((7,), "U8"),
        "src.plain.nf12_escapes": ((4, 8), "I16"),
        "src.missing.nf12_escapes": ((6, 8), "I16"),
    }

    _prepare_variable_quant_buffers(model, headers, lambda name: name.removeprefix("src."))

    assert model.owner.nf12_escapes.shape == (3, 8)
    assert model.owner.nf12_escapes.dtype == torch.int16
    assert model.owner.nf12_packed.shape == (16, 96)
    assert model.state_owner.weight_quant_state.shape == (7,)
    assert model.decoy.weight_quant_state.shape == (5,)
    assert model.plain.nf12_escapes.shape == (0, 8)


def test_alias_only_nf12_load_does_not_copy_variable_escape_table(tmp_path, monkeypatch):
    from gptqmodel.quantization.nf12 import quantize_nf12_weight
    from gptqmodel.utils import model as loader
    from gptqmodel.weight_loader import Placement

    class Holder(torch.nn.Module):
        def tie_weights(self, **kwargs):
            pass

    source = NF12Linear(bits=12, in_features=64, out_features=16)
    weight = torch.ones((16, 64), dtype=torch.bfloat16)
    weight[:, ::2] = 2.0**-40
    source.load_quant_result(quantize_nf12_weight(weight, exp_base=64))
    assert source.nf12_escapes.shape == (128, 8)
    path = tmp_path / "model.safetensors"
    save_file({f"legacy.{name}": value for name, value in source.state_dict().items()}, path)
    model = Holder()
    model.native = NF12Linear(bits=12, in_features=64, out_features=16)

    copied = []
    original = loader._write_safetensors_with_converted_header

    def track(*args, **kwargs):
        copied.append(args[0])
        return original(*args, **kwargs)

    monkeypatch.setattr(loader, "_write_safetensors_with_converted_header", track)
    loader.load_weights(
        model, src=path, placement=Placement({"": "cpu"}),
        dtype=torch.bfloat16, strict=True, key_converter=lambda name: name.replace("legacy.", "native."),
    )
    for name, value in source.state_dict().items():
        assert torch.equal(model.native.state_dict()[name], value)
    x = torch.arange(128, dtype=torch.bfloat16).reshape(2, 64) / 64
    assert torch.equal(model.native(x), source(x))
    assert not copied
