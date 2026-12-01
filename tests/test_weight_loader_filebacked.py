# SPDX-FileCopyrightText: 2024-2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0
"""File-backed modules: the meta/hook-free replacement for disk offload."""

import gc
import os
import sys

import pytest
import torch
from safetensors.torch import load_file
from torch import nn

from gptqmodel.weight_loader import mapped_bytes, validate_safetensors
from gptqmodel.weight_loader.filebacked import file_back_module, is_file_backed, write_safetensors


linux_only = pytest.mark.skipif(not sys.platform.startswith("linux"), reason="reads /proc/self/maps")
CUDA = torch.cuda.is_available()


class Layer(nn.Module):
    def __init__(self, dim=256):
        super().__init__()
        self.q = nn.Linear(dim, dim)
        self.o = nn.Linear(dim, dim, bias=False)
        self.norm = nn.LayerNorm(dim)
        self.register_buffer("qweight", torch.randint(-(2**31), 2**31 - 1, (dim // 8, dim), dtype=torch.int32))
        self.register_buffer("rope", torch.arange(dim, dtype=torch.float32), persistent=False)

    def forward(self, x):
        return self.norm(self.o(torch.relu(self.q(x))) + x) + self.rope


def test_written_file_is_strictly_valid_and_round_trips(tmp_path):
    tensors = {
        "a": torch.randn(3, 5),
        "b": torch.randn(7).to(torch.bfloat16),
        "c": torch.tensor([True, False, True]),
        "d": torch.arange(5, dtype=torch.uint8),
        "e": torch.randn(4, 4).double(),
        "f": torch.randn(9).to(torch.float8_e4m3fn),
        "g": torch.empty(0, 3),
        "h": torch.tensor(2.5),
    }
    path = str(tmp_path / "x.safetensors")
    write_safetensors(path, tensors)
    validate_safetensors(path)
    loaded = load_file(path)
    for name, value in tensors.items():
        assert loaded[name].dtype == value.dtype and torch.equal(loaded[name].reshape(-1).view(torch.uint8), value.reshape(-1).view(torch.uint8))


@linux_only
def test_file_backed_module_behaves_identically_and_is_mapped(tmp_path):
    torch.manual_seed(0)
    layer = Layer()
    x = torch.randn(2, 256)
    expected = layer(x)
    expected_state = {k: v.clone() for k, v in layer.state_dict().items()}
    path = str(tmp_path / "layer.safetensors")

    written = file_back_module(layer, path)
    assert written == os.path.getsize(path) and is_file_backed(layer)
    torch.testing.assert_close(layer(x), expected)
    for name, value in layer.state_dict().items():
        assert torch.equal(value, expected_state[name])
    assert isinstance(layer.q.weight, nn.Parameter) and layer.q.weight.requires_grad
    assert layer.qweight.dtype == torch.int32
    assert mapped_bytes(path) > 0  # backed by the file, not anonymous memory

    layer.q.weight.data.add_(1)  # copy-on-write: the file keeps the original
    assert torch.equal(load_file(path)["q.weight"], expected_state["q.weight"])


@linux_only
def test_mappings_released_when_module_leaves_cpu_or_dies(tmp_path):
    layer = Layer()
    path = str(tmp_path / "layer.safetensors")
    file_back_module(layer, path, granularity="module")  # one window per sub-module
    assert mapped_bytes(path) > 0
    layer.to(torch.float64)  # floating tensors replaced; the int32 qweight keeps only its own window
    gc.collect()
    assert 0 < mapped_bytes(path) <= layer.qweight.numel() * 4 + 2 * 4096
    layer.to_empty(device="cpu")  # every tensor replaced -> nothing maps the file
    gc.collect()
    assert mapped_bytes(path) == 0

    other = Layer()
    path2 = str(tmp_path / "other.safetensors")
    file_back_module(other, path2)
    del other
    gc.collect()
    assert mapped_bytes(path2) == 0


@pytest.mark.skipif(not CUDA, reason="needs CUDA")
@linux_only
def test_to_accelerator_releases_mapping(tmp_path):
    layer = Layer()
    path = str(tmp_path / "layer.safetensors")
    file_back_module(layer, path)
    layer.to("cuda:0")
    gc.collect()
    assert mapped_bytes(path) == 0
    assert layer.q.weight.device.type == "cuda"


def test_ties_are_preserved(tmp_path):
    model = nn.Sequential(nn.Embedding(16, 8), nn.Linear(8, 16, bias=False))
    model[1].weight = model[0].weight
    file_back_module(model, str(tmp_path / "tied.safetensors"))
    assert model[1].weight is model[0].weight
    assert list(load_file(str(tmp_path / "tied.safetensors"))) == ["0.weight"]


def test_evict_keeps_values(tmp_path):
    layer = Layer()
    state = {k: v.clone() for k, v in layer.state_dict().items()}
    file_back_module(layer, str(tmp_path / "e.safetensors"), evict=True)
    for name, value in layer.state_dict().items():
        assert torch.equal(value, state[name])


def test_meta_tensors_are_skipped(tmp_path):
    with torch.device("meta"):
        meta = nn.Linear(4, 4)
    assert file_back_module(meta, str(tmp_path / "m.safetensors")) == 0
    assert not os.path.exists(tmp_path / "m.safetensors")


def test_root_rebinds_ties_outside_the_module(tmp_path):
    model = nn.Sequential(nn.Embedding(16, 8), nn.Linear(8, 16, bias=False))
    model[1].weight = model[0].weight
    file_back_module(model[0], str(tmp_path / "embed.safetensors"), root=model)
    assert model[1].weight is model[0].weight  # tie kept across the module boundary


def test_dtypes_without_safetensors_name_round_trip(tmp_path):
    fnuz = getattr(torch, "float8_e4m3fnuz", None)
    if fnuz is None:
        pytest.skip("no float8_e4m3fnuz in this torch")
    layer = nn.Module()
    layer.register_buffer("w", torch.randn(4, 6).to(fnuz))
    before = layer.w.clone()
    file_back_module(layer, str(tmp_path / "f.safetensors"))
    assert layer.w.dtype == fnuz and layer.w.shape == (4, 6)
    assert torch.equal(layer.w.view(torch.uint8), before.view(torch.uint8))


def test_inference_mode_caller_gets_normal_tensors(tmp_path):
    layer = Layer()
    with torch.inference_mode():
        file_back_module(layer, str(tmp_path / "i.safetensors"))
    assert not layer.q.weight.is_inference()
    layer.q.weight.data.mul_(1.0)  # version counter usable


def _counterless_parameter(values):
    """A Parameter with ``is_inference() == False`` and no version counter.

    This is the state ``post_quantize``/weight-only finalize leaves behind: a
    parameter created under ``inference_mode`` whose ``.data`` is later
    rebound to an ordinary CPU tensor (#4572).
    """

    with torch.inference_mode():
        param = nn.Parameter(torch.empty_like(values), requires_grad=False)
    param.data = values.clone()
    assert not param.is_inference()
    with pytest.raises(RuntimeError, match="version counter"):
        param._version
    return param


@pytest.mark.parametrize("inference_caller", [False, True])
def test_counterless_tensors_are_written_and_rebound(tmp_path, inference_caller):
    """Weight-only finalize writes modules whose tensors lost their counter.

    RTN `quantize()` with the default `offload_to_disk=True` crashed in the
    file-backed writer with "Inference tensors do not track version counter".
    """

    layer = Layer()
    bias = torch.randn(256, dtype=torch.float16)
    fnuz = getattr(torch, "float8_e4m3fnuz", None)
    layer.q.bias = _counterless_parameter(bias)
    if fnuz is not None:  # raw-U8 branch of the writer
        raw = torch.randn(4, 6).to(fnuz)
        layer.raw = _counterless_parameter(raw)
    path = str(tmp_path / "c.safetensors")
    if inference_caller:
        with torch.inference_mode():
            file_back_module(layer, path)
    else:
        file_back_module(layer, path)
    assert torch.equal(layer.q.bias, bias)
    assert torch.equal(load_file(path)["q.bias"], bias)
    if fnuz is not None:
        assert torch.equal(layer.raw.view(torch.uint8), raw.view(torch.uint8))
    layer.q.bias.data.mul_(1.0)  # rebound tensor has a usable version counter


def test_buffer_attributes_survive(tmp_path):
    layer = Layer()
    layer.qweight.tag = "packed"
    file_back_module(layer, str(tmp_path / "a.safetensors"))
    assert getattr(layer.qweight, "tag", None) == "packed"


@linux_only
def test_default_granularity_is_one_mapping_per_file(tmp_path):
    layer = Layer()
    path = str(tmp_path / "l.safetensors")
    file_back_module(layer, path)
    with open("/proc/self/maps") as handle:
        maps = [line for line in handle if line.rstrip().endswith(os.path.realpath(path))]
    assert len(maps) == 1
    layer.to(torch.float64)  # the remaining int32 tensor still holds the one window
    gc.collect()
    assert mapped_bytes(path) == os.path.getsize(path) + (-os.path.getsize(path) % 4096)
    del layer
    gc.collect()
    assert mapped_bytes(path) == 0


def test_root_alias_walk_survives_concurrent_sibling_finalizers(tmp_path):
    """#6598: the quantization finalizers run on worker threads and each one
    file-backs its own module with ``root=model``. The model-wide alias walk
    must not iterate live ``_parameters``/``_buffers``/``_modules`` dicts that
    a sibling finalizer resizes (packing registers buffers, drops ``weight``),
    or it raises ``RuntimeError: dictionary changed size during iteration``.
    """

    import threading

    torch.manual_seed(0)
    siblings = [nn.Linear(4, 4, bias=False) for _ in range(1024)]
    target = Layer(dim=32)
    root = nn.Sequential(target, *siblings)
    tied = nn.Linear(32, 32)
    tied.weight = target.q.weight
    root.add_module("tied_head", tied)

    stop = threading.Event()

    def sibling_finalizer():
        # What a packing finalizer does to its own module: register the packed
        # buffers, then drop the dense weight (dict sizes change).
        while not stop.is_set():
            for index, sibling in enumerate(siblings):
                sibling.register_buffer("qweight", torch.zeros(1, dtype=torch.int32))
                sibling.register_parameter("scales", nn.Parameter(torch.zeros(1), requires_grad=False))
                sibling.add_module("packed", nn.Identity())
                del sibling._buffers["qweight"]
                del sibling._parameters["scales"]
                del sibling._modules["packed"]

    old_interval = sys.getswitchinterval()
    sys.setswitchinterval(1e-6)
    worker = threading.Thread(target=sibling_finalizer, daemon=True)
    worker.start()
    try:
        for attempt in range(100):
            file_back_module(target, str(tmp_path / f"t{attempt}.safetensors"), root=root)
    finally:
        stop.set()
        worker.join()
        sys.setswitchinterval(old_interval)

    # The tie outside the module is still rebound to the file-backed tensor.
    assert is_file_backed(target)
    assert root.tied_head.weight is target.q.weight


def _spy_mmap_flush(monkeypatch):
    """Record ``flush`` (msync) calls made through ``filebacked.mmap.mmap``."""

    from gptqmodel.weight_loader import filebacked

    calls = []
    real_mmap = filebacked.mmap.mmap

    class Spy(real_mmap):
        def flush(self, *args):
            calls.append(args)
            return super().flush(*args)

    monkeypatch.setattr(filebacked.mmap, "mmap", Spy)
    return calls


@pytest.mark.parametrize("durable", [False, True])
def test_in_session_backing_write_does_not_block_on_msync(tmp_path, monkeypatch, durable):
    # Disk offload backs every module with an in-session file. An msync per
    # module blocked quantization on the disk (RTN on Qwen2.5-0.5B: 12.4 s,
    # 7.6 s of it in 168 mmap.flush calls). The page cache already serves
    # every reader, so only a durable write may sync.
    calls = _spy_mmap_flush(monkeypatch)
    tensors = {"w": torch.randn(64, 32), "b": torch.arange(32, dtype=torch.int32)}
    path = str(tmp_path / "m.safetensors")
    write_safetensors(path, tensors, durable=durable)

    assert len(calls) == (1 if durable else 0)
    # The unsynced bytes are what a fresh reader sees.
    loaded = load_file(path)
    for name, value in tensors.items():
        assert torch.equal(loaded[name], value)


def test_file_back_module_skips_msync_and_keeps_values(tmp_path, monkeypatch):
    torch.manual_seed(0)
    layer = Layer(64)
    x = torch.randn(4, 64)
    expected = layer(x)
    calls = _spy_mmap_flush(monkeypatch)
    file_back_module(layer, str(tmp_path / "layer.safetensors"))
    assert calls == []
    assert is_file_backed(layer)
    torch.testing.assert_close(layer(x), expected, rtol=0, atol=0)
