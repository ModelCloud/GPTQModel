# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0

"""CPTC packing may run in worker processes; the checkpoint must not change."""

import pickle
from types import SimpleNamespace

import pytest
import torch

from gptqmodel.looper.weight_only_processor import WeightOnlyProcessor, _timed_encode_cptc_pack
from gptqmodel.nn_modules.qlinear.cptc import CPTCLinear, encode_cptc_pack
from gptqmodel.quantization import METHOD
from gptqmodel.quantization.cptc_hessian import HessianSketch
from gptqmodel.quantization.cptc_yaqa import quantize_calibrated_weight
from gptqmodel.utils.load_policy import PlacementConfig
from gptqmodel.utils.threadx import cpu_pack_workers, cpu_parallel_map, shutdown_cpu_process_pool


def _source(n: int, k: int, seed: int = 0) -> torch.nn.Linear:
    generator = torch.Generator().manual_seed(seed)
    source = torch.nn.Linear(k, n, bias=True, dtype=torch.float32)
    with torch.no_grad():
        source.weight.copy_(torch.randn((n, k), generator=generator))
        source.bias.copy_(torch.randn((n,), generator=generator))
    return source


def _sketch(k: int, n: int, seed: int = 1) -> HessianSketch:
    generator = torch.Generator().manual_seed(seed)
    sketch = HessianSketch.empty(k, n, "cpu")
    sketch.add(
        torch.randn((2, 23, k), generator=generator),
        torch.randn((2, 23, n), generator=generator),
    )
    return sketch


def _layer(k: int, n: int) -> CPTCLinear:
    return CPTCLinear(4, k, n, True, block_size=128, yaqa=True)


def _buffers(module: CPTCLinear):
    names = (*module.CHECKPOINT_REQUIRED_BUFFERS, *module.YAQA_BUFFERS)
    return {name: getattr(module, name) for name in names if hasattr(module, name)}


def _assert_tensor_equal(expected, actual, name: str):
    # ``torch.equal`` ignores dtype, so pin dtype and shape separately.
    assert actual.dtype == expected.dtype, f"{name}: dtype {actual.dtype} != {expected.dtype}"
    assert actual.shape == expected.shape, f"{name}: shape {tuple(actual.shape)} != {tuple(expected.shape)}"
    assert torch.equal(actual, expected), name


def _assert_result_equal(expected, actual):
    for name in ("packed", "table", "coeffs", "scale"):
        left, right = getattr(expected, name), getattr(actual, name)
        if left is None or right is None:
            assert left is None and right is None, name
            continue
        _assert_tensor_equal(left, right, name)
    assert len(expected.signs) == len(actual.signs)
    for left, right in zip(expected.signs, actual.signs, strict=True):
        _assert_tensor_equal(left, right, "signs")


def test_install_pack_tensors_registers_the_encoded_payload():
    k, n = 64, 32
    source = _source(n, k)
    layer = _layer(k, n)
    job = layer.pack_job(layer._weight_to_matrix(source), device="cpu", sketch=_sketch(k, n))

    # Encode once, then install that exact payload. The registered buffers must
    # be the encoded tensors, not a re-encode or a transformed copy.
    result = encode_cptc_pack(job)
    layer.install_pack_tensors(result, source)

    buffers = _buffers(layer)
    assert result.packed.data_ptr() == buffers["cptc_packed"].data_ptr()
    _assert_tensor_equal(result.packed, buffers["cptc_packed"], "cptc_packed")
    _assert_tensor_equal(result.table, buffers["cptc_table"], "cptc_table")
    _assert_tensor_equal(result.coeffs, buffers["cptc_coeffs"], "cptc_coeffs")
    _assert_tensor_equal(result.scale.view(torch.int32), buffers["cptc_scale_bits"], "cptc_scale_bits")
    for name, expected in zip(layer.YAQA_BUFFERS, result.signs, strict=True):
        _assert_tensor_equal(expected, buffers[name], name)
    assert torch.equal(layer.bias, source.bias)


def test_pack_original_matches_the_direct_quantizer():
    k, n = 64, 32
    source = _source(n, k)
    sketch = _sketch(k, n)
    layer = _layer(k, n)
    layer.pack_original(source, sketch=sketch, device="cpu")

    # Independent entry point: call the quantizer directly, not through the
    # module, and compare the persisted payload.
    expected = quantize_calibrated_weight(
        layer._weight_to_matrix(source),
        layer.spec,
        sketch,
        device="cpu",
        seed=layer.yaqa_seed,
        name=layer.name or "",
        codebook_format=layer.codebook_format,
    )
    buffers = _buffers(layer)
    _assert_tensor_equal(expected[0], buffers["cptc_packed"], "cptc_packed")
    _assert_tensor_equal(expected[1], buffers["cptc_table"], "cptc_table")
    _assert_tensor_equal(expected[2], buffers["cptc_coeffs"], "cptc_coeffs")
    _assert_tensor_equal(expected[3].view(torch.int32), buffers["cptc_scale_bits"], "cptc_scale_bits")
    for name, signs in zip(layer.YAQA_BUFFERS, expected[4:], strict=True):
        _assert_tensor_equal(signs, buffers[name], name)


def test_encode_cptc_pack_is_picklable_and_device_independent():
    k, n = 64, 32
    layer = _layer(k, n)
    job = layer.pack_job(layer._weight_to_matrix(_source(n, k)), device="cpu", sketch=_sketch(k, n))
    clone = pickle.loads(pickle.dumps(job))

    _assert_result_equal(encode_cptc_pack(job), encode_cptc_pack(clone))


def test_parallel_pack_matches_serial_pack_in_worker_processes():
    if cpu_pack_workers() <= 1:
        pytest.skip("process pool disabled on this host")

    k, n = 64, 32
    sources = [_source(n, k, seed=index) for index in range(2)]
    layer = _layer(k, n)
    jobs = [
        layer.pack_job(layer._weight_to_matrix(source), device="cpu", sketch=_sketch(k, n, seed=index))
        for index, source in enumerate(sources)
    ]

    expected = [encode_cptc_pack(job) for job in jobs]
    packed = cpu_parallel_map(_timed_encode_cptc_pack, jobs, workers=2, chunksize=1)

    results = [result for result, _elapsed in packed]
    for expected_result, actual_result in zip(expected, results, strict=True):
        _assert_result_equal(expected_result, actual_result)

    assert results[0].packed.is_shared()
    layer.install_pack_tensors(results[0], sources[0])
    del packed, results, actual_result, jobs, sources
    shutdown_cpu_process_pool(wait=True)

    buffers = _buffers(layer)
    assert all(not tensor.is_shared() for tensor in buffers.values())
    _assert_tensor_equal(expected[0].packed, buffers["cptc_packed"], "cptc_packed")


def test_parallel_prepack_declines_other_methods_and_short_batches(monkeypatch):
    dispatched = []

    def spy(fn, items, **kwargs):
        dispatched.append(list(items))
        return [fn(item) for item in items]

    # Force the pool gate open so the test observes the method/batch decision
    # itself, and record any dispatch to worker processes.
    monkeypatch.setattr("gptqmodel.utils.threadx.cpu_pack_workers", lambda total=None, *, workers=None: 8)
    monkeypatch.setattr("gptqmodel.utils.threadx.cpu_parallel_map", spy)

    processor = object.__new__(WeightOnlyProcessor)
    processor.cptc_hessian_sketches = {}

    gptq = SimpleNamespace(method=METHOD.GPTQ, placement=PlacementConfig(device="cpu"))
    assert processor.parallel_prepack([(None, gptq, None), (None, gptq, None)], None) == 0

    cptc_cpu = SimpleNamespace(method=METHOD.CPTC, placement=PlacementConfig(device="cpu"))
    assert processor.parallel_prepack([(None, cptc_cpu, None)], None) == 0

    assert dispatched == []


class _FakeModel:
    def __init__(self, linear):
        self._linear = linear

    def get_submodule(self, name):
        return self._linear


def test_parallel_prepack_never_dispatches_a_gpu_encode(monkeypatch):
    dispatched = []

    def spy(fn, items, **kwargs):
        dispatched.append(list(items))
        return [fn(item) for item in items]

    monkeypatch.setattr("gptqmodel.utils.threadx.cpu_pack_workers", lambda total=None, *, workers=None: 8)
    monkeypatch.setattr("gptqmodel.utils.threadx.cpu_parallel_map", spy)

    k, n = 64, 32
    linear = torch.nn.Linear(k, n, bias=False)
    layer = CPTCLinear(4, k, n, False, block_size=128, yaqa=True)

    processor = object.__new__(WeightOnlyProcessor)
    processor.cptc_hessian_sketches = {}
    monkeypatch.setattr(
        WeightOnlyProcessor, "_build_finalize_module", lambda self, *args, **kwargs: (layer, CPTCLinear)
    )

    tasks = [
        (SimpleNamespace(full_name=f"proj{index}", name=f"proj{index}", state={}),
         SimpleNamespace(method=METHOD.CPTC, placement=PlacementConfig(device="cuda:0")),
         None)
        for index in range(2)
    ]

    # The weights are on CPU, so only the configured device keeps this off the
    # worker pool; a CUDA/ROCm/NPU encode must stay on the serial path.
    assert processor.parallel_prepack(tasks, SimpleNamespace(model=_FakeModel(linear))) == 0
    assert dispatched == []


def test_parallel_prepack_layer_encodes_all_subsets_in_one_batch(monkeypatch):
    dispatched = []

    def spy(fn, items, **kwargs):
        dispatched.append(list(items))
        return [(object(), 0.0) for _ in items]

    monkeypatch.setattr("gptqmodel.utils.threadx.cpu_pack_workers", lambda total=None, *, workers=None: 8)
    monkeypatch.setattr("gptqmodel.utils.threadx.cpu_parallel_map", spy)

    k, n = 64, 32
    linear = torch.nn.Linear(k, n, bias=False)
    layer = CPTCLinear(4, k, n, False, block_size=128, yaqa=False)

    processor = object.__new__(WeightOnlyProcessor)
    processor.qcfg = SimpleNamespace(method=METHOD.CPTC, placement=PlacementConfig(device="cpu"), dynamic_get=lambda **kwargs: None)
    processor.cptc_hessian_sketches = {}
    monkeypatch.setattr(
        WeightOnlyProcessor, "_build_finalize_module", lambda self, *args, **kwargs: (layer, CPTCLinear)
    )

    named = {name: SimpleNamespace(full_name=name, name=name, state={}) for name in ("q", "k", "v", "o")}
    model = SimpleNamespace(model=_FakeModel(linear))

    prepared = processor.parallel_prepack_layer(named.__getitem__, [["q", "k", "v"], ["o"]], model)

    assert prepared == 4
    assert len(dispatched) == 1
    assert len(dispatched[0]) == 4
    assert all("_cptc_prepack" in module.state for module in named.values())

    # The per-subset prepack must find the payloads already encoded.
    dispatched.clear()
    tasks = [(named["q"], processor.qcfg, None), (named["k"], processor.qcfg, None)]
    assert processor.parallel_prepack(tasks, model) == 0
    assert dispatched == []


def test_parallel_prepack_layer_declines_without_resolving(monkeypatch):
    resolved = []

    def resolve(name):
        resolved.append(name)
        return None

    processor = object.__new__(WeightOnlyProcessor)
    processor.qcfg = SimpleNamespace(method=METHOD.GPTQ, placement=PlacementConfig(device="cpu"), dynamic_get=lambda **kwargs: None)
    processor.cptc_hessian_sketches = {}

    assert processor.parallel_prepack_layer(resolve, [["q", "k"]], None) == 0
    assert resolved == []
