# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0

"""CPU-offload placement and post-init regressions for GPT-QModel (#5022, #5194)."""

from __future__ import annotations

import copy

import pytest
import torch
from torch import nn

from gptqmodel.weight_loader import disk_offload
from tests.accelerator_gates import requires_nvidia_cuda
from tests.offload_test_utils import cpu_offload


_ACCELERATE_DISPATCH_REASON = (
    "Transformers' own Accelerate dispatch (device_map='auto' with max_memory/offload_folder) cannot run in a GPT-QModel process: gptqmodel._accelerate_isolation makes Transformers treat Accelerate as unavailable (#6471). GPT-QModel placement is gptqmodel.weight_loader."
)


# A map that offloads the second decoder layer plus `lm_head`, and its mirror
# that offloads the embeddings instead. Both are the shapes the issue reports.
OFFLOAD_MAPS = {
    "late-layer": {
        "model.embed_tokens": "cuda:0",
        "model.layers.0": "cuda:0",
        "model.layers.1": "cpu>cuda:0",
        "model.norm": "cuda:0",
        "lm_head": "cpu>cuda:0",
    },
    "embeddings": {
        "model.embed_tokens": "cpu>cuda:0",
        "model.layers.0": "cuda:0",
        "model.layers.1": "cuda:0",
        "model.norm": "cuda:0",
        "lm_head": "cuda:0",
    },
}

OFFLOAD_SAFE_KERNELS = {"TritonV2Linear", "AwqGEMMTritonLinear"}


@pytest.fixture(scope="module")
def checkpoints(tmp_path_factory):
    """Quantize a tiny base model to each packed format exercised by the loader."""
    _require_cuda()

    from transformers import AutoTokenizer, Qwen2Config, Qwen2ForCausalLM

    from gptqmodel import BACKEND, GPTQModel
    from gptqmodel.quantization import FORMAT, AWQConfig, GPTQConfig, RTNConfig
    from gptqmodel.quantization.config import CalibrationConfig
    from tests.tiny_tokenizer import write_tiny_tokenizer

    root = tmp_path_factory.mktemp("cpu-offload-5022")
    base = root / "base"

    config = Qwen2Config(
        vocab_size=1024,
        hidden_size=128,
        intermediate_size=256,
        num_hidden_layers=2,
        num_attention_heads=4,
        num_key_value_heads=2,
        max_position_embeddings=128,
        tie_word_embeddings=False,
        pad_token_id=0,
        bos_token_id=1,
        eos_token_id=2,
    )
    torch.manual_seed(0)
    Qwen2ForCausalLM(config).save_pretrained(base)
    # #6386 rejects a checkpoint whose tokenizer cannot encode text, and the
    # package Qwen2 tokenizer drops the `WordLevel` unknown-token mapping.
    write_tiny_tokenizer(base, vocab_size=1024)
    tokenizer = AutoTokenizer.from_pretrained(base)

    texts = [
        "the quick brown fox jumps over the lazy dog and keeps running through the field",
        "a tiny calibration sample with enough tokens to survive length filtering",
        "another synthetic calibration example deliberately verbose for the tokenizer",
        "gravity attracts objects with mass and measurements help test predictions",
        "the baker mixed flour with water and yeast before leaving the dough to rise",
        "a function transforms inputs into results and tests compare expected values",
        "water evaporates from lakes, clouds form when vapor cools, and rain returns it",
        "a young child watched a small bird spread its wings and fly back to its nest",
    ]
    calibration = [dict(tokenizer(text, return_tensors="pt")) for text in texts]

    formats = {
        "gptq4": GPTQConfig(bits=4, group_size=128, device="cpu", offload_to_disk=False),
        "gptq_v2": GPTQConfig(
            bits=4, group_size=128, device="cpu", offload_to_disk=False, format=FORMAT.GPTQ_V2
        ),
        "rtn4": RTNConfig(bits=4, group_size=128, device="cpu", offload_to_disk=False),
        "awq_gemm": AWQConfig(
            bits=4, group_size=128, device="cpu", offload_to_disk=False, format=FORMAT.GEMM
        ),
    }

    paths = {}
    for name, quantize_config in formats.items():
        model = GPTQModel.load(
            str(base),
            quantize_config=quantize_config,
            backend=BACKEND.TORCH,
            dtype=torch.float16,
            attn_implementation="eager",
        )
        model.quantize(
            CalibrationConfig(dataset=calibration, batch_size=1, min_length=1),
            backend=BACKEND.TORCH,
        )
        destination = root / name
        model.save(str(destination))
        del model
        paths[name] = str(destination)
    return paths


def _require_cuda():
    if not torch.cuda.is_available():
        pytest.skip("a CPU-offload device map needs an accelerator for the resident layers")


def _materialized_device(model):
    """The device of the first non-meta parameter (an offloaded layer has none)."""

    for parameter in model.parameters():
        if parameter.device.type != "meta":
            return parameter.device
    return torch.device("cpu")


def _logits(model):
    input_ids = torch.tensor([[1, 5, 7, 9, 11]], dtype=torch.long)
    device = _materialized_device(model)
    with torch.inference_mode():
        return model(input_ids.to(device)).logits.float().cpu()


@pytest.mark.parametrize("map_name", OFFLOAD_MAPS)
def test_native_load_uses_an_offload_safe_kernel(checkpoints, map_name):
    """Explicit CPU offload uses a compatible kernel and preserves logits."""
    from gptqmodel import GPTQModel

    for name, checkpoint in checkpoints.items():
        reference = GPTQModel.load(checkpoint, device="cuda:0", dtype=torch.float16, attn_implementation="eager")
        expected = _logits(reference.model)
        del reference
        model = GPTQModel.load(
            checkpoint,
            placement=OFFLOAD_MAPS[map_name],
            dtype=torch.float16,
            attn_implementation="eager",
        )
        try:
            kernel = type(model.model.model.layers[0].self_attn.q_proj).__name__
            assert kernel in OFFLOAD_SAFE_KERNELS, f"{name}: native load picked `{kernel}`"
            tolerance = 8 * torch.finfo(torch.float16).eps * max(float(expected.abs().max()), 1.0)
            torch.testing.assert_close(_logits(model.model), expected, rtol=0, atol=tolerance)
        finally:
            del model
            torch.cuda.empty_cache()


def test_auto_cpu_offload_only_applies_to_auto():
    """An explicit backend keeps the caller's choice; AUTO gets the contract."""

    from gptqmodel.utils.backend import BACKEND
    from gptqmodel.utils.importer import auto_cpu_offload, device_map_uses_cpu

    offloaded = {"a": 0, "b": "cpu"}
    resident = {"a": 0, "b": 1}

    assert device_map_uses_cpu(offloaded)
    assert not device_map_uses_cpu(resident)
    # An int is an ordinal, and `disk` is an accelerate offload spelling, not a
    # CPU-resident placement.
    assert not device_map_uses_cpu({"a": 0, "b": 1})
    assert not device_map_uses_cpu({"a": "disk"})
    assert not device_map_uses_cpu(None)
    assert not device_map_uses_cpu("auto")

    assert auto_cpu_offload(None, offloaded)
    assert auto_cpu_offload(BACKEND.AUTO, offloaded)
    assert auto_cpu_offload(BACKEND.AUTO_TRAINABLE, offloaded)
    assert not auto_cpu_offload(BACKEND.AUTO, resident)
    # An explicit backend is the caller's choice: `_post_init_cpu_offloaded_marlin`
    # repacks from the in-memory offload map.
    assert not auto_cpu_offload(BACKEND.MARLIN, offloaded)


def test_prefixed_dataset_over_offloaded_weights_loader_is_writable():
    """The map Transformers actually attaches must be accepted (#5022)."""

    from gptqmodel.utils.model import _cpu_offload_writable_storage
    from gptqmodel.weight_loader import AlignDevicesHook, OffloadedWeightsLoader, PrefixedDataset

    state_dict = {"block.qweight": torch.zeros(1)}
    index = {"block.scales": {"safetensors_file": "x.safetensors"}}
    loader = OffloadedWeightsLoader(state_dict=state_dict, index=index)
    weights_map = PrefixedDataset(loader, prefix="prefix.")

    storage, prefix, disk_index = _cpu_offload_writable_storage(weights_map)

    assert storage is state_dict
    assert prefix == "prefix."
    assert disk_index is index
    # A plain dict map keeps working, and an unsupported map still fails closed.
    plain, plain_prefix, plain_disk = _cpu_offload_writable_storage({"a": 1})
    assert (plain, plain_prefix, plain_disk) == ({"a": 1}, "", None)
    with pytest.raises(RuntimeError, match="writable in-memory weights map"):
        _cpu_offload_writable_storage(object())
    # The hook type is what the post-init inspects; keep the import honest.
    assert AlignDevicesHook is not None


def _marlin_layer(desc_act=False, sym=True):
    from gptqmodel.nn_modules.qlinear.marlin import MarlinLinear

    layer = MarlinLinear(
        bits=4,
        group_size=128,
        desc_act=desc_act,
        sym=sym,
        in_features=256,
        out_features=128,
        bias=True,
        dtype=torch.float16,
    )
    generator = torch.Generator().manual_seed(5022)
    layer.qweight.copy_(
        torch.randint(
            -(2**31),
            2**31 - 1,
            layer.qweight.shape,
            dtype=torch.int32,
            generator=generator,
        )
    )
    layer.scales.copy_(torch.randn(layer.scales.shape, generator=generator))
    layer.bias.copy_(torch.randn(layer.bias.shape, generator=generator))
    layer.qzeros.zero_()
    layer.g_idx.copy_(torch.arange(layer.in_features, dtype=torch.int32) // layer.group_size)
    return layer


def _stub_marlin_runtime(monkeypatch):
    import gptqmodel.nn_modules.qlinear.marlin as marlin_module

    monkeypatch.setattr(marlin_module, "marlin_import_exception", None)
    monkeypatch.setattr(
        marlin_module, "marlin_validate_runtime_device", lambda *args, **kwargs: (8, 0)
    )
    monkeypatch.setattr(marlin_module, "marlin_runtime_available", lambda dtype: True)
    monkeypatch.setattr(
        marlin_module,
        "marlin_make_workspace_new",
        lambda device: torch.zeros(1, dtype=torch.int32, device=device),
    )
    monkeypatch.setattr(
        marlin_module,
        "gptq_marlin_repack",
        lambda packed, perm, size_k, size_n, num_bits, dtype=None: packed.reshape(
            size_k // 16, size_n * 16 // (32 // num_bits)
        ).contiguous(),
    )
    monkeypatch.setattr(marlin_module, "marlin_permute_scales", lambda scales, **kwargs: scales)
    monkeypatch.setattr(marlin_module, "marlin_permute_bias", lambda bias: bias)


def _marlin_layer_or_skip():
    """Build the fixture layer, or skip when the Marlin kernel is absent.

    A CPU-only torch build has no Marlin extension, so the class raises
    `ImportError: Marlin kernel requires CUDA` at construction. These nodes
    exercise the offload map, not the kernel, so skipping is the honest result.
    """

    try:
        return _marlin_layer()
    except (ImportError, ModuleNotFoundError) as exc:
        pytest.skip(f"the Marlin kernel cannot be constructed in this runtime: {exc}")


@pytest.mark.parametrize("disk_backed", [False, True])
def test_offloaded_weights_loader_map_is_repacked_in_place(monkeypatch, disk_backed):
    """A real `OffloadedWeightsLoader` map is refreshed, a disk entry is refused."""

    from gptqmodel.utils.model import gptqmodel_post_init
    from gptqmodel.weight_loader import OffloadedWeightsLoader, PrefixedDataset

    _stub_marlin_runtime(monkeypatch)

    resident = _marlin_layer_or_skip()
    expected = copy.deepcopy(resident)
    expected.post_init()
    expected_state = expected.state_dict()

    layer = copy.deepcopy(resident)
    model = nn.Sequential(layer)
    # `cpu_offload` builds the same hook Transformers gets from
    # `dispatch_model`; swap its plain-dict map for the
    # `PrefixedDataset(OffloadedWeightsLoader)` a dispatched load attaches.
    cpu_offload(model, execution_device=torch.device("cpu"))
    hook = layer._hf_hook
    assert layer.qweight.is_meta
    state_dict = {name: tensor.clone() for name, tensor in hook.weights_map.dataset.items()}
    index = {}
    if disk_backed:
        # Move one tensor into the disk index: that entry cannot be rewritten.
        moved = next(iter(state_dict))
        index[moved] = {"safetensors_file": "unused.safetensors", "weight_name": moved}
        state_dict.pop(moved)
    loader = OffloadedWeightsLoader(state_dict=state_dict, index=index)
    hook.weights_map = PrefixedDataset(loader, prefix=hook.weights_map.prefix)
    if disk_backed:
        with pytest.raises(RuntimeError, match="disk-backed entries"):
            gptqmodel_post_init(model, use_act_order=False)
        assert layer.qweight.is_meta
        return

    gptqmodel_post_init(model, use_act_order=False)

    # The layer is back on meta and the loader's in-memory dict now holds the
    # packed Marlin layout the hook will replay.
    assert layer.qweight.is_meta
    # Every packed tensor the hook replays must be the repacked one.
    # `qzeros_format` is excluded: it is a mirror that `state_dict()` derives
    # from the module's own `_qzeros_format` (`_emitted_qzeros_format`), so the
    # map's copy is never the value a replay uses.
    non_persistent = set(layer._non_persistent_buffers_set) | {"qzeros_format"}
    rewritten = 0
    for name, want in expected_state.items():
        if name in non_persistent:
            continue
        key = f"{hook.weights_map.prefix}{name}"
        torch.testing.assert_close(loader.state_dict[key], want, rtol=0, atol=0)
        rewritten += 1
    assert rewritten >= 5, f"only {rewritten} tensors were checked"

    # Two replays catch a stale map after the hook returns the layer to meta.
    for _ in range(2):
        hook.pre_forward(layer)
        try:
            for name, want in expected_state.items():
                torch.testing.assert_close(layer.state_dict()[name], want, rtol=0, atol=0)
        finally:
            hook.post_forward(layer, None)
        assert all(parameter.is_meta for parameter in layer.parameters(recurse=False))


def test_awq_marlin_uses_the_shared_offload_post_init(monkeypatch):
    """AWQ Marlin had no offload path at all; it must share the GPTQ one."""

    # Constructing the module validates the Marlin runtime, which needs an
    # NVIDIA CUDA build. HIP reports `cuda.is_available()` but has no Marlin
    # kernel, so the CUDA-only predicate must be the NVIDIA one (#5113 item 11).
    if not requires_nvidia_cuda():
        pytest.skip("Marlin requires an NVIDIA CUDA build")
    from gptqmodel.nn_modules.qlinear import marlin_awq
    from gptqmodel.utils import model as model_utils

    calls = []
    original = model_utils._post_init_cpu_offloaded_marlin
    monkeypatch.setattr(
        model_utils,
        "_post_init_cpu_offloaded_marlin",
        lambda module: calls.append(type(module).__name__),
    )
    try:
        layer = marlin_awq.AwqMarlinLinear(
            bits=4,
            group_size=128,
            desc_act=False,
            sym=True,
            in_features=256,
            out_features=128,
            bias=False,
        )
        layer.to("meta")
        model_utils.gptqmodel_post_init(nn.Sequential(layer), use_act_order=False)
    finally:
        monkeypatch.setattr(model_utils, "_post_init_cpu_offloaded_marlin", original)

    assert calls == ["AwqMarlinLinear"]


def test_offload_predicates_cover_cpu_and_disk():
    """AUTO must treat `disk` like `cpu`: neither leaves resident tensors."""

    from gptqmodel.utils.backend import BACKEND
    from gptqmodel.utils.importer import (
        auto_cpu_offload,
        device_map_offloads_layers,
        device_map_uses_cpu,
        is_offload_placement,
    )

    assert is_offload_placement("cpu")
    assert is_offload_placement(torch.device("cpu"))
    assert is_offload_placement("disk")
    assert is_offload_placement("DISK")
    assert not is_offload_placement(None)
    assert not is_offload_placement(0)
    assert not is_offload_placement("cuda:0")
    assert not is_offload_placement(torch.device("cuda", 0))

    assert device_map_offloads_layers({"a": 0, "b": "cpu"})
    assert device_map_offloads_layers({"a": 0, "b": "disk"})
    assert not device_map_offloads_layers({"a": 0, "b": 1})
    assert not device_map_offloads_layers(None)
    # An unresolved keyword does not describe an offload placement.
    assert not device_map_offloads_layers("auto")

    # The wider predicate is what AUTO selection uses now (#5194).
    assert auto_cpu_offload(BACKEND.AUTO, {"a": "disk"})
    assert auto_cpu_offload(None, {"a": "disk"})
    assert not auto_cpu_offload(BACKEND.MARLIN, {"a": "disk"})
    # `device_map_uses_cpu` keeps its narrower "is CPU-resident" meaning.
    assert not device_map_uses_cpu({"a": "disk"})


class _OffloadableLayer(nn.Module):
    """The contract `_post_init_offloaded` relies on, without a real kernel."""

    SUPPORTS_CPU_OFFLOAD = True

    def __init__(self):
        super().__init__()
        self.qweight = nn.Parameter(
            torch.zeros(4, dtype=torch.int32), requires_grad=False
        )
        self.calls = 0

    def checkpoint_payload_tensors(self):
        return (self.qweight,)

    def checkpoint_payload_is_meta(self):
        return any(tensor.is_meta for tensor in self.checkpoint_payload_tensors())

    def post_init(self):
        # A disk-offloaded layer is materialized for the call, then returned.
        assert not self.qweight.is_meta
        self.calls += 1


class _NonOffloadableLayer(_OffloadableLayer):
    """A CUDA-only kernel: its `post_init` needs resident tensors."""

    SUPPORTS_CPU_OFFLOAD = False


def test_post_init_offloaded_materializes_a_disk_layer_and_restores_meta():
    """A disk-mapped layer must run `post_init` and go back to meta (#5194)."""

    from gptqmodel.utils.model import _post_init_offloaded

    layer = _OffloadableLayer()
    model = nn.Sequential(layer)
    cpu_offload(model, execution_device=torch.device("cpu"))
    assert layer.qweight.is_meta

    _post_init_offloaded(layer)

    assert layer.calls == 1
    # The offload map stays authoritative: the hook re-materializes on forward.
    assert layer.qweight.is_meta
    hook = layer._hf_hook
    hook.pre_forward(layer)
    try:
        assert not layer.qweight.is_meta
    finally:
        hook.post_forward(layer, None)


def test_post_init_offloaded_rejects_a_kernel_without_the_declaration():
    """Fail closed instead of running a CUDA-only `post_init` on meta."""

    from gptqmodel.utils.model import _post_init_offloaded

    layer = _NonOffloadableLayer()
    model = nn.Sequential(layer)
    cpu_offload(model, execution_device=torch.device("cpu"))
    assert layer.qweight.is_meta

    with pytest.raises(RuntimeError, match="SUPPORTS_CPU_OFFLOAD"):
        _post_init_offloaded(layer)
    assert layer.calls == 0
    assert layer.qweight.is_meta


def test_post_init_offloaded_keeps_the_plain_path_for_resident_layers():
    """A resident layer needs no hook: `post_init` runs in place."""

    from gptqmodel.utils.model import _post_init_offloaded

    layer = _OffloadableLayer()
    _post_init_offloaded(layer)
    assert layer.calls == 1
    assert not layer.qweight.is_meta


def _stub_marlin_import(monkeypatch):
    """Let a Marlin layer be constructed on a build without the kernel."""

    import gptqmodel.nn_modules.qlinear.marlin as marlin_module
    import gptqmodel.nn_modules.qlinear.marlin_awq as marlin_awq_module

    monkeypatch.setattr(marlin_module, "marlin_import_exception", None)
    monkeypatch.setattr(marlin_awq_module, "marlin_import_exception", None)


def _gptq_marlin_layer():
    layer = _marlin_layer()
    # This node is about dispatch, not torch.compile.
    layer._compile_enabled = False
    return layer


def _awq_marlin_layer():
    from gptqmodel.nn_modules.qlinear.marlin_awq import AwqMarlinLinear

    layer = AwqMarlinLinear(
        bits=4,
        group_size=128,
        desc_act=False,
        sym=True,
        in_features=256,
        out_features=128,
        bias=False,
        register_buffers=True,
    )
    generator = torch.Generator().manual_seed(6152)
    layer.qweight.copy_(
        torch.randint(
            -(2**31),
            2**31 - 1,
            layer.qweight.shape,
            dtype=torch.int32,
            generator=generator,
        )
    )
    layer.scales.copy_(torch.randn(layer.scales.shape, generator=generator))
    layer.qzeros.zero_()
    return layer


@pytest.mark.parametrize(
    ("kind", "expected"),
    [
        ("gptq", "TorchLinear"),
        ("awq", "AwqTorchLinear"),
    ],
)
def test_hf_post_init_all_cpu_reselects_marlin(monkeypatch, kind, expected):
    """An all-CPU `device_map="auto"` must not reach Marlin's CUDA check.

    Transformers skips `dispatch_model` for a single-device map, so the layer
    stays CPU-resident with no Accelerate hook. Marlin's `post_init` then
    raises `... requires CUDA tensors, got cpu`; the bridge must reinterpret it
    with a CPU-capable kernel instead.
    """

    from gptqmodel.utils.model import hf_gptqmodel_post_init

    _stub_marlin_import(monkeypatch)
    layer = _gptq_marlin_layer() if kind == "gptq" else _awq_marlin_layer()
    model = nn.Sequential(layer)
    model.hf_device_map = {"0": "cpu"}

    hf_gptqmodel_post_init(model, use_act_order=False)

    assert type(layer).__name__ == expected
    with torch.inference_mode():
        output = layer(torch.randn(2, 256, dtype=torch.float16))
    assert output.shape == (2, 128)
    assert output.dtype == torch.float16
    assert torch.isfinite(output).all()


@pytest.mark.parametrize(
    ("kind", "expected"),
    [
        ("gptq", "TorchLinear"),
        ("awq", "AwqTorchLinear"),
    ],
)
def test_hf_post_init_disk_offloaded_marlin_reselects(monkeypatch, tmp_path, kind, expected):
    """A disk-spilled layer must not hit the Marlin snapshot refusal.

    `_post_init_cpu_offloaded_marlin` can repack a writable in-memory snapshot,
    but a disk-backed entry cannot be rewritten. The bridge must reinterpret
    the layer with an offload-safe kernel, then the normal post-init
    materializes it from the real disk map and returns it to meta.
    """

    from gptqmodel.utils.model import hf_gptqmodel_post_init

    _stub_marlin_import(monkeypatch)
    layer = _gptq_marlin_layer() if kind == "gptq" else _awq_marlin_layer()
    model = nn.Sequential(layer)
    disk_offload(
        model,
        tmp_path / f"offload-{kind}",
        execution_device=torch.device("cpu"),
    )
    assert layer.qweight.is_meta

    hf_gptqmodel_post_init(model, use_act_order=False)

    assert type(layer).__name__ == expected
    # The Accelerate map stays authoritative after post-init.
    assert layer.qweight.is_meta
    with torch.inference_mode():
        output = model(torch.randn(2, 256, dtype=torch.float16))
    assert output.shape == (2, 128)
    assert output.dtype == torch.float16
    assert torch.isfinite(output).all()


def test_hf_reselect_keeps_all_gpu_marlin(monkeypatch):
    """An all-GPU map keeps Marlin: no performance regression."""

    from gptqmodel.utils import model as model_utils

    _stub_marlin_import(monkeypatch)
    layer = _gptq_marlin_layer()
    model = nn.Sequential(layer)
    model.hf_device_map = {"0": 0}

    assert model_utils._reselect_offloaded_marlin_kernels(model) == 0
    assert type(layer).__name__ == "MarlinLinear"


def test_hf_reselect_keeps_writable_cpu_offload_snapshot(monkeypatch):
    """The #5022 in-memory repack path stays on Marlin."""

    from gptqmodel.utils import model as model_utils

    _stub_marlin_import(monkeypatch)
    layer = _gptq_marlin_layer()
    model = nn.Sequential(layer)
    cpu_offload(model, execution_device=torch.device("cpu"))
    assert layer.qweight.is_meta

    assert model_utils._reselect_offloaded_marlin_kernels(model) == 0
    assert type(layer).__name__ == "MarlinLinear"


def test_hf_reselect_preserves_legacy_qzeros_markers(monkeypatch):
    """#6178's deferred-qzeros marker describes the checkpoint, not the kernel.

    ``_hf_legacy_qzeros_quant_linear`` puts the compatibility markers on the
    generated subclass, so a ``__class__`` swap drops them. They must survive
    on the instance: the post-load bridge keys the deferred symmetric
    ``qzeros`` materialization off ``_HF_DEFER_SYM_QZEROS``, and a reselected
    layer without it would silently keep an unmaterialized buffer.
    """

    from gptqmodel.nn_modules.qlinear.marlin import MarlinLinear
    from gptqmodel.utils import model as model_utils

    # The same shape as the generated #6178 compatibility subclass: every
    # ``SUPPORTS`` declaration is copied into its own namespace.
    namespace = {
        name: getattr(MarlinLinear, name)
        for name in dir(MarlinLinear)
        if name.startswith("SUPPORTS") and not callable(getattr(MarlinLinear, name))
    }
    namespace.update(
        {
            "_HF_LEGACY_QZEROS": True,
            "_HF_CHECKPOINT_SYM": True,
            "_HF_DEFER_SYM_QZEROS": True,
        }
    )
    legacy_cls = type("MarlinLinear", (MarlinLinear,), namespace)

    _stub_marlin_import(monkeypatch)
    layer = legacy_cls(
        bits=4,
        group_size=128,
        desc_act=False,
        sym=True,
        in_features=256,
        # A floor-width projection (112 % 32 != 0) is the only case that still
        # defers ``qzeros`` after #6394; a 32-aligned layer loads its buffer.
        out_features=112,
        bias=False,
        register_buffers=True,
    )
    # This node is about dispatch, not torch.compile.
    layer._compile_enabled = False
    model = nn.Sequential(layer)

    assert model_utils._reselect_offloaded_marlin_kernels(model) == 1
    assert type(layer).__name__ == "TorchLinear"
    assert getattr(layer, "_HF_DEFER_SYM_QZEROS", False) is True
    assert getattr(layer, "_HF_LEGACY_QZEROS", False) is True
    assert getattr(layer, "_HF_CHECKPOINT_SYM", False) is True


def test_hf_post_init_all_cpu_materializes_deferred_qzeros(monkeypatch):
    """A deferred ``qzeros`` must not hide the resident-CPU reselect (#6152).

    ``_HF_DEFER_SYM_QZEROS`` hides the checkpoint ``qzeros`` from the loader,
    so an all-CPU Marlin layer can have a meta ``qzeros`` while its packed
    weight is resident. ``checkpoint_payload_is_meta()`` is then true without
    an offload map; the bridge must still take the resident-CPU reselect path
    and rebuild the deferred buffer for the portable kernel.
    """

    from gptqmodel.nn_modules.qlinear.marlin import MarlinLinear
    from gptqmodel.utils.model import hf_gptqmodel_post_init

    namespace = {
        name: getattr(MarlinLinear, name)
        for name in dir(MarlinLinear)
        if name.startswith("SUPPORTS") and not callable(getattr(MarlinLinear, name))
    }
    namespace.update(
        {
            "_HF_LEGACY_QZEROS": True,
            "_HF_CHECKPOINT_SYM": True,
            "_HF_DEFER_SYM_QZEROS": True,
        }
    )
    legacy_cls = type("MarlinLinear", (MarlinLinear,), namespace)

    _stub_marlin_import(monkeypatch)
    layer = legacy_cls(
        bits=4,
        group_size=128,
        desc_act=False,
        sym=True,
        in_features=256,
        out_features=128,
        bias=False,
        register_buffers=True,
    )
    layer._compile_enabled = False
    # #6396: the bridge now defers only a genuine floor-width projection, so a
    # 32-aligned layer loads its checkpoint buffer. This node pins the all-CPU
    # reselect + rebuild path, so re-apply the marker the loader still sets for
    # a floor-width checkpoint.
    layer._HF_DEFER_SYM_QZEROS = True
    # Deterministic packed payload (the constructor leaves Marlin's buffers
    # uninitialized, which is irrelevant for this dispatch test but not for
    # the forward check below).
    source = _gptq_marlin_layer()
    layer.qweight.copy_(source.qweight)
    layer.scales.copy_(source.scales)
    layer.g_idx.copy_(source.g_idx)
    # The loader hides a deferred checkpoint qzeros, so the constructor's meta
    # placeholder is what the bridge observes on a resident all-CPU layer.
    layer.qzeros = torch.nn.Parameter(
        torch.empty_like(layer.qzeros, device="meta"), requires_grad=False
    )
    model = nn.Sequential(layer)
    model.hf_device_map = {"0": "cpu"}

    hf_gptqmodel_post_init(model, use_act_order=False)

    assert type(layer).__name__ == "TorchLinear"
    assert getattr(layer, "_HF_DEFER_SYM_QZEROS", False) is False
    assert not layer.qzeros.is_meta
    # v2 logical zero point for 4-bit: 0x88888888, signed int32.
    assert torch.unique(layer.qzeros).tolist() == [-0x77777778]
    with torch.inference_mode():
        output = layer(torch.randn(2, 256, dtype=torch.float16))
    assert output.shape == (2, 128)
    assert torch.isfinite(output).all()


def test_hf_post_init_disk_offload_converts_v1_qzeros(monkeypatch, tmp_path):
    """The v1->v2 conversion must reach the offloaded copy, not just meta.

    Optimum converts qzeros before this bridge, but an offloaded layer is meta
    then and the in-place copy is a no-op. A replacement Triton/Torch kernel
    decodes v2 words, so the bridge must convert the materialized tensor and
    publish it back into the offload map. 0x77777777 is the v1 symmetric 4-bit
    zero point (stored as 7); v2 stores 0x88888888.
    """

    from gptqmodel.quantization import FORMAT
    from gptqmodel.utils.model import hf_gptqmodel_post_init

    _stub_marlin_import(monkeypatch)
    layer = _gptq_marlin_layer()
    layer.qzeros.fill_(0x77777777)
    # What `hf_convert_gptq_v1_to_v2_format` records on every GPTQ module
    # before the meta no-op copy.
    layer._checkpoint_format_on_disk = FORMAT.GPTQ
    model = nn.Sequential(layer)
    disk_offload(
        model,
        tmp_path / "offload-v1-qzeros",
        execution_device=torch.device("cpu"),
    )

    hf_gptqmodel_post_init(model, use_act_order=False)

    assert type(layer).__name__ == "TorchLinear"
    hook = layer._hf_hook
    hook.pre_forward(layer)
    try:
        # `qzeros` is signed int32: 0x88888888 is -0x77777778.
        expected = -0x77777778
        assert torch.unique(layer.qzeros).tolist() == [expected]
    finally:
        hook.post_forward(layer, None)


def test_hf_post_init_cpu_snapshot_converts_v1_qzeros_before_repack(monkeypatch):
    """The kept-Marlin CPU snapshot must be repacked from v2 zero points.

    A CPU-mapped layer stays on Marlin (#5022), but its in-memory snapshot is
    still v1 after Optimum's meta no-op conversion. The bridge must convert
    the snapshot before Marlin repacks it, or the repacked layout is wrong.
    """

    from gptqmodel.quantization import FORMAT
    from gptqmodel.utils.model import (
        convert_gptq_v1_to_v2_format_module,
        hf_gptqmodel_post_init,
    )

    _stub_marlin_runtime(monkeypatch)
    layer = _marlin_layer(sym=False)
    layer.qzeros.fill_(0x77777777)
    layer._checkpoint_format_on_disk = FORMAT.GPTQ

    expected = copy.deepcopy(layer)
    convert_gptq_v1_to_v2_format_module(expected, 4, torch.int32)
    expected.post_init()
    expected_tensors = {
        name: getattr(expected, name).detach().to("cpu").clone()
        for name in ("qweight", "scales", "qzeros", "g_idx", "bias")
        if getattr(expected, name, None) is not None
    }

    model = nn.Sequential(layer)
    cpu_offload(model, execution_device=torch.device("cpu"))
    assert layer.qweight.is_meta

    hf_gptqmodel_post_init(model, use_act_order=False)

    assert type(layer).__name__ == "MarlinLinear"
    hook = layer._hf_hook
    for name, want in expected_tensors.items():
        key = f"{hook.weights_map.prefix}{name}"
        torch.testing.assert_close(hook.weights_map.dataset[key], want, rtol=0, atol=0)


def _persistent_state(module):
    return {
        name: tensor.detach().to("cpu").clone()
        for name, tensor in module.state_dict().items()
        if name != "qzeros_format"
    }


def test_post_init_refreshes_a_materialized_cpu_snapshot(monkeypatch):
    """The hook, not the meta probe, decides whether a snapshot exists.

    A loader can materialize an offloaded layer's payload before the bridge
    runs. The old early return then called ``post_init`` on the resident CPU
    tensors, left them resident, and never wrote the repacked layout back into
    the offload map. Marlin rejects that CPU payload on a real runtime; with
    the stubbed CPU runtime this node checks the snapshot invariant directly.
    """

    from gptqmodel.utils.model import (
        _cpu_offload_writable_storage,
        _post_init_cpu_offloaded_marlin,
    )

    _stub_marlin_runtime(monkeypatch)
    layer = _marlin_layer()
    reference = copy.deepcopy(layer)
    reference.post_init()
    expected = _persistent_state(reference)

    model = nn.Sequential(layer)
    cpu_offload(model, execution_device=torch.device("cpu"))
    hook = layer._hf_hook
    # Materialize the payload on the execution device and leave it resident:
    # the stale snapshot the bridge can observe after the loader touched it.
    hook.pre_forward(layer)
    assert not layer.checkpoint_payload_is_meta()

    _post_init_cpu_offloaded_marlin(layer)

    assert layer.qweight.is_meta
    storage, prefix, _ = _cpu_offload_writable_storage(hook.weights_map)
    for name, want in expected.items():
        torch.testing.assert_close(storage[f"{prefix}{name}"], want, rtol=0, atol=0)


@pytest.mark.skipif(not requires_nvidia_cuda(), reason="Marlin needs an NVIDIA CUDA build")
def test_post_init_refreshes_a_materialized_cpu_snapshot_on_cuda():
    """The same stale snapshot must repack from CUDA, not fail on CPU.

    ``post_init`` on the resident CPU tensors raises
    ``ValueError: GPTQ Marlin requires CUDA tensors``. Taking the hook path
    materializes the map on the execution device first, so the repack runs on
    CUDA and the map receives the packed layout.
    """

    from gptqmodel.utils.model import (
        _cpu_offload_writable_storage,
        _post_init_cpu_offloaded_marlin,
    )

    layer = _marlin_layer().to("cuda:0")
    reference = copy.deepcopy(layer)
    reference.post_init()
    expected = _persistent_state(reference)

    model = nn.Sequential(layer)
    cpu_offload(model, execution_device=torch.device("cuda:0"))
    hook = layer._hf_hook
    hook.pre_forward(layer)
    layer.to("cpu")
    assert layer.qweight.device.type == "cpu"

    _post_init_cpu_offloaded_marlin(layer)

    assert layer.qweight.is_meta
    storage, prefix, _ = _cpu_offload_writable_storage(hook.weights_map)
    for name, want in expected.items():
        torch.testing.assert_close(storage[f"{prefix}{name}"], want, rtol=0, atol=0)


class _PayloadProbe(nn.Module):
    """The small surface ``_marlin_needs_offload_kernel`` reads."""

    def __init__(self, meta: bool):
        super().__init__()
        self.qweight = nn.Parameter(
            torch.empty(4, dtype=torch.int32, device="meta" if meta else "cpu"),
            requires_grad=False,
        )

    def checkpoint_payload_is_meta(self) -> bool:
        return self.qweight.is_meta

    def runtime_device(self):
        return self.qweight.device


def test_marlin_needs_offload_kernel_decides_from_placement_and_hook():
    """CPU-only coverage for the reselect decision that keeps #5022."""

    from gptqmodel.utils.model import _marlin_needs_offload_kernel

    model = nn.Sequential(_PayloadProbe(meta=True))
    layer = model[0]

    # A GPU-resident layer keeps Marlin even when the probe is meta.
    model.hf_device_map = {"0": 0}
    assert _marlin_needs_offload_kernel(model, "0", layer) is False

    # A CPU-resident layer cannot initialize Marlin: reselect.
    resident = _PayloadProbe(meta=False)
    model = nn.Sequential(resident)
    model.hf_device_map = {"0": "cpu"}
    assert _marlin_needs_offload_kernel(model, "0", resident) is True

    # A writable in-memory snapshot stays on Marlin and is refreshed by the
    # post-init (#5022). This is the decision the stale-payload fix relies on.
    offloaded = _PayloadProbe(meta=False)
    model = nn.Sequential(offloaded)
    model.hf_device_map = {"0": "cpu"}
    cpu_offload(model, execution_device=torch.device("cpu"))
    assert offloaded.qweight.is_meta
    assert _marlin_needs_offload_kernel(model, "0", offloaded) is False


def _build_v1_offload_checkpoint(root):
    """Quantize the tiny grouped Llama and rewrite its sidecars to v1."""

    import json
    import os
    import shutil

    from transformers import LlamaConfig, LlamaForCausalLM

    from gptqmodel import BACKEND, CalibrationConfig, GPTQModel
    from gptqmodel.quantization import QuantizeConfig
    from tests.tiny_tokenizer import write_tiny_tokenizer

    bits, group, hidden, intermediate, vocab = 4, 32, 64, 128, 32
    base = root / "base"
    config = LlamaConfig(
        vocab_size=vocab,
        hidden_size=hidden,
        intermediate_size=intermediate,
        num_hidden_layers=1,
        num_attention_heads=4,
        num_key_value_heads=4,
        max_position_embeddings=32,
        tie_word_embeddings=False,
        bos_token_id=1,
        eos_token_id=2,
    )
    torch.manual_seed(0)
    LlamaForCausalLM(config).save_pretrained(base)
    # #6386 rejects a tokenizer that cannot encode text; a three-token
    # `WordLevel` vocabulary is all-special and therefore unusable.
    write_tiny_tokenizer(base, vocab_size=vocab)

    model = GPTQModel.load(
        str(base),
        quantize_config=QuantizeConfig(
            bits=bits, group_size=group, desc_act=False, sym=True, device="cpu"
        ),
        backend=BACKEND.GPTQ_TORCH,
    )
    model.quantize(
        CalibrationConfig(
            dataset=[
                {
                    "input_ids": torch.tensor([[1, 2, 3, 4, 5, 6, 7, 8]]),
                    "attention_mask": torch.ones((1, 8), dtype=torch.long),
                }
            ],
            batch_size=1,
            min_length=1,
        ),
        backend=BACKEND.GPTQ_TORCH,
    )
    current = root / "current"
    model.save(str(current))
    del model

    # A v1 checkpoint: `checkpoint_format: gptq`, `meta.v2: false`. The HF
    # `quantization_config` keeps the classic AutoGPTQ shape (no `meta.v2`);
    # `v2` in that sidecar selects #6274's pre-7.3.4 floor-width qzeros
    # repair, which is a different checkpoint class from this v1 payload.
    v1 = root / "v1"
    v1.mkdir()
    for name in os.listdir(current):
        source = current / name
        destination = v1 / name
        if name.endswith(".json"):
            with open(source, encoding="utf-8") as handle:
                payload = json.load(handle)
            if name == "quantize_config.json":
                payload["checkpoint_format"] = "gptq"
                payload["format"] = "gptq"
                payload["backend"] = "auto"
                payload.setdefault("meta", {})["v2"] = False
            elif name == "config.json":
                quantization = payload.setdefault("quantization_config", {})
                quantization["checkpoint_format"] = "gptq"
                quantization["format"] = "gptq"
                quantization["backend"] = "auto"
            with open(destination, "w", encoding="utf-8") as handle:
                json.dump(payload, handle, indent=2)
        elif source.is_file():
            shutil.copy2(source, destination)
    return v1


@pytest.fixture(scope="module")
def v1_offload_checkpoint(tmp_path_factory):
    _require_cuda()
    return _build_v1_offload_checkpoint(tmp_path_factory.mktemp("v1-offload-6274"))


@pytest.mark.skip(reason=_ACCELERATE_DISPATCH_REASON)
@pytest.mark.skipif(not requires_nvidia_cuda(), reason="Marlin needs an NVIDIA CUDA build")
def test_v1_grouped_checkpoint_loads_with_auto_cpu_offload(
    v1_offload_checkpoint, tmp_path
):
    """The v1 + `device_map="auto"` + `max_memory` load must initialize.

    The tiny model's decoder block does not fit the 32KiB GPU budget, so
    Accelerate offloads it while `model.embed_tokens` stays resident. AUTO
    selects Marlin for the group-aligned layers; the bridge must repack the
    offload snapshot instead of calling `post_init` on CPU tensors.
    """

    from transformers import AutoModelForCausalLM

    from gptqmodel.nn_modules.qlinear.marlin import MarlinLinear
    from gptqmodel.utils.model import (
        _cpu_offload_writable_storage,
        _layer_offload_hook,
    )

    model = AutoModelForCausalLM.from_pretrained(
        str(v1_offload_checkpoint),
        dtype=torch.float16,
        device_map="auto",
        max_memory={0: "32KiB", "cpu": "4GiB"},
        offload_folder=str(tmp_path / "offload"),
        attn_implementation="eager",
    )
    placement = dict(getattr(model, "hf_device_map", None) or {})
    assert 0 in placement.values(), placement
    assert "cpu" in placement.values(), placement

    marlin_layers = [
        (name, module)
        for name, module in model.named_modules()
        if isinstance(module, MarlinLinear)
    ]

    ids = torch.tensor([[1, 2, 3, 4, 5, 6, 7, 8]], dtype=torch.long)
    device = next(p.device for p in model.parameters() if p.device.type != "meta")
    with torch.inference_mode():
        logits = model(input_ids=ids.to(device)).logits
    assert torch.isfinite(logits.float()).all()

    if not marlin_layers:
        # #6253 alone keeps the shape-blind auto-padding fallback: every
        # quantized layer is a portable Torch kernel. The Marlin snapshot
        # invariant only applies once #6274's per-layer dispatcher builds
        # Marlin for the group-aligned widths.
        from gptqmodel.nn_modules.qlinear.torch import TorchLinear

        assert all(
            isinstance(module, TorchLinear)
            for module in model.modules()
            if hasattr(module, "qweight")
        )
        return
    assert len(marlin_layers) == len(
        [module for module in model.modules() if hasattr(module, "qweight")]
    )

    # The #5022 invariant: every packed tensor the hook replays is the layout
    # a resident `post_init` produced, not the pre-repack checkpoint tensor.
    # A second, all-GPU load is the reference; it runs the same `post_init`
    # without an offload map.
    reference = AutoModelForCausalLM.from_pretrained(
        str(v1_offload_checkpoint),
        dtype=torch.float16,
        attn_implementation="eager",
    ).to(0)
    expected = {
        name: {
            tensor_name: tensor.detach().to("cpu").clone()
            for tensor_name, tensor in module.state_dict().items()
            if tensor_name != "qzeros_format"
        }
        for name, module in reference.named_modules()
        if isinstance(module, MarlinLinear)
    }
    del reference
    torch.cuda.empty_cache()

    checked = 0
    for name, module in marlin_layers:
        hook = _layer_offload_hook(module)
        storage, prefix, _ = _cpu_offload_writable_storage(hook.weights_map)
        for tensor_name, want in expected[name].items():
            torch.testing.assert_close(
                storage[f"{prefix}{tensor_name}"],
                want,
                rtol=0,
                atol=0,
            )
            checked += 1
    assert checked == 4 * len(marlin_layers)
