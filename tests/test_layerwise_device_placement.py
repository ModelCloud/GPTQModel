# SPDX-FileCopyrightText: 2024-2025 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0

"""Placement contract for the default layer-wise device map.

``device=("cuda:1", "cuda:2")`` means *those two GPUs*. The map builder used to
ignore the sequence and span every visible accelerator, so asking for a subset
silently used all of them. These tests pin the helper contract without needing
accelerators: the visible-device count is monkeypatched.
"""

import pytest
import torch

from gptqmodel.models._const import DEVICE
from gptqmodel.models.loader import (
    _assign_greedy_device_ids,
    _budget_entries,
    _explicit_layerwise_devices,
    _explicit_requested_devices,
    _indexed_device_request,
    _layerwise_device_count,
    _layerwise_device_strings,
    _module_tensor_bytes,
    _normalize_placement_request,
    _placement_offloads,
    _resolve_budget_device,
    _resolve_default_layerwise_device,
)
from gptqmodel.utils import importer
from gptqmodel.utils.backend import BACKEND


#: Capability the faked topology reports. Tests that need a real per-card
#: value (or a deliberately mixed pair) override ``importer._device_capability``
#: after calling ``_fake_visible``.
FAKE_CAPABILITY = (8, 9)


def _fake_visible(monkeypatch, n):
    """Pretend ``n`` CUDA devices exist, and make the faked pair homogeneous.

    The count is faked but ``importer._device_capability`` used to keep querying
    the real cards, so on a host with two different GPU generations (a 5090 next
    to a 4090) the faked four-GPU topology reported *mixed* capabilities and the
    placement helpers rejected it for a reason the test never asked about
    (#4905). Pinning the capability here makes the faked topology homogeneous
    regardless of the hardware running the suite; a test that wants a mixed pair
    or a per-card value overrides this afterwards.
    """

    monkeypatch.setattr(torch.cuda, "device_count", lambda: n)
    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(importer, "_device_capability", lambda _target: FAKE_CAPABILITY)


def test_explicit_devices_accepts_concrete_ordinals():
    assert _explicit_layerwise_devices(("cuda:1", "cuda:2")) == ["cuda:1", "cuda:2"]
    assert _explicit_layerwise_devices(["cuda:0", "cuda:3"]) == ["cuda:0", "cuda:3"]
    assert _explicit_layerwise_devices(
        (torch.device("cuda:2"), torch.device("cuda:1"))
    ) == ["cuda:2", "cuda:1"]


def test_duplicate_explicit_devices_do_not_expand_to_every_gpu(monkeypatch):
    _fake_visible(monkeypatch, 4)
    requested = ("cuda:1", "cuda:1")

    assert _explicit_requested_devices(requested) == [torch.device("cuda:1")]
    assert _layerwise_device_count(requested) == 1
    assert _layerwise_device_strings(requested, 1) == ["cuda:1"]


def test_single_explicit_device_sequence_does_not_expand(monkeypatch):
    _fake_visible(monkeypatch, 4)
    requested = ("cuda:1",)

    assert _explicit_requested_devices(requested) == [torch.device("cuda:1")]
    assert _layerwise_device_count(requested) == 1
    assert _layerwise_device_strings(requested, 1) == ["cuda:1"]


@pytest.mark.parametrize(
    ("requested", "expected"),
    [
        ((0, 1), ["cuda:0", "cuda:1"]),
        (("cuda:1", 0), ["cuda:1", "cuda:0"]),
        ((0,), ["cuda:0"]),
    ],
)
def test_integer_ordinals_keep_the_requested_subset(monkeypatch, requested, expected):
    _fake_visible(monkeypatch, 4)
    monkeypatch.setattr(importer, "_current_accelerator_type", lambda: "cuda")
    monkeypatch.setattr(importer, "_device_capability", lambda _target: (8, 9))

    assert _explicit_requested_devices(requested) == [torch.device(target) for target in expected]
    assert _layerwise_device_count(requested) == len(expected)
    assert _layerwise_device_strings(requested, len(expected)) == expected


def test_selected_devices_validate_each_gpu_capability(monkeypatch):
    monkeypatch.setattr(
        importer,
        "_device_capability",
        lambda target: (8, 9) if target.index == 0 else (9, 0),
    )
    with pytest.raises(ValueError, match="different GPU compute capabilities"):
        _explicit_requested_devices(("cuda:0", "cuda:1"))


@pytest.mark.parametrize(
    ("requested", "expected"),
    [
        (("cuda:1",), ["cuda:1"]),
        (("cuda:1", "cuda:1"), ["cuda:1"]),
        ((0, 1), ["cuda:0", "cuda:1"]),
    ],
)
def test_default_loader_resolution_preserves_explicit_sequences(monkeypatch, requested, expected):
    _fake_visible(monkeypatch, 4)
    monkeypatch.setattr(importer, "_current_accelerator_type", lambda: "cuda")
    resolved = _resolve_default_layerwise_device(requested, BACKEND.AUTO)

    assert resolved == tuple(torch.device(target) for target in expected)
    assert _layerwise_device_count(resolved) == len(expected)
    assert _layerwise_device_strings(resolved, len(expected)) == expected


def test_explicit_devices_rejects_non_ordinal_selectors():
    """Abstract families and bare names keep the family-wide path."""
    assert _explicit_layerwise_devices("cuda") is None
    assert _explicit_layerwise_devices("cuda:1") is None
    assert _explicit_layerwise_devices(("cuda", "cuda")) is None
    assert _explicit_layerwise_devices(("cuda",)) is None


@pytest.mark.parametrize("requested", [("cuda:1", "cuda"), ("cuda:1", "cpu")])
def test_mixed_concrete_and_abstract_devices_fail_before_broadening(monkeypatch, requested):
    _fake_visible(monkeypatch, 4)
    with pytest.raises(ValueError, match="cannot mix concrete accelerator ordinals"):
        _explicit_requested_devices(requested)
    with pytest.raises(ValueError, match="cannot mix concrete accelerator ordinals"):
        _layerwise_device_count(requested)
    with pytest.raises(ValueError, match="cannot mix concrete accelerator ordinals"):
        _layerwise_device_strings(requested, 4)
    with pytest.raises(ValueError, match="cannot mix concrete accelerator ordinals"):
        _resolve_default_layerwise_device(requested, BACKEND.AUTO)


def _budget(budgets):
    from gptqmodel.weight_loader import Placement

    return Placement.budget(budgets).rules[""]


def test_budget_entries_keep_order_and_cpu():
    from gptqmodel.weight_loader import convert_file_size_to_int

    assert _budget_entries(_budget({"cuda:1": "4GiB", "cpu": "8GiB"})) == [
        ("cuda:1", convert_file_size_to_int("4GiB")),
        ("cpu", convert_file_size_to_int("8GiB")),
    ]
    assert _budget_entries(_budget({"cuda:0": 1024})) == [("cuda:0", 1024)]


def test_budget_rejects_an_unknown_device_key():
    from gptqmodel.weight_loader import PlacementError

    with pytest.raises(PlacementError):
        _budget({"tpu-ish": "1GiB"})


def test_budget_rejects_non_positive_budgets():
    with pytest.raises(ValueError, match="greater than zero"):
        _budget_entries(_budget({"cuda:0": "0GiB"}))


@pytest.mark.parametrize("device", ["cuda:0", torch.device("cuda:0")])
def test_indexed_device_is_a_whole_model_placement_without_a_budget(device):
    from gptqmodel.weight_loader import Placement

    assert _indexed_device_request(device) == "cuda:0"
    requested, explicit = _normalize_placement_request(device, None)

    assert requested == Placement.single("cuda:0")
    assert explicit == Placement.single("cuda:0")


@pytest.mark.parametrize("ordinal", [0, 1])
def test_bare_integer_device_is_a_whole_model_placement_pinned_to_that_ordinal(
    monkeypatch, ordinal
):
    """#4384: `device=N` is the active accelerator's ordinal, not its family."""

    from gptqmodel.weight_loader import Placement

    _fake_visible(monkeypatch, 4)
    monkeypatch.setattr(importer, "_current_accelerator_type", lambda: "cuda")

    assert _indexed_device_request(ordinal) == f"cuda:{ordinal}"
    requested, explicit = _normalize_placement_request(ordinal, None)

    assert requested == Placement.single(f"cuda:{ordinal}")
    assert explicit == Placement.single(f"cuda:{ordinal}")


@pytest.mark.parametrize("visible,ordinal,message", [
    (1, 1, "device=1 is not a visible cuda ordinal"),
    (4, 4, "device=4 is not a visible cuda ordinal"),
    (4, -1, "device=-1 is not an accelerator ordinal"),
])
def test_bare_integer_device_beyond_the_visible_devices_is_a_value_error(
    monkeypatch, visible, ordinal, message
):
    """#4449: an out-of-range ordinal fails before placement, not in the CUDA runtime."""

    _fake_visible(monkeypatch, visible)
    monkeypatch.setattr(importer, "_current_accelerator_type", lambda: "cuda")

    with pytest.raises(ValueError, match=message):
        _indexed_device_request(ordinal)
    with pytest.raises(ValueError, match=message):
        _normalize_placement_request(ordinal, None)


def test_bare_integer_device_without_an_accelerator_is_rejected(monkeypatch):
    """A CPU-only host must not turn an integer ordinal into a CPU request."""

    monkeypatch.setattr(importer, "_current_accelerator_type", lambda: None)

    with pytest.raises(ValueError, match="require an active accelerator"):
        _indexed_device_request(1)
    with pytest.raises(ValueError, match="require an active accelerator"):
        _normalize_placement_request(1, None)


def test_unset_device_still_expands_to_the_layerwise_map(monkeypatch):
    """`device=None` keeps the family-wide layer-wise placement."""

    _fake_visible(monkeypatch, 4)
    monkeypatch.setattr(importer, "HAS_CUDA", True)
    monkeypatch.setattr(importer, "IS_ROCM", False)

    assert _normalize_placement_request(None, None) == (None, None)
    assert _resolve_default_layerwise_device(None, BACKEND.AUTO) == tuple(
        torch.device(f"cuda:{index}") for index in range(4)
    )


def test_auto_policy_without_a_visible_accelerator_places_the_model_on_cpu(monkeypatch):
    """#6165: the native layer-wise builder must see one CPU device, not zero GPUs."""

    monkeypatch.setattr(torch.accelerator, "current_accelerator", lambda: torch.device("cuda"))
    monkeypatch.setattr(torch.cuda, "device_count", lambda: 0)
    monkeypatch.setattr(torch.cuda, "is_available", lambda: False)

    from gptqmodel.weight_loader import Placement

    resolved = importer.normalize_device_placement(None, Placement.single("accel"))

    assert resolved is DEVICE.CPU
    assert _layerwise_device_count(resolved) == 1
    assert _layerwise_device_strings(resolved, 1) == ["cpu"]


@pytest.mark.parametrize("device", ["cuda:0", torch.device("cuda:0")])
def test_budget_keeps_the_indexed_device_for_the_budgeted_map(device):
    """#4068: the cap must survive when the caller also passes device="cuda:0"."""

    from gptqmodel.weight_loader import Placement

    budget = Placement.budget({"cuda:0": "300MiB", "cpu": "20GiB"})
    requested, explicit = _normalize_placement_request(device, budget)

    assert requested is budget
    assert explicit is None


def test_cpu_only_budget_selects_cpu_kernels_without_a_device():
    """#4091 item 7: a CPU-only budget must not keep a CUDA kernel."""

    assert _resolve_budget_device(_budget({"cpu": "10GiB"}), None) is DEVICE.CPU
    assert _resolve_budget_device(_budget({"cpu": "10GiB"}), "cpu") is DEVICE.CPU


def test_cpu_only_budget_rejects_an_explicit_accelerator_device():
    """A CPU-only budget and `device="cuda:0"` are contradictory; say so."""

    with pytest.raises(ValueError, match="has no accelerator entry"):
        _resolve_budget_device(_budget({"cpu": "10GiB"}), "cuda:0")
    with pytest.raises(ValueError, match="has no accelerator entry"):
        _resolve_budget_device(_budget({"cpu": "10GiB"}), torch.device("cuda:0"))


def test_budget_with_an_accelerator_resolves_to_the_budget_devices():
    """#4632: kernel selection sees exactly the accelerators the budget names."""

    assert _resolve_budget_device(_budget({"cuda:0": "1GiB", "cpu": "1GiB"}), "cuda:0") == (
        torch.device("cuda:0"),
    )
    assert _resolve_budget_device(_budget({"cuda:0": "1GiB"}), DEVICE.CUDA) == (torch.device("cuda:0"),)
    assert _resolve_budget_device(None, "cuda:0") is None


def test_loader_rejects_a_cpu_only_budget_with_an_accelerator_device(tmp_path):
    """The guard must run before a kernel is selected or a checkpoint is read."""

    from gptqmodel import GPTQModel, PlacementConfig
    from gptqmodel.models.ports.native.llama.modeling_llama import LlamaConfig
    from gptqmodel.weight_loader import Placement

    config = LlamaConfig(
        vocab_size=32, hidden_size=32, intermediate_size=64,
        num_hidden_layers=1, num_attention_heads=4, num_key_value_heads=4,
    )
    config.quantization_config = {
        "method": "gptq", "quant_method": "gptq", "bits": 4,
        "group_size": 32, "sym": True, "desc_act": False,
    }
    config.save(tmp_path)

    with pytest.raises(ValueError, match="has no accelerator entry"):
        GPTQModel.load(str(tmp_path), placement=PlacementConfig(device="cuda:0", plan=Placement.budget({"cpu": "10GiB"})))


def test_assign_greedy_device_ids_fills_devices_in_order():
    budgets = [10, 100]

    assert _assign_greedy_device_ids([4, 4, 4], budgets) == [0, 0, 1]
    assert budgets == [2, 96]


def test_assign_greedy_device_ids_reports_a_unit_that_does_not_fit():
    with pytest.raises(ValueError, match="cannot hold `model.layers.0`"):
        _assign_greedy_device_ids([11], [10], ["model.layers.0"])


def test_cpu_offload_detection_uses_explicit_targets():
    from gptqmodel.weight_loader import Placement

    assert _placement_offloads(Placement({"a": "cuda:0", "b": "cpu>cuda:0"}))
    assert _placement_offloads(Placement.budget({"cuda:0": "1GiB", "cpu": "1GiB"}))
    # A disk-mapped layer has no tensors during post_init either (#5194).
    assert _placement_offloads(Placement({"": "cuda:0", "b": "disk>cuda:0"}))
    assert _placement_offloads(Placement({"": "cpu", "b": "disk>cpu"}))
    # Resident CPU execution is not offload.
    assert not _placement_offloads(Placement({"": "cpu"}))
    assert not _placement_offloads(None)


def test_module_tensor_bytes_counts_parameters_and_buffers():
    module = torch.nn.Module()
    module.weight = torch.nn.Parameter(torch.zeros((4, 4), dtype=torch.float32))
    module.register_buffer("packed", torch.zeros((2,), dtype=torch.int32))

    assert _module_tensor_bytes(module) == 4 * 4 * 4 + 2 * 4


def test_requested_devices_are_concrete_torch_devices():
    requested = _explicit_requested_devices(("cuda:1", "cuda:2"))
    assert requested == [torch.device("cuda:1"), torch.device("cuda:2")]
    assert all(isinstance(target, torch.device) for target in requested)


def test_count_honours_requested_subset(monkeypatch):
    _fake_visible(monkeypatch, 4)
    assert _layerwise_device_count(("cuda:1", "cuda:2")) == 2
    assert _layerwise_device_count(["cuda:0", "cuda:1", "cuda:2", "cuda:3"]) == 4
    # abstract family still spans every visible device
    assert _layerwise_device_count("cuda") == 4


def test_strings_render_requested_subset(monkeypatch):
    _fake_visible(monkeypatch, 4)
    assert _layerwise_device_strings(("cuda:1", "cuda:2"), 2) == ["cuda:1", "cuda:2"]
    assert _layerwise_device_strings(["cuda:2", "cuda:3"], 2) == ["cuda:2", "cuda:3"]
    # family selector keeps the 0..n-1 rendering
    assert _layerwise_device_strings("cuda", 4) == [
        "cuda:0",
        "cuda:1",
        "cuda:2",
        "cuda:3",
    ]


def _mixed_generation_capability(target):
    """A host with a 12.0 card at cuda:0 and an 8.9 card at cuda:1 (#4905)."""

    return (12, 0) if target.index == 0 else (8, 9)


def test_faked_topology_is_homogeneous_on_a_mixed_generation_host(monkeypatch):
    """The faked four-GPU topology must not inherit the real cards' capabilities.

    On a 5090+4090 host the real ``_device_capability`` reports 12.0 for cuda:0
    and 8.9 for cuda:1, so the three tests below raised
    ``ValueError: ... device map spanning different GPU compute capabilities``
    while faking four *identical* GPUs. Install the mixed function first (as the
    real hardware would answer), then let ``_fake_visible`` describe the fake
    homogeneous topology and run the three calls that used to fail.
    """

    monkeypatch.setattr(torch.cuda, "device_count", lambda: 2)
    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(importer, "_device_capability", _mixed_generation_capability)
    monkeypatch.setattr(importer, "_current_accelerator_type", lambda: "cuda")
    monkeypatch.setattr(importer, "HAS_CUDA", True)
    monkeypatch.setattr(importer, "IS_ROCM", False)

    _fake_visible(monkeypatch, 4)

    # test_default_loader_resolution_preserves_explicit_sequences[(0, 1)]
    resolved = _resolve_default_layerwise_device((0, 1), BACKEND.AUTO)
    assert resolved == (torch.device("cuda:0"), torch.device("cuda:1"))
    assert _layerwise_device_strings(resolved, 2) == ["cuda:0", "cuda:1"]

    # test_count_honours_requested_subset
    assert _layerwise_device_count(["cuda:0", "cuda:1", "cuda:2", "cuda:3"]) == 4

    # test_unset_device_still_expands_to_the_layerwise_map
    assert _resolve_default_layerwise_device(None, BACKEND.AUTO) == tuple(
        torch.device(f"cuda:{index}") for index in range(4)
    )
