# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0

import pytest
import torch

from gptqmodel.models import loader
from gptqmodel.models._const import DEVICE
from gptqmodel.models.loader import _should_print_module_tree


def test_loader_module_tree_print_is_opt_in(monkeypatch):
    monkeypatch.delenv("GPTQMODEL_PRINT_MODULE_TREE", raising=False)
    assert _should_print_module_tree() is False

    monkeypatch.setenv("GPTQMODEL_PRINT_MODULE_TREE", "1")
    assert _should_print_module_tree() is True

    monkeypatch.setenv("GPTQMODEL_PRINT_MODULE_TREE", "off")
    assert _should_print_module_tree() is False


def test_layerwise_rocm_uses_cuda_runtime_for_all_visible_devices(monkeypatch):
    monkeypatch.setattr(loader.torch.cuda, "device_count", lambda: 3)
    monkeypatch.setattr(loader.torch.cuda, "is_available", lambda: True)

    assert loader._layerwise_device_count(DEVICE.ROCM) == 3
    assert loader._layerwise_device_strings(DEVICE.ROCM, 3) == [
        "cuda:0",
        "cuda:1",
        "cuda:2",
    ]


def test_layerwise_rocm_mock_does_not_fall_back_to_cpu(monkeypatch):
    monkeypatch.setattr("gptqmodel.utils.importer.IS_ROCM", True)
    monkeypatch.setattr(loader.torch.cuda, "device_count", lambda: 2)
    monkeypatch.setattr(loader.torch.cuda, "is_available", lambda: True)

    num_gpus = loader._layerwise_device_count(DEVICE.ROCM)
    assert loader._layerwise_device_strings(torch.device("cuda"), num_gpus) == [
        "cuda:0",
        "cuda:1",
    ]


def test_placement_request_forms():
    from gptqmodel.weight_loader import Placement

    requested, explicit = loader._normalize_placement_request(None, "cpu")
    assert requested == explicit == Placement.single("cpu")
    requested, explicit = loader._normalize_placement_request(None, {"": "cuda:1", "lm_head": "cpu>cuda:1"})
    assert explicit.resolve("lm_head.weight").offloaded
    auto, explicit = loader._normalize_placement_request(None, "accel")
    assert not auto.is_bound and explicit is auto  # bound to the model after it is built
    budget = Placement.budget({"cpu": "1GiB"})
    requested, explicit = loader._normalize_placement_request(None, budget)
    assert requested is budget and explicit is None  # the layer-wise builder packs it
    assert loader._normalize_placement_request(None, None) == (None, None)
    requested, explicit = loader._normalize_placement_request("cuda:1", None)
    assert explicit == Placement.single("cuda:1")


@pytest.mark.parametrize("bad", ("not-a-device", "disk", "meta", "auto", "balanced_low_0", 0))
def test_placement_rejects_invalid_targets_and_accelerate_keywords(bad):
    from gptqmodel.weight_loader import PlacementError

    with pytest.raises((PlacementError, TypeError)):
        loader._normalize_placement_request(None, bad)


@pytest.mark.parametrize(
    ("device", "placement"),
    (
        ("cpu", {"": "cuda:0"}),
        ("cuda:0", {"": "cpu"}),
    ),
)
def test_device_and_placement_conflict_raises(device, placement):
    with pytest.raises(ValueError, match="conflicts"):
        loader._normalize_placement_request(device, placement)


@pytest.mark.parametrize(
    ("device", "placement"),
    (
        ("cpu", {"": "cpu"}),
        ("cuda:0", {"": "cuda:0"}),
    ),
)
def test_device_and_placement_agreement_is_accepted(device, placement):
    from gptqmodel.weight_loader import Placement

    requested, explicit = loader._normalize_placement_request(device, placement)
    assert explicit == Placement(placement)


@pytest.mark.parametrize("name", ("device_map", "max_memory", "offload_folder", "offload_state_dict", "offload_buffers"))
@pytest.mark.parametrize("api", ("load", "from_quantized", "from_pretrained"))
def test_accelerate_placement_kwargs_are_rejected(api, name, tmp_path):
    from gptqmodel import GPTQModel, QuantizeConfig

    kwargs = {name: "auto" if name == "device_map" else {"cpu": "1GiB"}}
    call = getattr(GPTQModel, api)
    with pytest.raises(TypeError, match=f"`{name}`"):
        if api == "from_pretrained":
            call(str(tmp_path), quantize_config=QuantizeConfig(), **kwargs)
        else:
            call(str(tmp_path), **kwargs)


def test_device_accepts_backend_neutral_accelerator_ordinals(monkeypatch):
    from gptqmodel.weight_loader import device as wl_device

    monkeypatch.setattr(wl_device, "accelerator_type", lambda: "cuda")
    monkeypatch.setattr(wl_device, "accelerator_count", lambda: 2)
    assert loader.resolve_accel_device("accel:1") == "cuda:1"
    assert loader.resolve_accel_device(("accel:0", "accel:1")) == ("cuda:0", "cuda:1")
    assert loader.resolve_accel_device("cuda:0") == "cuda:0"
    with pytest.raises(ValueError, match="placement="):
        loader.resolve_accel_device("accel")
