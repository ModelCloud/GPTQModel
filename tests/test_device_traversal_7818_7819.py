# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0

"""Device helpers must not walk the whole model, and must move every tensor (#7818, #7819).

``get_device`` materialized both ``parameters()`` and ``buffers()`` into lists
to read one device. ``move_to`` short-circuited on that single representative
device, so a buffer (or a later parameter) could stay behind when the first
parameter already sat on the target.
"""

import torch

from gptqmodel.utils import model as model_utils
from gptqmodel.utils.device import CPU, get_device
from gptqmodel.utils.model import _module_all_on_device, move_to


def test_get_device_reads_the_first_parameter_without_listing():
    module = torch.nn.Sequential(*(torch.nn.Linear(1, 1, device="meta") for _ in range(256)))
    assert get_device(module).type == "meta"


def test_get_device_falls_back_to_the_first_buffer():
    module = torch.nn.Module()
    module.register_buffer("only", torch.zeros(1, device="meta"))
    assert get_device(module).type == "meta"


def test_get_device_defaults_to_cpu_for_an_empty_module():
    assert get_device(torch.nn.Module()) == CPU


def test_module_all_on_device_detects_a_stray_buffer():
    module = torch.nn.Linear(2, 2)
    module.register_buffer("extra", torch.ones(1))
    assert _module_all_on_device(module, torch.device("cpu")) is True

    module.extra = module.extra.to("meta")
    assert _module_all_on_device(module, torch.device("cpu")) is False


def test_move_to_does_not_short_circuit_on_the_representative_device(monkeypatch):
    """A mismatch on a non-representative tensor must still trigger the move."""

    module = torch.nn.Linear(2, 2)
    calls = []

    def fake_safe_module_to(obj, device, dtype=None):
        calls.append(device)
        return obj

    monkeypatch.setattr(model_utils, "safe_module_to", fake_safe_module_to)
    # The representative device already matches, but the module is not uniform.
    monkeypatch.setattr(model_utils, "_module_all_on_device", lambda obj, device: False)
    move_to(module, torch.device("cpu"))
    assert calls == [torch.device("cpu")]


def test_move_to_short_circuits_a_uniform_module(monkeypatch):
    module = torch.nn.Linear(2, 2)
    calls = []
    monkeypatch.setattr(model_utils, "safe_module_to", lambda obj, device, dtype=None: calls.append(device) or obj)
    move_to(module, torch.device("cpu"))
    assert calls == []
