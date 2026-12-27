# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0

from types import SimpleNamespace

import pytest
import torch

from gptqmodel.exllamav3 import moe_grouped
from gptqmodel.models.ports.deepseek_v41_flash import exl3
from gptqmodel.utils.kernel import KernelConfig


@pytest.mark.parametrize("exact", [False, True])
def test_grouped_decode_uses_table_exact_flag(monkeypatch, exact):
    calls = []

    def fake_forward(table, x, indices, weights, *, limit, activation_bound, exact):
        calls.append((limit, activation_bound, exact))
        return None

    monkeypatch.setattr(moe_grouped, "grouped_experts_forward", fake_forward)
    device = torch.device("cpu")
    tables = SimpleNamespace(
        grouped=SimpleNamespace(workspace=SimpleNamespace(device=device)),
        exact=exact,
    )
    result = exl3._routed_grouped(
        tables,
        torch.zeros(2, 4),
        torch.zeros(2, 1, dtype=torch.long),
        torch.ones(2, 1),
        7.0,
        150.0,
    )
    assert result is None
    assert calls == [(7.0, 150.0, exact)]


def _routing_model():
    model = torch.nn.Module()
    model.layers = torch.nn.ModuleList([torch.nn.Module()])
    model.layers[0].mlp = torch.nn.Module()
    return model


def test_bind_routing_reads_kernel_config(monkeypatch):
    monkeypatch.setenv("GPTQMODEL_EXL3_EXACT_DECODE", "1")
    model = _routing_model()
    paths = ["layers.0.mlp.experts.0.gate"]
    exl3.bind_q4nx_routing(model, paths, kernel=KernelConfig())
    layer = model.layers[0].mlp
    assert layer._q4nx_routing is True
    assert layer._q4nx_forward is exl3.routed_q4nx
    assert layer._q4nx_exact_decode is False
    assert layer._q4nx_tables is None

    exl3.bind_q4nx_routing(model, paths, kernel=KernelConfig(exl3_exact_decode=True))
    assert layer._q4nx_exact_decode is True


def test_grouped_tables_record_exact_flag(monkeypatch):
    linear = SimpleNamespace(bias=None, trellis=torch.empty(1), suh=torch.empty(1))
    banks = [[linear], [linear], [linear]]
    monkeypatch.setattr(
        moe_grouped,
        "build_grouped_experts",
        lambda *args, **kwargs: SimpleNamespace(hidden=8),
    )
    tables = exl3._grouped_tables(
        banks, (object(),), torch.device("cpu"), 8, exact=True,
    )
    assert tables.exact is True


def test_routing_tables_pass_exact_to_grouped(monkeypatch):
    linear = exl3.V41Q4NXLinear.from_tensors(
        in_features=16,
        out_features=16,
        name="x",
        tensors={
            "trellis": torch.zeros((1, 1, 32), dtype=torch.int16),
            "suh": torch.ones(16, dtype=torch.float16),
            "svh": torch.ones(16, dtype=torch.float16),
        },
    )
    layer = torch.nn.Module()
    layer.experts = [SimpleNamespace(gate=linear, up=linear, down=linear, limit=10.0)]
    layer._q4nx_exact_decode = True
    calls = []

    def fake_grouped(*args, **kwargs):
        calls.append(args[4] if len(args) > 4 else kwargs.get("exact"))
        return "sentinel"

    monkeypatch.setattr(exl3, "_grouped_tables", fake_grouped)
    assert exl3._routing_tables(layer, torch.device("cpu"), 16) == "sentinel"
    assert calls == [True]
