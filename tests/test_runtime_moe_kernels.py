# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0
"""Package-owned optional MoE kernel bridges."""

import ast
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch
import torch.nn as nn

from gptqmodel.models.ports.runtime import moe_kernels


@pytest.fixture(autouse=True)
def _reset_kernels():
    moe_kernels._DEEPGEMM = None
    moe_kernels._SONICMOE = None
    yield
    moe_kernels._DEEPGEMM = None
    moe_kernels._SONICMOE = None


class _DeepGemmFakeKernel:
    def __init__(self):
        self.calls = []

    def get_mk_alignment_for_contiguous_layout(self):
        return 2

    def m_grouped_bf16_gemm_nt_contiguous(self, act, weight, out, layout, use_psum_layout=False):
        self.calls.append(("nt", use_psum_layout))
        self._run(act, weight, out, layout, transposed_weight=False)

    def m_grouped_bf16_gemm_nn_contiguous(self, act, weight, out, layout, use_psum_layout=False):
        self.calls.append(("nn", use_psum_layout))
        self._run(act, weight, out, layout, transposed_weight=True)

    @staticmethod
    def _run(act, weight, out, layout, *, transposed_weight):
        out.zero_()
        for expert in range(weight.shape[0]):
            rows = (layout == expert).nonzero().flatten()
            if rows.numel() == 0:
                continue
            if transposed_weight:
                out[rows] = act[rows] @ weight[expert]
            else:
                out[rows] = act[rows] @ weight[expert].t()


class _Experts(nn.Module):
    def __init__(self, *, num_experts=2, hidden=4, intermediate=3, is_transposed=False, has_bias=False):
        super().__init__()
        self.num_experts = num_experts
        self.has_gate = True
        self.has_bias = has_bias
        self.has_post_expert_norm = False
        self.is_transposed = is_transposed
        self.is_concatenated = True
        self._is_expert_parallel = False
        self.act_fn = nn.SiLU()
        self.config = SimpleNamespace(hidden_act="silu")
        up_shape = (num_experts, hidden, 2 * intermediate) if is_transposed else (num_experts, 2 * intermediate, hidden)
        down_shape = (num_experts, intermediate, hidden) if is_transposed else (num_experts, hidden, intermediate)
        self.gate_up_proj = nn.Parameter(torch.randn(*up_shape))
        self.down_proj = nn.Parameter(torch.randn(*down_shape))
        if has_bias:
            self.gate_up_proj_bias = nn.Parameter(torch.randn(num_experts, 2 * intermediate))
            self.down_proj_bias = nn.Parameter(torch.randn(num_experts, hidden))

    def _apply_gate(self, gate_up_out):
        gate, up = gate_up_out.chunk(2, dim=-1)
        return self.act_fn(gate) * up


def _reference(experts, hidden, index, weights):
    num_tokens, hidden_dim = hidden.shape
    out = torch.zeros_like(hidden)
    for token in range(num_tokens):
        for slot in range(index.shape[1]):
            expert = index[token, slot].item()
            gate_up = experts.gate_up_proj[expert]
            if experts.is_transposed:
                projection = hidden[token] @ gate_up
            else:
                projection = gate_up @ hidden[token]
            if experts.has_bias:
                projection = projection + experts.gate_up_proj_bias[expert]
            if experts.has_gate:
                gate, up = projection.chunk(2, dim=-1)
                projection = torch.nn.functional.silu(gate) * up
            else:
                projection = experts.act_fn(projection)
            down = experts.down_proj[expert]
            if experts.is_transposed:
                result = projection @ down
            else:
                result = down @ projection
            if experts.has_bias:
                result = result + experts.down_proj_bias[expert]
            out[token] += weights[token, slot] * result
    return out


@pytest.mark.parametrize("is_transposed", [False, True])
@pytest.mark.parametrize("has_bias", [False, True])
def test_deepgemm_bf16_matches_independent_reference(monkeypatch, is_transposed, has_bias):
    torch.manual_seed(7)
    fake = _DeepGemmFakeKernel()
    monkeypatch.setattr(moe_kernels, "_load_hub_kernel", lambda repo, version: fake)
    monkeypatch.setattr(moe_kernels, "_is_sm100", lambda: False)
    experts = _Experts(is_transposed=is_transposed, has_bias=has_bias)
    experts.gate_up_proj = nn.Parameter(experts.gate_up_proj.to(torch.bfloat16))
    experts.down_proj = nn.Parameter(experts.down_proj.to(torch.bfloat16))
    if has_bias:
        experts.gate_up_proj_bias = nn.Parameter(experts.gate_up_proj_bias.to(torch.bfloat16))
        experts.down_proj_bias = nn.Parameter(experts.down_proj_bias.to(torch.bfloat16))
    hidden = torch.randn(4, 4, dtype=torch.bfloat16)
    index = torch.tensor([[0, 1], [1, 0], [0, 0], [1, 1]])
    weights = torch.rand(4, 2, dtype=torch.bfloat16)

    actual = moe_kernels.deepgemm_bf16_experts_forward(experts, hidden, index, weights)
    expected = _reference(experts, hidden, index, weights)

    assert fake.calls == [("nn" if is_transposed else "nt", False), ("nn" if is_transposed else "nt", False)]
    torch.testing.assert_close(actual, expected, atol=2e-2, rtol=2e-2)


def test_deepgemm_bf16_pads_aligned_layout(monkeypatch):
    torch.manual_seed(11)
    fake = _DeepGemmFakeKernel()
    monkeypatch.setattr(moe_kernels, "_load_hub_kernel", lambda repo, version: fake)
    monkeypatch.setattr(moe_kernels, "_is_sm100", lambda: False)
    experts = _Experts(num_experts=2, hidden=4, intermediate=3)
    experts.gate_up_proj = nn.Parameter(experts.gate_up_proj.to(torch.bfloat16))
    experts.down_proj = nn.Parameter(experts.down_proj.to(torch.bfloat16))
    hidden = torch.randn(2, 4, dtype=torch.bfloat16)
    index = torch.tensor([[0], [1]])
    weights = torch.ones(2, 1, dtype=torch.bfloat16)
    actual = moe_kernels.deepgemm_bf16_experts_forward(experts, hidden, index, weights)
    expected = _reference(experts, hidden, index, weights)
    torch.testing.assert_close(actual, expected, atol=2e-2, rtol=2e-2)


def test_deepgemm_bf16_rejects_non_bfloat16():
    experts = _Experts()
    hidden = torch.randn(2, 4)
    with pytest.raises(ValueError, match="bfloat16"):
        moe_kernels.deepgemm_bf16_experts_forward(
            experts, hidden, torch.zeros(2, 1, dtype=torch.long), torch.ones(2, 1)
        )


def test_deepgemm_missing_kernel_symbols_raises(monkeypatch):
    monkeypatch.setattr(moe_kernels, "_load_hub_kernel", lambda repo, version: object())
    with pytest.raises(ImportError, match="deep-gemm"):
        moe_kernels._deepgemm_kernel()


def test_sonicmoe_forward_maps_arguments(monkeypatch):
    calls = {}

    class ActivationType:
        SWIGLU = "swiglu"
        GEGLU = "geglu"
        REGLU = "reglu"

    def routing(hidden, router_scores, token_indices, expert_ids, up, up_bias, down, down_bias, **kwargs):
        calls["args"] = (hidden, router_scores, token_indices, expert_ids, up, up_bias, down, down_bias)
        calls["kwargs"] = kwargs
        return hidden * 2, None

    kernel = SimpleNamespace(enums=SimpleNamespace(ActivationType=ActivationType), moe_general_routing_inputs=routing)
    monkeypatch.setattr(moe_kernels, "_load_hub_kernel", lambda repo, version: kernel)
    experts = _Experts(has_bias=True)
    hidden = torch.randn(3, 4)
    index = torch.tensor([[0, 1], [1, 0], [0, 0]])
    weights = torch.rand(3, 2)

    with torch.no_grad():
        output = moe_kernels.sonicmoe_experts_forward(experts, hidden, index, weights)

    assert torch.equal(output, hidden * 2)
    passed_hidden, scores, token_idx, expert_ids, up, up_bias, down, down_bias = calls["args"]
    assert passed_hidden is hidden
    assert torch.equal(scores, weights.reshape(-1))
    assert token_idx.dtype == torch.int32
    assert token_idx.tolist() == [0, 0, 1, 1, 2, 2]
    assert expert_ids.dtype == torch.int32
    assert expert_ids.tolist() == [0, 1, 1, 0, 0, 0]
    assert up.shape == (6, 4, 2)
    assert down.shape == (4, 3, 2)
    assert up_bias is experts.gate_up_proj_bias
    assert down_bias is experts.down_proj_bias
    assert calls["kwargs"]["E"] == 2
    assert calls["kwargs"]["activation_type"] == "swiglu"
    assert calls["kwargs"]["is_inference_mode_enabled"] is True
    assert calls["kwargs"]["concat_layout"] is True
    assert calls["kwargs"]["stream_id"] is None


def test_sonicmoe_rejects_unsupported_configuration(monkeypatch):
    monkeypatch.setattr(moe_kernels, "_load_hub_kernel", lambda repo, version: object())
    experts = _Experts()
    hidden = torch.randn(2, 4)
    index = torch.zeros(2, 1, dtype=torch.long)
    weights = torch.ones(2, 1)

    experts.has_gate = False
    with pytest.raises(ValueError, match="gated"):
        moe_kernels.sonicmoe_experts_forward(experts, hidden, index, weights)
    experts.has_gate = True

    experts.has_post_expert_norm = True
    with pytest.raises(ValueError, match="post-expert norm"):
        moe_kernels.sonicmoe_experts_forward(experts, hidden, index.reshape(2, 1), weights)
    experts.has_post_expert_norm = False

    experts.limit = 1
    with pytest.raises(ValueError, match="expert clipping"):
        moe_kernels.sonicmoe_experts_forward(experts, hidden, index.reshape(2, 1), weights)
    del experts.limit

    experts.config.hidden_act = "gelu_new"
    with pytest.raises(ValueError, match="gelu_new"):
        moe_kernels.sonicmoe_experts_forward(experts, hidden, index.reshape(2, 1), weights)


@pytest.mark.parametrize("implementation", ["deepgemm", "sonicmoe"])
@torch.no_grad()
def test_step3p7_fused_experts_preserve_batched_shape(monkeypatch, implementation):
    from gptqmodel.models.ports.step3p7.modeling_step3p7 import Step3p7Experts

    calls = []
    deepgemm = _DeepGemmFakeKernel()
    monkeypatch.setattr(moe_kernels, "_is_sm100", lambda: False)

    def routing(hidden, scores, token_indices, expert_ids, up, up_bias, down, down_bias, **kwargs):
        calls.append(hidden.shape)
        assert kwargs["activation_type"] == "swiglu"
        output = torch.zeros_like(hidden)
        for token, expert, score in zip(token_indices.tolist(), expert_ids.tolist(), scores):
            gate, value = (up[:, :, expert] @ hidden[token]).chunk(2)
            output[token] += score * (down[:, :, expert] @ (torch.nn.functional.silu(gate) * value))
        return output, None

    sonicmoe = SimpleNamespace(
        enums=SimpleNamespace(ActivationType=SimpleNamespace(SWIGLU="swiglu")),
        moe_general_routing_inputs=routing,
    )
    kernel = deepgemm if implementation == "deepgemm" else sonicmoe
    monkeypatch.setattr(moe_kernels, "_load_hub_kernel", lambda repo, version: kernel)

    from gptqmodel.models.ports.runtime.configuration import ConfigBase

    config = ConfigBase(
        experts=2, hidden_size=4, moe_intermediate_size=3, experts_implementation="eager"
    )
    experts = Step3p7Experts(config).to(dtype=torch.bfloat16)
    torch.manual_seed(19)
    for parameter in experts.parameters():
        parameter.normal_(std=0.25)
    hidden = torch.randn(2, 2, 4, dtype=torch.bfloat16)
    indices = torch.tensor([[[0, 1], [1, 0]], [[1, 0], [0, 1]]])
    weights = torch.rand(2, 2, 2, dtype=torch.bfloat16)
    expected = experts(hidden, indices, weights)

    config.resolved_experts = implementation
    actual = experts(hidden, indices, weights)

    if implementation == "deepgemm":
        assert len(deepgemm.calls) == 2
    else:
        assert calls == [(4, 4)]
    torch.testing.assert_close(actual, expected, atol=2e-3, rtol=2e-3)


def test_moe_kernel_module_has_no_framework_import():
    for name in ("moe.py", "moe_kernels.py"):
        path = Path("gptqmodel/models/ports/runtime") / name
        tree = ast.parse(path.read_text())
        for node in ast.walk(tree):
            if isinstance(node, ast.ImportFrom) and (node.module or "").startswith("transformers"):
                raise AssertionError(f"{path} imports {node.module}")
            if isinstance(node, ast.Import):
                for alias in node.names:
                    if alias.name.startswith("transformers"):
                        raise AssertionError(f"{path} imports {alias.name}")
