# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0
import subprocess
import sys
from pathlib import Path

import pytest
import torch
from native_parity_naming import align_state


@pytest.mark.parametrize("device", ["cpu", pytest.param("cuda", marks=pytest.mark.skipif(
    not torch.cuda.is_available(), reason="CUDA unavailable"))])
@pytest.mark.parametrize("dtype", [torch.float32, torch.float16, torch.bfloat16])
def test_integrated_llama_layers_load_dense_state_and_match_gradients(device, dtype):
    from transformers import LlamaConfig
    from transformers.models.llama.modeling_llama import LlamaMLP as ReferenceMLP
    from transformers.models.llama.modeling_llama import LlamaRMSNorm as ReferenceNorm

    from gptqmodel.models.ports.native.llama.modeling_llama import LlamaMLP, LlamaRMSNorm

    torch.manual_seed(445)
    config = LlamaConfig(hidden_size=32, intermediate_size=48, hidden_act="prelu", mlp_bias=True)
    for actual, reference in [(LlamaMLP(config), ReferenceMLP(config)), (LlamaRMSNorm(32), ReferenceNorm(32))]:
        actual = actual.to(device, dtype)
        reference = reference.to(device, dtype)
        source_state = reference.state_dict()
        pairs, missing, unexpected = align_state(
            source_state,
            actual.state_dict(),
            aliases={"gate_proj": "gate", "up_proj": "up", "down_proj": "down"},
        )
        assert not missing and not unexpected
        actual.load_state_dict(
            {target: source_state[source] for source, target in pairs.items()},
            strict=True,
        )
        x = torch.randn(2, 7, 32, device=device, dtype=dtype, requires_grad=True)
        y = x.detach().clone().requires_grad_()
        weights = torch.randn_like(x)
        out, expected = actual(x), reference(y)
        torch.testing.assert_close(out, expected, rtol=0, atol=0)
        (out * weights).sum().backward()
        (expected * weights).sum().backward()
        torch.testing.assert_close(x.grad, y.grad, rtol=0, atol=0)
        for source_name, target_name in pairs.items():
            torch.testing.assert_close(
                actual.get_parameter(target_name).grad,
                reference.get_parameter(source_name).grad,
                rtol=0,
                atol=0,
            )


def test_shared_layers_run_with_model_frameworks_blocked():
    code = """
import sys
class Guard:
    def find_spec(self, name, *args):
        if name.split('.')[0] in ('transformers', 'gptqmodel'):
            raise AssertionError(name)
sys.meta_path.insert(0, Guard())
import torch
from gptqmodel_torch.llama import _MLP, _RMSNorm
from gptqmodel_torch.llama_layers import GatedMLP, LlamaRMSNorm
config = {'hidden_size': 16, 'intermediate_size': 32,
          'quantization_config': {'quant_method': 'awq', 'bits': 4, 'group_size': 16}}
block, norm = _MLP(config, 16), _RMSNorm(16, 1e-5)
assert isinstance(block, GatedMLP) and isinstance(norm, LlamaRMSNorm)
for module in (block.up, block.gate, block.down):
    module.qweight.fill_(0x11111111)
    module.qzeros.zero_()
    module.scales.fill_(1/16)
x = torch.ones(2, 16)
y = block(norm(x))
assert y.shape == x.shape and torch.isfinite(y).all()
block.activation = torch.nn.functional.relu
assert not torch.equal(y, block(norm(x)))
"""
    subprocess.run([sys.executable, "-c", code], cwd=Path(__file__).resolve().parents[1], check=True)
