# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0

import pytest
import torch

from gptqmodel.models.definitions.llama import LlamaQModel
from gptqmodel.models.module_plan import ModulePlan
from gptqmodel.models.ports.native.llama.modeling_llama import LlamaConfig, LlamaForCausalLM
from gptqmodel.nn_modules.hooked_linear import HookedLinear
from gptqmodel.quantization.rotation.hadamard_utils import apply_online_hadamard
from gptqmodel.quantization.rotation.rotation import rotate_mlp_output
from tests.accelerator_gates import requires_nvidia_cuda


@pytest.mark.cuda
@pytest.mark.skipif(not requires_nvidia_cuda(), reason="requires NVIDIA CUDA")
def test_rotated_capture_moves_its_hadamard_factor_with_the_projection():
    native = LlamaForCausalLM(LlamaConfig(
        vocab_size=64, hidden_size=32, intermediate_size=768, num_hidden_layers=1,
        num_attention_heads=2, num_key_value_heads=1, tie_word_embeddings=False,
    )).half().eval()
    block = native.model.layers[0]
    rotate_mlp_output(
        block, torch.eye(32, dtype=torch.float64), torch.device("cpu"),
        plan=ModulePlan.from_tree(LlamaQModel.module_tree), mlp_parent="mlp",
    )
    wrapper = HookedLinear.from_linear(block.mlp.down).cuda().eval()
    x = torch.randn(2, 768, dtype=torch.float16, device="cuda")
    factor = block.mlp.down.had_K.to(x)
    expected = torch.nn.functional.linear(
        apply_online_hadamard(x, True, False, factor, block.mlp.down.K), wrapper.weight, wrapper.bias,
    ).detach()
    wrapper(x)

    with torch.profiler.profile(
        activities=[torch.profiler.ProfilerActivity.CPU, torch.profiler.ProfilerActivity.CUDA],
        record_shapes=True,
    ) as profile:
        for _ in range(3):
            actual = wrapper(x)

    torch.testing.assert_close(actual, expected, atol=0, rtol=0)
    assert not [event for event in profile.events()
                if event.name == "aten::_to_copy" and event.input_shapes[0] == [12, 12]]
    assert wrapper.had_K.device == x.device
    assert wrapper.had_K.dtype == x.dtype
    assert "had_K" not in wrapper.state_dict()
