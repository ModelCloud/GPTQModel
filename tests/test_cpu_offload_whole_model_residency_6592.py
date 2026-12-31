# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0
"""A whole-model ``cpu>accel:0`` placement keeps the weights off the accelerator (#6592).

``simple_dispatch_model`` drives ``cpu>`` entries through a ``CpuOffload``
chain whose members move to the accelerator on use and back only when the
next member runs. A whole-model rule was a chain of one, so after the first
forward the full model stayed resident: a quantized Llama-3.2-1B load with
``placement="cpu>accel:0"`` held as much VRAM after ``generate`` as
``placement="accel:0"``. The entry is now split into its placement units and
the last unit returns to CPU when the model's forward returns.
"""

from __future__ import annotations

import gc

import pytest
import torch
from transformers import LlamaConfig, LlamaForCausalLM

from gptqmodel.utils.model import simple_dispatch_model
from gptqmodel.weight_loader import Placement, remove_hook_from_submodules


requires_accel = pytest.mark.skipif(not torch.cuda.is_available(), reason="needs one accelerator")

_CHECKPOINT = "ModelCloud/Llama-3.2-1B-gptqmodel-ci-4bit"


def _tiny(tied: bool) -> LlamaForCausalLM:
    config = LlamaConfig(
        vocab_size=4096,
        hidden_size=256,
        intermediate_size=512,
        num_hidden_layers=4,
        num_attention_heads=4,
        num_key_value_heads=2,
        max_position_embeddings=64,
        tie_word_embeddings=tied,
    )
    torch.manual_seed(0)
    return LlamaForCausalLM(config).to(torch.float16).eval()


def _allocated() -> int:
    torch.cuda.synchronize()
    return torch.cuda.memory_allocated(0)


def _warm_blas() -> None:
    # The BLAS handle's workspace comes from the caching allocator on the first
    # GEMM and then stays allocated; take it before any baseline.
    a = torch.ones((64, 64), device="cuda:0", dtype=torch.float16)
    (a @ a).sum().item()


@requires_accel
@pytest.mark.parametrize("tied", [True, False], ids=["tied", "untied"])
def test_whole_model_cpu_offload_is_not_resident_after_forward(tied):
    ids = torch.randint(0, 4096, (1, 12))
    with torch.no_grad():
        # CPU FP32 reference, so the accelerator baseline below is untouched.
        expected = _tiny(tied).float()(ids).logits
    gc.collect()
    torch.cuda.empty_cache()
    _warm_blas()

    model = _tiny(tied)
    weight_bytes = sum(p.numel() * p.element_size() for p in model.parameters())
    baseline = _allocated()
    simple_dispatch_model(model, Placement({"": "cpu>cuda:0"}))
    seen = []
    handle = model.model.layers[1].mlp.down_proj.register_forward_hook(lambda _m, _i, o: seen.append(o.device.type))
    with torch.no_grad():
        logits = model(ids).logits
        generated = model.generate(ids, max_new_tokens=3, do_sample=False)
    handle.remove()

    assert seen and set(seen) == {"cuda"}  # every forward executed on the accelerator
    assert logits.device.type == "cpu"  # returned to the caller's device
    torch.testing.assert_close(logits.float(), expected, rtol=2e-2, atol=2e-2)
    assert generated.shape == (1, 15)
    # Before the fix the whole model (all of `weight_bytes`) stayed resident.
    resident = _allocated() - baseline
    assert resident < weight_bytes // 8, (resident, weight_bytes)
    assert all(p.device.type == "cpu" for p in model.parameters())
    remove_hook_from_submodules(model)


@requires_accel
def test_quantized_cpu_offload_releases_vram_after_generate():
    pytest.importorskip("huggingface_hub")
    from huggingface_hub import snapshot_download

    from gptqmodel import DtypeConfig, GPTQModel, PlacementConfig

    try:
        path = snapshot_download(_CHECKPOINT, local_files_only=True)
    except Exception:  # pragma: no cover - checkpoint not cached
        pytest.skip(f"{_CHECKPOINT} is not in the local HF cache")

    _warm_blas()

    def run(placement):
        gc.collect()
        torch.cuda.empty_cache()
        baseline = _allocated()
        model = GPTQModel.load(path, placement=PlacementConfig(plan=placement), dtypes=DtypeConfig(compute=torch.float16))
        ids = model.tokenizer("The capital of France is", return_tensors="pt").input_ids.to("cuda:0")
        tokens = model.generate(input_ids=ids, max_new_tokens=8, do_sample=False)[0].tolist()
        after = _allocated() - baseline
        del model
        return after, tokens

    resident_after, resident_tokens = run("accel:0")
    offload_after, offload_tokens = run("cpu>accel:0")

    assert offload_tokens == resident_tokens
    assert resident_after > 256 * 2**20  # the resident model holds its weights (~1 GiB)
    # Before the fix both held the same ~985 MiB after generate.
    assert offload_after < resident_after // 8, (offload_after, resident_after)
