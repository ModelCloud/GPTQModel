# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0
"""A legacy floor-width symmetric checkpoint must load on the AUTO kernel.

``_hf_legacy_qzeros_quant_linear`` defers a symmetric checkpoint's ``qzeros``
so the core loader does not compare the pre-#2983 floor width with the current
buffer, and ``_materialize_hf_sym_qzeros`` rebuilds it afterwards. The rebuild
used ``register_buffer`` unconditionally, but a Marlin layer keeps its zero
point in a packed ``Parameter`` and never reads the words, so an AUTO load on
CUDA raised ``KeyError: attribute 'qzeros' already exists`` before
``gptqmodel_post_init`` could run. The portable Torch kernel was unaffected,
which is why only the CPU path was covered before.

The fixtures are the same tiny aligned Llama the interop tests use: every
projection is 32-aligned, so AUTO selects Marlin on CUDA and the portable Torch
kernel on CPU.
"""

import json
import os

import pytest
import torch
from safetensors.torch import load_file, save_file
from transformers import AutoModelForCausalLM, LlamaConfig, LlamaForCausalLM

from gptqmodel import BACKEND, CalibrationConfig, GPTQModel
from gptqmodel.nn_modules.qlinear import GPTQQuantLinear
from gptqmodel.quantization import QuantizeConfig
from gptqmodel.utils.model import _materialize_hf_sym_qzeros
from tests.accelerator_gates import requires_nvidia_cuda


_ACCELERATE_DISPATCH_REASON = (
    "Transformers' own Accelerate dispatch (device_map='auto' with max_memory/offload_folder) cannot run in a GPT-QModel process: gptqmodel._accelerate_isolation makes Transformers treat Accelerate as unavailable (#6471). GPT-QModel placement is gptqmodel.weight_loader."
)


BITS = 4
GROUP = 32
HIDDEN = 64
INTERMEDIATE = 128
VOCAB = 32


def _save_tokenizer(directory):
    # A word-level vocabulary trained on ordinary text: the HF bridge rejects
    # a tokenizer that cannot encode text (#6386).
    from tests.tiny_remote_models import build_wordlevel_tokenizer

    build_wordlevel_tokenizer(vocab_size=VOCAB).save_pretrained(directory)


def _tiny_llama():
    config = LlamaConfig(
        vocab_size=VOCAB,
        hidden_size=HIDDEN,
        intermediate_size=INTERMEDIATE,
        num_hidden_layers=1,
        num_attention_heads=4,
        num_key_value_heads=4,
        max_position_embeddings=32,
        tie_word_embeddings=False,
        bos_token_id=1,
        eos_token_id=2,
    )
    torch.manual_seed(0)
    return LlamaForCausalLM(config).half()


def _legacy_quantize_config():
    """A ``quantize_config.json`` shaped like a pre-#2983 GPT-QModel 5.x save."""

    return {
        "bits": BITS,
        "group_size": GROUP,
        "desc_act": False,
        "sym": True,
        "quant_method": "gptq",
        "checkpoint_format": "gptq",
        "meta": {
            "quantizer": ["gptqmodel:5.1.0-dev"],
            "uri": "https://github.com/modelcloud/gptqmodel",
            "damp_percent": 0.05,
            "damp_auto_increment": 0.01,
            "static_groups": False,
            "true_sequential": True,
            "mse": 0.0,
            "v2": False,
            "v2_alpha": 0.25,
            "act_group_aware": True,
            "pack_impl": "cpu",
        },
    }


def _build_legacy_checkpoint(tmp_path):
    current_dir = tmp_path / "current"
    _tiny_llama().save_pretrained(current_dir)
    _save_tokenizer(current_dir)

    wrapped = GPTQModel.load(
        str(current_dir),
        quantize_config=QuantizeConfig(
            bits=BITS, group_size=GROUP, desc_act=False, sym=True, device="cpu",
        ),
        backend=BACKEND.GPTQ_TORCH,
    )
    wrapped.quantize(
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
    wrapped.save(current_dir)

    # Every projection here is 32-aligned, so the legacy writer and the current
    # writer agree on the width. The marker alone is what makes the bridge defer
    # the buffer, which is the state this regression is about.
    legacy_dir = tmp_path / "legacy"
    legacy_dir.mkdir()
    for name in os.listdir(current_dir):
        if name.startswith("model") and name.endswith(".safetensors"):
            state = load_file(os.path.join(current_dir, name))
            save_file(state, os.path.join(legacy_dir, name), metadata={"format": "pt"})
        elif name.endswith(".json"):
            with open(os.path.join(current_dir, name), encoding="utf-8") as handle:
                payload = json.load(handle)
            if name == "quantize_config.json":
                payload = _legacy_quantize_config()
            elif name == "config.json":
                payload["quantization_config"] = {
                    **_legacy_quantize_config(),
                    "backend": "auto",
                }
            with open(os.path.join(legacy_dir, name), "w", encoding="utf-8") as handle:
                json.dump(payload, handle, indent=2)
    return legacy_dir


def _load(directory, device):
    return AutoModelForCausalLM.from_pretrained(str(directory)).to(device)


def _forward(model, device):
    ids = torch.tensor([[1, 2, 3, 4, 5, 6, 7, 8]], dtype=torch.long, device=device)
    with torch.no_grad():
        logits = model(input_ids=ids).logits
    assert torch.isfinite(logits.float()).all()
    return logits


def _marlin_zero_point_owner(owned):
    """A ``MarlinLinear`` instance without its CUDA-only constructor.

    The decision under test is the kernel's *type*, not the tensor it holds: a
    portable kernel with a ``Parameter`` ``qzeros`` (the state a class swap
    leaves behind) must be rebuilt, so the stand-in has to be a real Marlin
    layer rather than a Torch layer dressed as one.
    """

    from gptqmodel.nn_modules.qlinear.marlin import MarlinLinear

    module = MarlinLinear.__new__(MarlinLinear)
    torch.nn.Module.__init__(module)
    module.register_parameter(
        "qweight",
        torch.nn.Parameter(torch.zeros(1, dtype=torch.int32), requires_grad=False),
    )
    module.register_parameter("qzeros", torch.nn.Parameter(owned, requires_grad=False))
    module._HF_DEFER_SYM_QZEROS = True
    return module


def test_deferred_qzeros_are_skipped_for_a_kernel_that_owns_the_zero_point():
    """A Marlin ``Parameter``-owned zero point must not be replaced by a buffer."""

    owned = torch.zeros(2, 8, dtype=torch.float16)
    module = _marlin_zero_point_owner(owned)

    # Before the fix this raised `KeyError: attribute 'qzeros' already exists`.
    _materialize_hf_sym_qzeros(torch.nn.Sequential(module))

    assert module._HF_DEFER_SYM_QZEROS is False
    assert "qzeros" not in module._buffers
    assert isinstance(module.qzeros, torch.nn.Parameter)
    assert torch.equal(module.qzeros.detach(), owned)


def test_deferred_qzeros_are_materialized_for_a_buffer_owned_zero_point(tmp_path):
    """The portable kernel still gets its rebuilt constant zero point."""

    legacy_dir = _build_legacy_checkpoint(tmp_path)
    model = _load(legacy_dir, "cpu")

    module = next(
        m for m in model.modules()
        if isinstance(m, GPTQQuantLinear) and "qzeros" in m._buffers
    )
    module._HF_DEFER_SYM_QZEROS = True
    before = module.qzeros.detach().clone()

    _materialize_hf_sym_qzeros(model)

    assert module._HF_DEFER_SYM_QZEROS is False
    assert "qzeros" in module._buffers
    assert torch.equal(module.qzeros, before)


def test_legacy_symmetric_checkpoint_loads_through_plain_hf_on_cpu(tmp_path):
    legacy_dir = _build_legacy_checkpoint(tmp_path)
    model = _load(legacy_dir, "cpu").eval()
    _forward(model, "cpu")
    assert not any(
        getattr(m, "_HF_DEFER_SYM_QZEROS", False) for m in model.modules()
    )


@pytest.mark.skipif(not requires_nvidia_cuda(), reason="Marlin needs an NVIDIA CUDA build")
def test_legacy_symmetric_checkpoint_loads_on_the_auto_marlin_kernel(tmp_path):
    from gptqmodel.nn_modules.qlinear.marlin import MarlinLinear

    legacy_dir = _build_legacy_checkpoint(tmp_path)
    model = _load(legacy_dir, "cuda:0").eval()

    assert any(isinstance(m, MarlinLinear) for m in model.modules())
    assert not any(
        getattr(m, "_HF_DEFER_SYM_QZEROS", False) for m in model.modules()
    )
    _forward(model, "cuda")


@pytest.mark.skip(reason=_ACCELERATE_DISPATCH_REASON)
@pytest.mark.skipif(not torch.cuda.is_available(), reason="AUTO selects Marlin only on CUDA")
def test_legacy_symmetric_checkpoint_loads_when_auto_resolves_to_cpu(tmp_path):
    """A deferred qzeros must not hide the all-CPU reselect (#6152).

    ``device_map="auto"`` selects Marlin before ``max_memory`` resolves the
    map. When it resolves to CPU, the bridge must still reinterpret the layer
    with the portable kernel and rebuild the deferred zero point; a meta
    ``qzeros`` placeholder is not an offload map.
    """

    from gptqmodel.nn_modules.qlinear.torch import TorchLinear

    legacy_dir = _build_legacy_checkpoint(tmp_path)
    model = AutoModelForCausalLM.from_pretrained(
        str(legacy_dir),
        attn_implementation="eager",
        device_map="auto",
        max_memory={0: "1KiB", "cpu": "4GiB"},
    ).eval()

    _forward(model, "cpu")
    quantized = [module for module in model.modules() if hasattr(module, "qweight")]
    assert quantized
    assert all(isinstance(module, TorchLinear) for module in quantized)
    assert not any(
        getattr(module, "_HF_DEFER_SYM_QZEROS", False) for module in model.modules()
    )


@pytest.mark.skip(reason=_ACCELERATE_DISPATCH_REASON)
@pytest.mark.skipif(not torch.cuda.is_available(), reason="AUTO selects Marlin only on CUDA")
def test_matching_width_legacy_checkpoint_loads_on_cpu_offload(tmp_path):
    """A matching-width legacy checkpoint needs no offload refusal (#6396).

    ``_materialize_hf_sym_qzeros`` refuses to rebuild a deferred ``qzeros`` on
    a CPU/disk-offloaded layer, because the words live in Accelerate's map.
    #6396 made the bridge defer only a genuine floor-width projection, so this
    fixture (every projection 32-aligned) loads its checkpoint buffer and the
    refusal never applies. The floor-width control keeps the refusal.
    """

    legacy_dir = _build_legacy_checkpoint(tmp_path)
    model = AutoModelForCausalLM.from_pretrained(
        str(legacy_dir),
        attn_implementation="eager",
        device_map="auto",
        max_memory={0: "32KiB", "cpu": "4GiB"},
    ).eval()

    assert not any(
        getattr(module, "_HF_DEFER_SYM_QZEROS", False) for module in model.modules()
    )
