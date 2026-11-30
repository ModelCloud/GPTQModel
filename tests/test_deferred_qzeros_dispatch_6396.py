# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0
"""A matching-width legacy ``qzeros`` must not be deferred to the meta device.

``_hf_legacy_qzeros_quant_linear`` used to defer every symmetric checkpoint
from a pre-7.3.4 producer. The deferral hides ``qzeros`` from the loader's
expected-key set, which is needed only when the checkpoint uses the pre-#2983
floor width (``out_features // 32 * bits``). For a 32-aligned projection the
legacy and current widths are identical, but the buffer was still hidden and
stayed on the meta device until ``hf_gptqmodel_post_init``. Optimum runs that
after the dispatcher, so a mixed GPU/CPU map failed with
``ValueError: qzeros is on the meta device`` (#6396).
"""

import json
import os

import pytest
import torch
from safetensors.torch import save_file
from transformers import AutoModelForCausalLM, LlamaConfig, LlamaForCausalLM

from gptqmodel.nn_modules.qlinear import GPTQQuantLinear
from gptqmodel.nn_modules.qlinear.torch import TorchLinear
from gptqmodel.utils.importer import _hf_legacy_qzeros_quant_linear


_ACCELERATE_DISPATCH_REASON = (
    "Transformers' own Accelerate dispatch (device_map='auto' with max_memory/offload_folder) cannot run in a GPT-QModel process: gptqmodel._accelerate_isolation makes Transformers treat Accelerate as unavailable (#6471). GPT-QModel placement is gptqmodel.weight_loader."
)


BITS = 4
GROUP = 32
HIDDEN = 64
INTERMEDIATE = 128
VOCAB = 32
PROJECTIONS = ("q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj")

REAL_LEGACY_CHECKPOINT = (
    "/monster/data/model/DeepSeek-R1-Distill-Qwen-7B-gptqmodel-4bit-vortex-v1"
)


def _tiny_llama(intermediate_size=INTERMEDIATE):
    config = LlamaConfig(
        vocab_size=VOCAB,
        hidden_size=HIDDEN,
        intermediate_size=intermediate_size,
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
    """A ``quantize_config.json`` shaped like a pre-#2983 GPT-QModel 5.x save.

    ``gptq_torch`` keeps the CPU tests on ``TorchLinear`` (a checkpoint-layout
    buffer); the AUTO CPU kernel may rebind ``qzeros`` to a private layout.
    """

    return {
        "bits": BITS,
        "group_size": GROUP,
        "desc_act": False,
        "sym": True,
        "quant_method": "gptq",
        "checkpoint_format": "gptq",
        "backend": "gptq_torch",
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


def _build_legacy_checkpoint(directory, *, intermediate_size=INTERMEDIATE):
    """Write a symmetric legacy checkpoint with packed GPTQ buffers.

    A projection whose ``out_features`` is not 32-aligned gets the pre-#2983
    floor-width ``qzeros`` (the writer dropped the partial 32-wide tail); a
    32-aligned projection keeps the current width, which the legacy writer also
    produced.
    """

    model = _tiny_llama(intermediate_size)
    state = model.state_dict()

    for name, module in list(model.named_modules()):
        if not isinstance(module, torch.nn.Linear):
            continue
        if name.rsplit(".", 1)[-1] not in PROJECTIONS:
            continue
        layer = TorchLinear(
            bits=BITS,
            group_size=GROUP,
            desc_act=False,
            sym=True,
            in_features=module.in_features,
            out_features=module.out_features,
            bias=False,
            register_buffers=True,
        )
        prefix = name + "."
        state[prefix + "qweight"] = layer.qweight.clone()
        state[prefix + "scales"] = layer.scales.clone()
        state[prefix + "g_idx"] = layer.g_idx.clone()
        qzeros = layer.qzeros.clone()
        legacy_cols = module.out_features // 32 * BITS
        if legacy_cols < qzeros.shape[1]:
            qzeros = qzeros[:, :legacy_cols].contiguous()
        state[prefix + "qzeros"] = qzeros
        state.pop(name + ".weight")

    os.makedirs(directory, exist_ok=True)
    save_file(state, os.path.join(directory, "model.safetensors"), metadata={"format": "pt"})
    payload = _legacy_quantize_config()
    config = model.config.to_dict()
    config["quantization_config"] = payload
    with open(os.path.join(directory, "config.json"), "w", encoding="utf-8") as handle:
        json.dump(config, handle, indent=2)
    with open(os.path.join(directory, "quantize_config.json"), "w", encoding="utf-8") as handle:
        json.dump(payload, handle, indent=2)
    return directory


def _load(directory, device):
    return AutoModelForCausalLM.from_pretrained(str(directory)).to(device)


def _forward(model):
    device = next(model.parameters()).device
    ids = torch.tensor([[1, 2, 3, 4, 5, 6, 7, 8]], dtype=torch.long, device=device)
    with torch.no_grad():
        logits = model(input_ids=ids).logits
    assert torch.isfinite(logits.float()).all()
    return logits


def _meta_qzeros(model):
    """Layers whose payload is resident but whose ``qzeros`` is still meta.

    A CPU/disk-offloaded layer is a meta placeholder by design: Accelerate
    replays its tensors from the offload map. Only a resident layer with a meta
    ``qzeros`` is the #6396 defect.
    """

    return [
        name
        for name, module in model.named_modules()
        if isinstance(module, GPTQQuantLinear)
        and isinstance(getattr(module, "qweight", None), torch.Tensor)
        and not module.qweight.is_meta
        and isinstance(getattr(module, "qzeros", None), torch.Tensor)
        and module.qzeros.is_meta
    ]


def _spy_on_post_init(monkeypatch):
    """Record the meta ``qzeros`` set the bridge sees before materializing.

    This is the model state the dispatcher would have received.
    """

    from gptqmodel.utils import model as model_utils

    original = model_utils._materialize_hf_sym_qzeros
    seen = []

    def spy(model):
        seen.append(_meta_qzeros(model))
        return original(model)

    monkeypatch.setattr(model_utils, "_materialize_hf_sym_qzeros", spy)
    return seen


def test_matching_width_legacy_layer_keeps_its_qzeros_buffer():
    """A 32-aligned legacy projection must not defer its checkpoint tensor."""

    legacy_cls = _hf_legacy_qzeros_quant_linear(TorchLinear, sym=True)

    aligned = legacy_cls(
        bits=BITS, group_size=GROUP, desc_act=False, sym=True,
        in_features=HIDDEN, out_features=INTERMEDIATE, bias=False,
    )
    assert aligned._HF_DEFER_SYM_QZEROS is False
    assert "qzeros" in aligned.state_dict()

    floor_width = legacy_cls(
        bits=BITS, group_size=GROUP, desc_act=False, sym=True,
        in_features=HIDDEN, out_features=112, bias=False,
    )
    assert floor_width._HF_DEFER_SYM_QZEROS is True
    assert "qzeros" not in floor_width.state_dict()


def test_matching_width_legacy_checkpoint_has_no_meta_qzeros_before_post_init(
    tmp_path, monkeypatch,
):
    """#6396: the loader must leave a real ``qzeros`` for dispatch to place."""

    directory = _build_legacy_checkpoint(tmp_path / "aligned")
    seen = _spy_on_post_init(monkeypatch)

    model = _load(directory, "cpu")

    assert seen, "the HF post-init bridge did not run"
    assert seen[0] == []
    assert _meta_qzeros(model) == []
    _forward(model)


def test_floor_width_legacy_checkpoint_still_defers_and_loads(tmp_path, monkeypatch):
    """The pre-#2983 floor width still defers and is rebuilt after loading."""

    directory = _build_legacy_checkpoint(
        tmp_path / "floor", intermediate_size=112,
    )
    seen = _spy_on_post_init(monkeypatch)

    model = _load(directory, "cpu")

    assert seen, "the HF post-init bridge did not run"
    # gate_proj/up_proj are 112 wide, so their floor-width qzeros is deferred.
    assert "model.layers.0.mlp.gate_proj" in seen[0]
    assert _meta_qzeros(model) == []
    gate = model.model.layers[0].mlp.gate_proj
    assert tuple(gate.qzeros.shape) == (2, 14)  # ceil(112 * 4 / 32)
    assert torch.unique(gate.qzeros).numel() == 1
    _forward(model)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="mixed dispatch needs CUDA")
@pytest.mark.skipif(
    not os.path.isdir(REAL_LEGACY_CHECKPOINT),
    reason="the real pre-7.3.4 checkpoint is not present",
)
@pytest.mark.skip(reason=_ACCELERATE_DISPATCH_REASON)
def test_real_legacy_checkpoint_loads_on_a_mixed_gpu_cpu_map():
    """#6396: the published 4-bit Qwen2 checkpoint on a 3GiB GPU + CPU map.

    A smaller cap reselects every layer to the portable kernel, whose optional
    inductor compile makes the load a multi-minute run on a loaded host; the
    3GiB map keeps Marlin and still exercises the dispatch that used to raise.
    """

    model = AutoModelForCausalLM.from_pretrained(
        REAL_LEGACY_CHECKPOINT,
        device_map="auto",
        max_memory={0: "3GiB", "cpu": "14GiB"},
    ).eval()

    assert _meta_qzeros(model) == []
    _forward(model)
