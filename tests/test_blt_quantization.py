# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0
import pytest
import torch
from test_blt_local_port import Reference, ReferenceConfig, tiny
from test_llama_local_port import save_tokenizer

from gptqmodel import BACKEND, CalibrationConfig, DtypeConfig, EagerAttn, GPTQModel, OffloadConfig, PlacementConfig
from gptqmodel.nn_modules.qlinear import BaseQuantLinear
from gptqmodel.quantization.config import AWQConfig, GPTQConfig
from gptqmodel.weight_loader import safe_open


@pytest.mark.parametrize("recipe", [AWQConfig, GPTQConfig])
def test_calibrate_patch_backbone_save_reload(tmp_path, recipe):
    src = tmp_path / "source"
    torch.manual_seed(17)
    model = Reference(ReferenceConfig(**tiny()))
    model.save(src)
    save_tokenizer(src)
    projections = {"q": "q_proj", "k": "k_proj", "v": "v_proj", "out": "o_proj"}
    cross_attention_weights = {}
    with safe_open(src / "model.safetensors") as checkpoint:
        for tower, layer_count in (("local_encoder", 1), ("local_decoder", 2)):
            for layer in range(layer_count):
                prefix = f"model.{tower}.cross_attn_layers.{layer}"
                for runtime, released in projections.items():
                    cross_attention_weights[f"{prefix}.{runtime}.weight"] = checkpoint.get_tensor(
                        f"{prefix}.{released}.weight"
                    ).to(torch.float16)
    wrapper = GPTQModel.load(
        str(src),
        quantization=recipe(
            bits=4, group_size=16, placement=PlacementConfig(device="cpu"), fallback=None, offload=OffloadConfig(path=str(tmp_path / 'offload')),
        ),
        backend=BACKEND.TORCH,
        dtypes=DtypeConfig(compute=torch.float16),
        attn=EagerAttn(),
    )
    assert wrapper.checkpoint_source is not None
    assert all(wrapper.model.get_parameter(name).is_meta for name in cross_attention_weights)
    targets = {
        n
        for n, m in wrapper.model.named_modules()
        if n.startswith("model.global_transformer.layers.") and isinstance(m, torch.nn.Linear)
    }
    assert targets
    ids = torch.tensor([[7, 9, 2, 11, 4, 19, 22, 5]])
    patches = torch.tensor([[1, 3, 2, 2]])
    rows = [{"input_ids": ids, "patch_lengths": patches}, {"input_ids": ids.flip(-1)}]
    wrapper.quantize(CalibrationConfig(dataset=rows, batch_size=1, min_length=1), backend=BACKEND.TORCH)
    meta_params = [n for n, p in wrapper.model.named_parameters() if p.is_meta]
    meta_buffers = [n for n, b in wrapper.model.named_buffers() if b.is_meta]
    assert not meta_params and not meta_buffers, f"meta tensors remain: {meta_params + meta_buffers}"
    for name, expected in cross_attention_weights.items():
        torch.testing.assert_close(wrapper.model.get_parameter(name), expected, atol=0, rtol=0, msg=name)
    assert {n for n, m in wrapper.model.named_modules() if isinstance(m, BaseQuantLinear)} == targets
    with torch.inference_mode():
        logits = wrapper.model(ids, patch_lengths=patches, use_cache=False).logits
    assert logits.isfinite().all()
    packed = tmp_path / "packed"
    wrapper.save(str(packed))
    with safe_open(packed / "model.safetensors") as checkpoint:
        for name, expected in cross_attention_weights.items():
            torch.testing.assert_close(checkpoint.get_tensor(name), expected, atol=0, rtol=0, msg=name)
    restored = GPTQModel.load(
        str(packed),
        backend=BACKEND.AWQ_TORCH if recipe is AWQConfig else BACKEND.TORCH,
        placement=PlacementConfig(device="cpu"),
        dtypes=DtypeConfig(compute=torch.float16),
        attn=EagerAttn(),
    )
    assert {n for n, m in restored.model.named_modules() if isinstance(m, BaseQuantLinear)} == targets
    with torch.inference_mode():
        torch.testing.assert_close(
            restored.model(ids, patch_lengths=patches, use_cache=False).logits, logits, atol=0, rtol=0
        )
