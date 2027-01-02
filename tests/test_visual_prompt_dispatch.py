# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0
"""Native greedy generation for image prompts expanded inside wrapper models."""

import numpy as np
import pytest
import torch
from PIL import Image

from gptqmodel.models.ports.openvla.processing_prismatic import PrismaticImageProcessor
from gptqmodel_torch import BatchConfig, KVCacheConfig, RadixConfig
from gptqmodel_torch.conditional_dispatch import ConditionalDispatchAdapter
from gptqmodel_torch.dispatch import ContinuousDispatch


def _engine(model):
    adapter = ConditionalDispatchAdapter(model, model.device)
    config = adapter.model.config.get_text_config(decoder=True)
    return ContinuousDispatch(
        model,
        conditional=adapter,
        batching=BatchConfig(batch=3),
        kv=KVCacheConfig(backend="paged", tokens_per_page=2, attn="gather", radix=RadixConfig()),
        model_masks=True,
        dtype=model.dtype,
        device=model.device,
        layer_count=config.num_hidden_layers,
        vocab_size=config.vocab_size,
    )


@torch.inference_mode()
def test_openvla_action_tokens_interleaved_images_and_text():
    from tests.test_openvla_local_port import TOKEN_IDS, _model

    model = _model(fused=False, text_config={"vocab_size": 32064})
    image_processor = PrismaticImageProcessor(
        use_fused_vision_backbone=False,
        image_resize_strategy="resize-naive",
        input_sizes=[[3, 28, 28]],
        means=[[0.5, 0.5, 0.5]],
        stds=[[0.25, 0.25, 0.25]],
    )
    rng = np.random.default_rng(12)
    image = rng.integers(0, 256, (41, 37, 3), dtype=np.uint8)
    media = [dict(image_processor(Image.fromarray(array), return_tensors="pt")) for array in (image, 255 - image)] + [
        {}
    ]
    ids = torch.tensor([TOKEN_IDS])
    # Train just two rows of this tiny output head to distinguish the images
    # using genuine final decoder features and valid OpenVLA action-bin IDs.
    features = [
        model(ids, **data, output_hidden_states=True, use_cache=False).hidden_states[-1][0, -1].double()
        for data in media[:2]
    ]
    direction = features[0] / features[0].norm() - features[1] / features[1].norm()
    direction = (direction / direction.norm()).to(model.dtype)
    head = model.get_output_embeddings().weight
    head.zero_()
    head[31980].copy_(direction)
    head[31981].copy_(-direction)
    n_tokens = model.get_action_dim()
    dispatch = _engine(model)
    observed, expected = {}, {}
    patches = model.vision_backbone.featurizer.patch_embed.num_patches
    for i, data in enumerate(media):
        expected[i] = model.generate(ids, **data, do_sample=False, max_new_tokens=n_tokens)[0, -n_tokens:].tolist()
        dispatch.submit(i, ids[0], max_new_tokens=n_tokens, processor_inputs=data)
        observed[i] = []
    assert expected[0] != expected[1]
    positions = []
    original = model.language_model.register_forward_pre_hook(
        lambda _, args, kw: positions.append((kw["cache"].get_seq_length(), kw["attention_mask"].size(1))),
        with_kwargs=True,
    )
    try:
        for _ in range(n_tokens):
            for key, token, _ in dispatch.step():
                observed[key].append(token)
    finally:
        original.remove()
    assert observed == expected
    assert positions == [
        (0 if step == 0 else len(TOKEN_IDS) + step + extra - 1, len(TOKEN_IDS) + step + extra)
        for step in range(n_tokens)
        for extra in (patches, patches, 0)
    ]
    assert not dispatch._prefix


@pytest.mark.parametrize("family", ["ovis1", "ovis1_truncated", "ovis2_5", "ovis2_6_moe", "ovis2_6_next"])
@torch.inference_mode()
def test_ovis_delegated_image_generation(family):
    from eager_ssm_kernels import eager_torch_ssm_kernels

    from tests import (
        test_ovis2_5_local_port as v25,
    )
    from tests import (
        test_ovis2_6_moe_local_port as v26,
    )
    from tests import (
        test_ovis_local_port as legacy,
    )

    if family.startswith("ovis1"):
        model = legacy.tiny_model()
        if family == "ovis1_truncated":
            model.config.multimodal_max_length = 4
        ids, pixels = legacy.inputs_for(model)
        data = {"input_ids": ids, "pixel_values": pixels}
    elif family == "ovis2_5":
        model = v25._model()
        data = v25._inputs()
    else:
        definition, config_class = v26.CASES[family == "ovis2_6_next"]
        model = v26.build(definition, config_class)
        data = v26.media_inputs()
    with eager_torch_ssm_kernels():
        expected = model.generate(**data, max_new_tokens=3, do_sample=False, eos_token_id=None)[0, -3:].tolist()
        dispatch = _engine(model)
        dispatch.submit("image", data["input_ids"][0], processor_inputs=data, max_new_tokens=3)
        assert [dispatch.step()[0][1] for _ in expected] == expected


@pytest.mark.parametrize("family", ["llava_qwen2", "minicpmv", "internvl_chat"])
@torch.inference_mode()
def test_vision_preparation_delegates_once_to_decoder(family):
    torch.manual_seed(43)
    if family == "llava_qwen2":
        from tests.test_llava_qwen2_local_port import _image, _model

        model = _model()
        ids = torch.tensor([[1, -200, 4, 5]])
        inputs = {"images": _image(model)}
    elif family == "minicpmv":
        from tests.test_minicpmv_local_port import MiniCPMV, media_fixture, processor_fixture, tiny_config

        model = MiniCPMV(tiny_config(attn_implementation="eager")).eval()
        inputs = media_fixture(processor_fixture(model.config))
        ids = inputs.pop("input_ids")
    else:
        from tests.test_internvl_chat_local_port import InternVLChatModel, tiny_config

        model = InternVLChatModel(tiny_config()).eval()
        model.img_context_token_id = 3
        ids = torch.tensor([[7, 3, 3, 3, 3, 8]])
        inputs = {"pixel_values": torch.randn(1, 3, 8, 8)}
    expected = model.generate(input_ids=ids, **inputs, max_new_tokens=3, do_sample=False, eos_token_id=None)[0, -3:]
    if family == "internvl_chat":
        model.img_context_token_id = None
        inputs["img_context_token_id"] = torch.tensor(3)
    dispatch = _engine(model)
    dispatch.submit("image", ids[0], processor_inputs=inputs, max_new_tokens=3)
    assert [dispatch.step()[0][1] for _ in range(3)] == expected.tolist()
    if family == "internvl_chat":
        assert model.img_context_token_id is None


@pytest.mark.parametrize("kind", ["image", "video"])
@torch.inference_mode()
def test_qwen_drive_delegates_visual_positions_and_hybrid_cache(kind):
    from eager_ssm_kernels import eager_torch_ssm_kernels

    from tests.test_qwen_drive_local_port import QwenDriveForConditionalGeneration, media_inputs, tiny_config

    torch.manual_seed(177)
    model = QwenDriveForConditionalGeneration.build(tiny_config(), attn_implementation="eager").eval()
    inputs = media_inputs(kind)
    with eager_torch_ssm_kernels():
        expected = model.generate(**inputs, max_new_tokens=3, do_sample=False, eos_token_id=None)[0, -3:]
        dispatch = _engine(model)
        dispatch.submit("drive", inputs["input_ids"][0], max_new_tokens=3, processor_inputs=inputs)
        assert [dispatch.step()[0][1] for _ in range(3)] == expected.tolist()
