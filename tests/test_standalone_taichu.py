# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0

import json

import pytest
import torch
from eager_ssm_kernels import eager_torch_ssm_kernels

from gptqmodel import SaveConfig, ShardConfig
from gptqmodel_torch import BatchingConfig, KVCacheConfig, RadixConfig
from tests.port_assets import read_port_json
from tests.test_standalone_beam import unpack_weights
from tests.test_zdtaichu5_local_port import FIXTURES, tiny_config


def _prepared_media(side, tile, image=60, video=61):
    count = side**2
    ids = torch.tensor([[4, *([image] * (3 * count)), 5, *([video] * count), 6, *([video] * count), 7]])
    kwargs = {
        "pixel_values": torch.linspace(-1, 1, 3 * 3 * tile**2).reshape(3, 3, tile, tile),
        "pixel_values_videos": torch.linspace(1, -1, 2 * 3 * tile**2).reshape(2, 3, tile, tile),
        "image_grid_thw": torch.tensor([[1, 2, 1]]),
        "video_grid_thw": torch.tensor([[2, 1, 1]]),
        "mm_token_type_ids": (ids == image).long() + 2 * (ids == video).long(),
    }
    return ids, kwargs


def test_taichu_released_checkpoint_inventory():
    import hashlib

    from gptqmodel_torch.checkpoint import _source_shapes
    from gptqmodel_torch.llama import decoder_class

    config = read_port_json(FIXTURES / "config.json")
    config["quantization_config"] = {"bits": 4, "group_size": 128, "quant_method": "gptq", "checkpoint_format": "gptq_v2"}
    with torch.device("meta"):
        model = decoder_class(config)(config)
    shapes, projections = _source_shapes(model)
    released = {model.checkpoint_export_key(key): shape for key, shape in shapes.items()}
    digest = hashlib.sha256(json.dumps(released, separators=(",", ":"), sort_keys=True).encode()).hexdigest()
    assert digest == "93d113308d239ad0256fc265639a217aaf1f3116d26f102bc23ddd123662e046"
    assert len(released) == 820 and len(projections) == 200


@pytest.mark.parametrize("mode,ps", [("gemm", "v2"), ("gptq_v2", "v1"), ("calibrated", "v2")])
@pytest.mark.parametrize("device", ["cpu", pytest.param("cuda", marks=pytest.mark.skipif(
    not torch.cuda.is_available(), reason="requires CUDA",
))])
@torch.inference_mode()
def test_taichu_packed_layout_and_media_dispatch(tmp_path, mode, ps, device):
    from gptqmodel.models.ports.zdtaichu5.modeling import ZDTaichu5_0_ForConditionalGeneration
    from gptqmodel_torch import load_checkpoint
    from gptqmodel_torch.checkpoint import checkpoint_tensors, quantize_checkpoint

    torch.manual_seed(81)
    ref = ZDTaichu5_0_ForConditionalGeneration(tiny_config(ps_version=ps)).eval()
    source = tmp_path / "dense"
    ref.save(source, config=SaveConfig(shard=ShardConfig(layout="flat", max_shard_size="64KB")))
    ids, media = _prepared_media(2, 16)
    fmt = "gptq_v2" if mode == "calibrated" else mode
    calibration = [[3, 7, 8, 4], {"input_ids": ids, **media}] if mode == "calibrated" else None
    packed = quantize_checkpoint(source, tmp_path / "packed", group_size=16, checkpoint_format=fmt,
                                 calibration_data=calibration)
    tensors = dict(checkpoint_tensors(packed))
    assert "language_model.model.layers.0.linear_attn.in_proj_qkv.qweight" in tensors
    ref.load_state_dict(unpack_weights(tensors, fmt, 16, torch.float32))
    ref.to(device)
    run = load_checkpoint(packed, device=device)
    ids = ids.to(device)
    media = {key: val.to(device) for key, val in media.items()}
    alternate = {**media, "pixel_values": media["pixel_values"].flip(0) * -0.5}
    reference_tokens = []
    with eager_torch_ssm_kernels():
        for options in (media, alternate):
            actual = run(ids, **options, use_cache=True)
            want = ref(ids, **options, use_cache=True)
            torch.testing.assert_close(actual.logits, want.logits, atol=5e-5, rtol=3e-4)
            positions, delta = run._positions(ids, options["mm_token_type_ids"], None, options["image_grid_thw"],
                                             options["video_grid_thw"], None)
            target, target_delta = ref.get_rope_index(ids, options["mm_token_type_ids"],
                                                      options["image_grid_thw"], options["video_grid_thw"])
            assert torch.equal(positions, target) and torch.equal(delta, target_delta)
            tokens = []
            for _ in range(3):
                token = want.logits[:, -1].argmax(-1).unsqueeze(1)
                tokens.append(int(token))
                actual = run(token, cache=actual.cache, use_cache=True)
                want = ref(token, cache=want.cache, use_cache=True)
                torch.testing.assert_close(actual.logits, want.logits, atol=5e-5, rtol=3e-4)
            reference_tokens.append(tokens)
    dispatch = run.continuous_dispatch(kv=KVCacheConfig(backend="paged", tokens_per_page=3, attn="gather", radix=RadixConfig()), batching=BatchingConfig(max_batch_size=2))
    for key, options in enumerate((media, alternate)):
        dispatch.submit(key, ids[0].tolist(), processor_inputs=options, max_new_tokens=3)
    got = {0: [], 1: []}
    for _ in range(9):
        for label, token, _ in dispatch.step():
            got[label].append(token)
    assert list(got.values()) == reference_tokens

    if mode == "gptq_v2":
        padded = torch.nn.functional.pad(ids, (3, 0))
        keep = torch.nn.functional.pad(torch.ones_like(ids), (3, 0))
        options = {**media, "mm_token_type_ids": torch.nn.functional.pad(media["mm_token_type_ids"], (3, 0))}
        token = torch.tensor([[8]], device=device)
        with eager_torch_ssm_kernels():
            target = ref(padded, **options, attention_mask=keep, use_cache=True)
            result = run(padded, **options, attention_mask=keep, use_cache=True)
            for width in (1, 2):
                continued = torch.nn.functional.pad(keep, (0, width), value=1)
                target = ref(token, attention_mask=continued, cache=target.cache, use_cache=True)
                result = run(token, attention_mask=continued, cache=result.cache, use_cache=True)
                torch.testing.assert_close(result.logits, target.logits, atol=5e-5, rtol=3e-4)
