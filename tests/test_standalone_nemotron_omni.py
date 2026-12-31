# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0

import json

import pytest
import torch
from datashoal import SafeTensors
from eager_ssm_kernels import eager_torch_ssm_kernels

from gptqmodel_torch import BatchingConfig, KVCacheConfig, RadixConfig, load_checkpoint
from gptqmodel_torch.checkpoint import checkpoint_tensors, quantize_checkpoint
from tests.test_nemotron_omni_local_port import legacy_state, tiny_config, tiny_model
from tests.test_standalone_beam import unpack_weights


def _samples(device):
    generator = torch.Generator().manual_seed(14927)
    patches = torch.randn(40, 12, generator=generator).to(device)
    video = torch.randn(7, 3, 8, 12, generator=generator).to(device)
    other_video = torch.randn(3, 3, 16, 12, generator=generator).to(device)
    return {
        "text": {"input_ids": torch.tensor([[1, 7, 21, 31, 32, 11, 9, 6, 3]], device=device)},
        "image": {
            "input_ids": torch.tensor([[1, *([18] * 10), 2, 7, 5]], device=device),
            "pixel_values": patches,
            "image_grid_hw": torch.tensor([[4, 4], [4, 6]], device=device),
        },
        "video": {
            "input_ids": torch.tensor([[1, *([18] * 24), 4, 7, 5]], device=device),
            "pixel_values_videos": video,
        },
        "other-video": {
            "input_ids": torch.tensor([[1, *([18] * 24), 4, 7, 5]], device=device),
            "pixel_values_videos": other_video,
        },
    }


def _pack_omni(tmp_path, reference, weights, checkpoint_format, *, config_overrides=None):
    source = tmp_path / "source"
    source.mkdir()
    cfg = reference.config.to_dict() | {"architectures": ["NemotronH_Nano_Omni_Reasoning_V3"]}
    cfg.update(config_overrides or {})
    (source / "config.json").write_text(json.dumps(cfg))
    SafeTensors.save(source / "model.safetensors", weights)
    packed = quantize_checkpoint(source, tmp_path / "packed", checkpoint_format=checkpoint_format, group_size=16)
    stored = dict(checkpoint_tensors(packed))
    for name, value in weights.items():
        if not name.startswith("language_model."):
            assert stored[name].equal(value)
    dense = unpack_weights(stored, checkpoint_format, 16, torch.float32)
    native = reference.state_dict()
    for key, original in native.items():
        if not key.startswith("language_model."):
            continue
        name = key.replace("language_model.model.", "language_model.backbone.")
        if name in dense:
            native[key] = dense[name]
        else:
            bank, projection = name.rsplit(".", 1)
            native[key] = torch.stack([dense[f"{bank}.{i}.{projection}.weight"] for i in range(len(original))])
    reference.load_state_dict(native)
    return packed


@pytest.mark.parametrize(("checkpoint_format", "ps_version", "pruning"), [
    ("gemm", "v2", 0.7), ("gptq_v2", "v2", 0.7), ("gptq_v2", "v1", 0.0),
])
@pytest.mark.parametrize("device", ["cpu", pytest.param("cuda", marks=pytest.mark.skipif(
    not torch.cuda.is_available(), reason="requires CUDA",
))])
@torch.inference_mode()
@eager_torch_ssm_kernels()
def test_nemotron_omni_packed_image_video_and_private_dispatch(
    tmp_path, monkeypatch, checkpoint_format, ps_version, pruning, device,
):
    reference = tiny_model(audio=False, legacy_radio_layout=True, ps_version=ps_version, video_pruning_rate=pruning)
    router = reference.language_model.model.layers[-1].mixer.router
    router.e_score_correction_bias.copy_(torch.tensor([0.12, -0.3, 0.075, -0.06]))
    weights = legacy_state(reference)
    for key, shape in (
        ("vision_model.radio_model.input_conditioner.norm_mean", (3, 1, 1)),
        ("sound_encoder.encoder.feature_extractor.featurizer.window", (400,)),
        ("sound_projection.norm.weight", (16,)),
    ):
        weights[key] = torch.linspace(-0.1, 0.4, torch.Size(shape).numel()).reshape(shape)
    packed = _pack_omni(
        tmp_path, reference, weights, checkpoint_format,
        config_overrides={"sound_config": tiny_config().audio_config.to_dict()},
    )
    reference.to(device)
    model = load_checkpoint(packed, device=device, dtype=torch.float32)
    rows = _samples(device)
    wanted, logits, cached = {}, {}, {}
    for key, row in rows.items():
        expect = reference(**row, use_cache=True)
        found = model(**row, use_cache=True)
        torch.testing.assert_close(found.logits, expect.logits, atol=6e-5, rtol=3e-4)
        logits[key] = found.logits
        chosen = found.logits[:, -1:].argmax(-1)
        assert chosen.equal(expect.logits[:, -1:].argmax(-1))
        if "video" in key:
            retained_length = 11 if key == "video" else 16
            assert found.logits.size(1) == (retained_length if pruning else row["input_ids"].size(1))
        next_found = model(chosen, cache=found.cache, use_cache=True)
        next_expect = reference(chosen, cache=expect.cache, use_cache=True)
        torch.testing.assert_close(next_found.logits, next_expect.logits, atol=6e-5, rtol=3e-4)
        second = next_found.logits[:, -1:].argmax(-1)
        assert second.equal(next_expect.logits[:, -1:].argmax(-1))
        wanted[key] = [chosen.item(), second.item()]
        cached[key] = next_found.logits
    assert (logits["video"][:, -1] - logits["other-video"][:, -1]).abs().max() > 1e-5
    dispatch = model.continuous_dispatch(kv=KVCacheConfig(backend="paged", tokens_per_page=4, attn="gather", radix=RadixConfig()), batching=BatchingConfig(max_batch_size=4))
    got = {key: [] for key in wanted}
    for key, row in rows.items():
        dispatch.submit(key, row["input_ids"][0].tolist(), max_new_tokens=2,
                        processor_inputs=row if key != "text" else None)
    dispatch._admit()
    private = {id(request.context): key for key, request in dispatch._active.items() if key != "text"}
    forward = dispatch.conditional.forward_step
    paged = {key: [] for key in private.values()}

    def record_logits(**kwargs):
        result = forward(**kwargs)
        paged[private[id(kwargs["context"])]].append(result)
        return result

    monkeypatch.setattr(dispatch.conditional, "forward_step", record_logits)
    for _ in range(32):
        for key, token, _ in dispatch.step():
            got[key].append(token)
        if got == wanted:
            break
    assert got == wanted
    for key, values in paged.items():
        torch.testing.assert_close(values[0], logits[key][:, -1], atol=6e-5, rtol=3e-4)
        torch.testing.assert_close(values[1], cached[key][:, -1], atol=6e-5, rtol=3e-4)

    dispatch.submit("repeat-text", rows["text"]["input_ids"][0].tolist(), max_new_tokens=2)
    dispatch.submit("repeat-video", rows["video"]["input_ids"][0].tolist(), max_new_tokens=2,
                    processor_inputs=rows["video"])
    dispatch._admit()
    assert dispatch._active["repeat-text"].position > 0
    assert dispatch._active["repeat-video"].position == 0
    assert not dispatch._active["repeat-video"].pages
