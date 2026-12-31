# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0

import json

import pytest
import torch
from datashoal import SafeTensors

from gptqmodel_torch import BatchingConfig, KVCacheConfig, RadixConfig, load_checkpoint
from gptqmodel_torch.checkpoint import checkpoint_tensors, quantize_checkpoint, runtime_checkpoint_key_map
from tests.test_minicpm_o_local_port import MiniCPMO, MiniCPMOConfig, tiny_config
from tests.test_standalone_beam import unpack_weights


def _source(path, version):
    settings = tiny_config(version=version).to_dict()
    settings.update(hidden_size=128, intermediate_size=192, head_dim=32, max_position_embeddings=512,
                    audio_chunk_length=0.12, scale_emb=1.25 if version == "4.5" else 1.0)
    config = MiniCPMOConfig(**settings)
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(6517)
        model = MiniCPMO.build(config, attn_implementation="eager").eval()
        torch.nn.init.normal_(model.resampler.query, std=0.1)
    path.mkdir()
    (path / "config.json").write_text(json.dumps(config.to_dict() | {"architectures": ["MiniCPMO"]}))
    tensors = {name: value.contiguous() for name, value in model.state_dict().items()}
    tensors["tts.unused.weight"] = torch.arange(8)
    SafeTensors.save(path / "model.safetensors", tensors)
    return model, tensors


def _rows(version, device):
    pool = 5 if version == "4.5" else 2
    generator = torch.Generator().manual_seed(537)
    patches = [torch.randn(3, 2, width * 2, generator=generator) for width in (4, 6)]
    audio = torch.randn(2, 8, 81, generator=generator)
    audio[1, :, 37:] = 0
    lengths = [81, 37]
    sizes = [(frames + 1) // 2 // pool for frames in lengths]

    def prompt(tiles=(), recordings=(), *, alternate=False):
        size = 2
        image_bounds, audio_bounds = [], []
        for _ in tiles:
            image_bounds.append([size, size + 4])
            size += 5
        for record in recordings:
            audio_bounds.append([size, size + sizes[record]])
            size += sizes[record] + 1
        ids = torch.arange(1, size + 3)[None].to(device)
        return {
            "input_ids": ids, "attention_mask": torch.ones_like(ids),
            "pixel_values": [[(patches[index].neg() if alternate else patches[index]).to(device) for index in tiles]],
            "tgt_sizes": [torch.tensor([(2, 2 + index) for index in tiles], device=device)],
            "image_sizes": [[(4, 4 + index * 2) for index in tiles]],
            "image_bound": [torch.tensor(image_bounds, device=device)],
            "audio_features": audio[list(recordings)].to(device) if recordings else [],
            "audio_feature_lens": [torch.tensor([lengths[index] for index in recordings], device=device)],
            "audio_bounds": [torch.tensor(audio_bounds, device=device)],
            "spk_bounds": [[]],
        }

    rows = {"text": prompt(), "image": prompt((0,)), "contrast": prompt((0,), alternate=True),
            "video": prompt((0, 1)), "audio": prompt(recordings=(0, 1)), "mixed": prompt((1,), (0, 1))}
    if version == "4.5":
        # The processor can divide one recording's slots across multiple prompt spans.
        bounds = rows["audio"]["audio_bounds"][0].tolist()
        start, stop = bounds[0]
        bounds = [[start, start + 3], [start + 3, stop], *bounds[1:]]
        rows["audio-regrouped"] = rows["audio"] | {"audio_bounds": [torch.tensor(bounds, device=device)]}
    return rows


def _activation_groups(model, rows):
    observed = []
    projection = model.llm.model.layers[0].self_attn.q
    with projection.register_forward_pre_hook(lambda _, args: observed.append(args[0].flatten(0, 1))):
        for row in rows:
            model(data=row, use_cache=False)
    order = torch.cat(observed).float().square().sum(0).argsort(descending=True, stable=True)
    groups = torch.empty_like(order, dtype=torch.int32)
    groups[order] = torch.arange(order.numel(), dtype=torch.int32) // 16
    return groups


@pytest.mark.parametrize(("version", "format"), [
    ("2.6", "gemm"), ("2.6", "gptq"), ("4.5", "gptq_v2"), ("2.6", "calibrated"), ("4.5", "calibrated"),
])
@pytest.mark.parametrize("device", ["cpu", pytest.param("cuda", marks=pytest.mark.skipif(
    not torch.cuda.is_available(), reason="requires CUDA",
))])
@torch.inference_mode()
def test_minicpmo_prepared_media_quantizes_and_dispatches(tmp_path, version, format, device):
    source = tmp_path / "source"
    reference, source_tensors = _source(source, version)
    rows = _rows(version, "cpu")
    calibrated = format == "calibrated"
    checkpoint_format = "gptq_v2" if calibrated else format
    calibration = [rows[name] for name in ("text", "image", "audio", "mixed")] if calibrated else None
    packed = quantize_checkpoint(
        source, tmp_path / "packed", checkpoint_format=checkpoint_format, group_size=16,
        calibration_data=calibration, desc_act=calibrated,
    )
    stored = dict(checkpoint_tensors(packed))
    model = load_checkpoint(packed, device=device, dtype=torch.float32)
    key_map = runtime_checkpoint_key_map(model, source_tensors)
    inverse_map = {runtime: released for released, runtime in key_map.items()}
    runtime_state = {key_map[name]: tensor for name, tensor in source_tensors.items()}
    if calibrated and device == "cpu":
        expected_groups = _activation_groups(reference, calibration)
        text_groups = _activation_groups(reference, [rows["text"]])
        assert not torch.equal(expected_groups, text_groups)
        q_runtime = next(iter(runtime_checkpoint_key_map(model, ["llm.model.layers.0.self_attn.q_proj"]).values()))
        assert stored[q_runtime + ".g_idx"].equal(expected_groups)
    assert {key for key in stored if key.endswith(".qweight")} == {
        name.removesuffix(".weight") + ".qweight" for name, tensor in runtime_state.items()
        if name.startswith("llm.model.layers.") and name.endswith(".weight") and tensor.ndim == 2
    }
    for name, tensor in source_tensors.items():
        if not name.startswith("llm."):
            packed_key = name if name in stored else key_map.get(name)
            if packed_key is not None:
                assert stored[packed_key].equal(tensor)
    restored = {
        inverse_map.get(key, key): value
        for key, value in unpack_weights(
            {key: value for key, value in stored.items() if not key.startswith("tts.")},
            checkpoint_format, 16, torch.float32,
        ).items()
    }
    reference.load_state_dict(restored)
    reference.to(device)
    rows = _rows(version, device)
    tokens, prefills = {}, {}
    for label, row in rows.items():
        expected = reference(data=row, use_cache=True)
        found = model(**row, use_cache=True)
        torch.testing.assert_close(found.logits, expected.logits, atol=3e-5, rtol=3e-4)
        prefills[label] = found.logits
        chosen = found.logits[:, -1:].argmax(-1)
        assert chosen.equal(expected.logits[:, -1:].argmax(-1))
        cached = model(chosen, cache=found.cache, use_cache=True)
        other = reference(input_ids=chosen, cache=expected.cache, use_cache=True)
        torch.testing.assert_close(cached.logits, other.logits, atol=3e-5, rtol=3e-4)
        next_id = cached.logits[:, -1:].argmax(-1)
        assert next_id.equal(other.logits[:, -1:].argmax(-1))
        tokens[label] = [chosen.item(), next_id.item()]
    assert (prefills["image"] - prefills["contrast"]).abs().max() > 1e-4
    queue = model.continuous_dispatch(kv=KVCacheConfig(backend="paged", tokens_per_page=4, attn="gather", radix=RadixConfig()), batching=BatchingConfig(max_batch_size=len(rows)))
    decoded = {label: [] for label in tokens}
    for label, row in rows.items():
        queue.submit(label, row["input_ids"][0].tolist(), max_new_tokens=2,
                     processor_inputs=None if label == "text" else row)
    for _ in range(48):
        for label, token, _ in queue.step():
            decoded[label].append(token)
        if decoded == tokens:
            break
    assert decoded == tokens


@torch.inference_mode()
def test_minicpmo_acoustic_encoder_accepts_base_forward_signature():
    from gptqmodel_torch.minicpmo import _AcousticEncoder

    encoder = _AcousticEncoder({
        "d_model": 16, "encoder_ffn_dim": 32, "encoder_attention_heads": 2,
        "encoder_layers": 1, "max_source_positions": 16, "num_mel_bins": 8,
        "activation_function": "gelu",
    }).eval()
    features = torch.randn(2, 8, 17)
    lengths = torch.full((2,), 17)
    torch.testing.assert_close(encoder(input_features=features), encoder(features, lengths))
    torch.testing.assert_close(encoder(features, chunk_frames=4), encoder(features, lengths, 4))
