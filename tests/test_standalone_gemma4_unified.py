# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0
"""Gemma 4 Unified processor-generated waveform and media patch inference."""

import subprocess
import sys
from pathlib import Path

import pytest
import torch

from gptqmodel_torch import BatchingConfig, KVCacheConfig, RadixConfig


def _media_tokenizer():
    from tokenizers import Tokenizer, models, pre_tokenizers
    from transformers import PreTrainedTokenizerFast

    names = [
        "<pad>",
        "<unk>",
        "<bos>",
        "<image>",
        "<|video|>",
        "<audio>",
        "<boi>",
        "<eoi>",
        "<boa>",
        "<eoa>",
        "read",
        "here",
        "hello",
        "world",
    ]
    vocab = {name: i for i, name in enumerate(names)}
    vocab.update({str(i): i for i in range(len(vocab), 96)})
    tok = Tokenizer(models.WordLevel(vocab, unk_token="<unk>"))
    tok.pre_tokenizer = pre_tokenizers.Whitespace()
    return PreTrainedTokenizerFast(
        tokenizer_object=tok,
        pad_token="<pad>",
        unk_token="<unk>",
        bos_token="<bos>",
        extra_special_tokens={
            name + "_token": "<" + name + ">" for name in ("image", "audio", "boi", "eoi", "boa", "eoa")
        },
    )


def _source(root, regular=False):
    import numpy as np
    import transformers
    from safetensors.torch import save_file

    prefix = "Gemma4" if regular else "Gemma4Unified"

    def component(name):
        return getattr(transformers, prefix + name)

    text = {
        "vocab_size": 96,
        "hidden_size": 64,
        "intermediate_size": 96,
        "num_hidden_layers": 4,
        "num_attention_heads": 4,
        "num_key_value_heads": 2,
        "head_dim": 16,
        "global_head_dim": 32,
        "num_kv_shared_layers": 2,
        "layer_types": ["sliding_attention", "full_attention"] * 2,
        "sliding_window": 7,
        "use_bidirectional_attention": "vision",
        "bos_token_id": 2,
        "eos_token_id": None,
        "tie_word_embeddings": False,
    }
    if regular:
        text.update(hidden_size_per_layer_input=32, vocab_size_per_layer_input=96)
    config = component("Config")(
        text_config=text,
        vision_config={
            "patch_size": 2,
            "pooling_kernel_size": 2,
            **(
                {
                    "hidden_size": 32,
                    "intermediate_size": 64,
                    "num_hidden_layers": 2,
                    "num_attention_heads": 4,
                    "num_key_value_heads": 4,
                    "head_dim": 8,
                    "position_embedding_size": 96,
                    "standardize": True,
                }
                if regular
                else {
                    "mm_posemb_size": 64,
                    "mm_embed_dim": 32,
                    "output_proj_dims": 32,
                }
            ),
        },
        audio_config=(
            {
                "hidden_size": 32,
                "num_hidden_layers": 2,
                "num_attention_heads": 4,
                "subsampling_conv_channels": [16, 8],
                "output_proj_dims": 32,
                "gradient_clipping": 10000.0,
                "attention_invalid_logits_value": -10000.0,
            }
            if regular
            else {"audio_embed_dim": 16}
        ),
        image_token_id=3,
        video_token_id=4,
        audio_token_id=5,
        boi_token_id=6,
        eoi_token_id=7,
        boa_token_id=8,
        eoa_token_index=9,
        tie_word_embeddings=False,
    )
    torch.manual_seed(682)
    model = component("ForConditionalGeneration")(config).half().eval()
    model.save_pretrained(root / "source", max_shard_size="128KB")
    tokenizer = _media_tokenizer()
    opts = {"patch_size": 2, "pooling_kernel_size": 2, "max_soft_tokens": 70}
    processor = component("Processor")(
        feature_extractor=component("AudioFeatureExtractor")(
            feature_size=16, **({} if regular else {"audio_samples_per_token": 16})
        ),
        image_processor=component("ImageProcessor")(**opts),
        video_processor=component("VideoProcessor")(**opts),
        tokenizer=tokenizer,
        image_seq_length=70,
    )
    processor.save_pretrained(root / "source")
    prompts = [
        processor(
            text=["read <image> here"],
            images=[torch.randint(0, 256, (3, 8, 16), dtype=torch.uint8)],
            return_tensors="pt",
        ),
        processor(
            text=["read <audio> here"],
            audio=[np.sin(np.arange(1600 if regular else 128, dtype=np.float32) * 0.18)],
            sampling_rate=16000,
            return_tensors="pt",
        ),
        processor(
            text=["read <|video|> here"],
            videos=[torch.randint(0, 256, (2, 3, 8, 8), dtype=torch.uint8)],
            do_sample_frames=False,
            video_metadata=[{"fps": 2, "total_num_frames": 2, "frames_indices": [0, 1]}],
            return_tensors="pt",
        ),
    ]
    for i, p in enumerate(prompts):
        values = {k: v.contiguous() for k, v in p.items() if torch.is_tensor(v)}
        with torch.inference_mode():
            baseline = model(
                **{k: v.half() if v.is_floating_point() else v for k, v in values.items()}, use_cache=False
            ).logits.float()
        save_file(values, root / f"prompt{i}.safetensors")
        save_file({"logits": baseline}, root / f"dense{i}.safetensors")


@torch.inference_mode()
def _worker(mode, root, device):
    from safetensors.torch import load_file, save_file

    torch.set_num_threads(1)
    if mode == "standalone":
        from tests.test_standalone_llama import _block_model_dependencies

        _block_model_dependencies()
        from gptqmodel_torch import load_checkpoint
        from gptqmodel_torch.checkpoint import quantize_checkpoint

        quantize_checkpoint(root / "source", root / "packed", group_size=32)
        model = load_checkpoint(root / "packed", dtype=torch.float16, device=device)
    else:
        from gptqmodel import BACKEND, DtypeConfig, EagerAttn, GPTQModel, PlacementConfig

        model = GPTQModel.load(
            str(root / "packed"),
            backend=BACKEND.TORCH,
            attn=EagerAttn(),
            placement=PlacementConfig(device=device),
            dtypes=DtypeConfig(compute=torch.float16),
        ).model.eval()
    prompts = []
    results = {}
    for i in range(3):
        p = load_file(root / f"prompt{i}.safetensors", device=device)
        p = {k: v.half() if v.is_floating_point() else v for k, v in p.items()}
        prompts.append(p)
        out = model(**p, use_cache=True)
        results[f"prefill{i}"] = out.logits.float()
        ids = torch.tensor([[10]], device=device)
        results[f"decode{i}"] = model(input_ids=ids, cache=out.cache, use_cache=True).logits.float()
    if mode == "standalone":
        engine = model.continuous_dispatch(kv=KVCacheConfig(backend="paged", tokens_per_page=3, attn="gather", radix=RadixConfig()), batching=BatchingConfig(max_batch_size=2))
        events = {i: [] for i in range(3)}
        for i, p in enumerate(prompts):
            engine.submit(i, p["input_ids"][0].tolist(), processor_inputs=p, max_new_tokens=3)
            for rid, t, _ in engine.step():
                events[rid].append(t)
        while len(events[2]) < 3:
            for rid, t, _ in engine.step():
                events[rid].append(t)
        results["tokens"] = torch.tensor(list(events.values()))
    else:
        results["tokens"] = torch.cat(
            [model.generate(**p, max_new_tokens=3, do_sample=False, eos_token_id=None)[:, -3:] for p in prompts]
        )
    save_file({k: v.cpu().contiguous() for k, v in results.items()}, root / f"{mode}.safetensors")


@pytest.mark.parametrize(
    "device",
    ["cpu", pytest.param("cuda:0", marks=pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA"))],
)
@pytest.mark.parametrize("regular", [False, True], ids=["unified", "regular"])
def test_media_packed_runtime(tmp_path, device, regular):
    from safetensors.torch import load_file

    _source(tmp_path, regular)
    for mode in ("standalone", "reference"):
        subprocess.run(
            [sys.executable, "-m", "tests.test_standalone_gemma4_unified", mode, str(tmp_path), device],
            check=True,
            timeout=180,
        )
    got, want = (load_file(tmp_path / f"{mode}.safetensors") for mode in ("standalone", "reference"))
    for k in got:
        torch.testing.assert_close(
            got[k], want[k], atol=0 if k == "tokens" else 0.0025, rtol=0 if k == "tokens" else 0.004
        )
    for i in range(3):
        dense = load_file(tmp_path / f"dense{i}.safetensors")["logits"]
        errors = [(source[f"prefill{i}"] - dense).square().mean().sqrt() for source in (got, want)]
        torch.testing.assert_close(*errors, atol=0.00025, rtol=0.004)
    if device == "cpu":
        _compare_float32_oracle(tmp_path, regular)


@torch.inference_mode()
def _compare_float32_oracle(root, regular):
    from safetensors.torch import load_file
    from transformers import Gemma4ForConditionalGeneration, Gemma4UnifiedForConditionalGeneration

    from gptqmodel_torch import load_checkpoint
    from tests.test_standalone_gemma4 import load_packed_projections_into_reference

    packed = load_checkpoint(root / "packed", dtype=torch.float32)
    cls = Gemma4ForConditionalGeneration if regular else Gemma4UnifiedForConditionalGeneration
    reference = cls.from_pretrained(root / "source", dtype=torch.float32, attn_implementation="eager").eval()
    load_packed_projections_into_reference(reference, packed)
    for i in range(3):
        prompt = load_file(root / f"prompt{i}.safetensors")
        expected = reference(**prompt, use_cache=False).logits
        torch.testing.assert_close(packed(**prompt).logits, expected, atol=6e-6, rtol=3e-5)


@pytest.mark.skipif(torch.cuda.device_count() < 2, reason="requires two accelerator devices")
@torch.inference_mode()
def test_unified_media_projection_follows_vision_placement(tmp_path):
    from safetensors.torch import load_file

    from gptqmodel import BACKEND, DtypeConfig, EagerAttn, GPTQModel, PlacementConfig
    from gptqmodel_torch.checkpoint import quantize_checkpoint

    _source(tmp_path)
    packed = tmp_path / "packed"
    quantize_checkpoint(tmp_path / "source", packed, group_size=32)
    options = {'backend': BACKEND.TORCH, 'attn': EagerAttn(), 'dtypes': DtypeConfig(compute=torch.float16)}
    resident = GPTQModel.load(str(packed), placement=PlacementConfig(device="cuda:0"), **options).model.eval()
    placed = GPTQModel.load(
        str(packed),
        placement=PlacementConfig(plan={"": "cuda:0", "model.embed_vision": "cuda:1", "model.embed_audio": "cuda:1"}),
        **options,
    ).model.eval()
    projection = placed.model.embed_vision.multimodal_embedder.embedding_projection
    assert projection.weight.device == torch.device("cuda:1")

    # Supply the processor's FP32 media tensors with an FP16 checkpoint.
    # Each comparison covers media prefill followed by a cached text decode.
    for index in range(3):
        prompt = load_file(tmp_path / f"prompt{index}.safetensors", device="cuda:0")
        expected = resident(**prompt, use_cache=True)
        actual = placed(**prompt, use_cache=True)
        torch.testing.assert_close(actual.logits, expected.logits)
        next_id = torch.tensor([[10]], device="cuda:0")
        torch.testing.assert_close(
            placed(input_ids=next_id, cache=actual.cache, use_cache=True).logits,
            resident(input_ids=next_id, cache=expected.cache, use_cache=True).logits,
        )


@pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16])
@torch.inference_mode()
def test_unified_padded_vision_projection_matches_reference(dtype):
    from transformers import Gemma4UnifiedTextConfig, Gemma4UnifiedVisionConfig
    from transformers.models.gemma4_unified.modeling_gemma4_unified import (
        Gemma4UnifiedVisionEmbedder as ReferenceVisionEmbedder,
    )

    from gptqmodel.models.ports.native.gemma4_unified.configuration_gemma4_unified import (
        Gemma4UnifiedVisionConfig as LocalVisionConfig,
    )
    from gptqmodel_torch.gemma4_media import Gemma4UnifiedVisionEmbedder

    options = {
        "patch_size": 2, "pooling_kernel_size": 2,
        "mm_posemb_size": 12, "mm_embed_dim": 16, "output_proj_dims": 16,
    }
    config = LocalVisionConfig(**options)
    torch.manual_seed(178)
    reference = ReferenceVisionEmbedder(Gemma4UnifiedVisionConfig(**options), Gemma4UnifiedTextConfig(hidden_size=24))
    reference.pos_embedding.normal_(std=0.1)
    reference = reference.to(dtype=dtype).eval()
    embedder = Gemma4UnifiedVisionEmbedder(config.patch_embedding, 2, 2, 24, config.rms_norm_eps).to(dtype).eval()
    embedder.load_state_dict(reference.state_dict(), strict=True)
    pixels = torch.randn(3, 4, 48)
    positions = torch.tensor([
        [[1, 2], [-1, -1], [2, 3], [3, 4]],
        [[1, 3], [-1, -1], [-1, -1], [-1, -1]],
        [[-1, -1], [-1, -1], [-1, -1], [-1, -1]],
    ])
    features, projected = embedder(pixels, positions)
    expected = reference(pixels, positions, return_dict=True)
    torch.testing.assert_close(features, expected.last_hidden_state, atol=0, rtol=0)
    torch.testing.assert_close(projected, expected.pooler_output[(positions != -1).all(-1)], atol=0, rtol=0)
    assert projected.dtype == dtype


if __name__ == "__main__":
    _worker(sys.argv[1], Path(sys.argv[2]), sys.argv[3])


@pytest.mark.parametrize("regular", [False, True], ids=["unified", "regular"])
@torch.inference_mode()
def test_text_dispatch_remaps_generated_media_token(tmp_path, regular):
    import json

    import transformers
    from safetensors.torch import save_file

    from gptqmodel_torch import load_checkpoint
    from gptqmodel_torch.checkpoint import quantize_checkpoint

    prefix = "Gemma4" if regular else "Gemma4Unified"
    config_cls = getattr(transformers, prefix + "Config")
    model_cls = getattr(transformers, prefix + "ForConditionalGeneration")
    text = {
        "hidden_size": 32, "intermediate_size": 64, "vocab_size": 64, "num_hidden_layers": 1,
        "num_attention_heads": 4, "num_key_value_heads": 2, "head_dim": 8, "global_head_dim": 16,
        "layer_types": ["full_attention"], "hidden_size_per_layer_input": 0, "pad_token_id": 12,
    }
    config = config_cls(text_config=text, image_token_id=3, video_token_id=4, audio_token_id=5, tie_word_embeddings=False)
    torch.manual_seed(265)
    source = tmp_path / "source"
    source.mkdir()
    reference = model_cls(config).eval()
    payload = config.to_dict() | {"architectures": [model_cls.__name__]}
    (source / "config.json").write_text(json.dumps(payload), encoding="utf-8")
    save_file({key: value.contiguous() for key, value in reference.state_dict().items()}, source / "model.safetensors")
    packed = tmp_path / "packed"
    quantize_checkpoint(source, packed, group_size=16)
    model = load_checkpoint(packed)
    prompt = torch.tensor([[2, 7, 9]])
    media = torch.tensor([[config.image_token_id]])
    pad = torch.tensor([[text["pad_token_id"]]])

    def next_logits(tokens, forward):
        prefix_cache = model(input_ids=prompt, use_cache=True).cache
        return forward(input_ids=tokens, cache=prefix_cache, use_cache=True).logits[:, -1]

    expected = next_logits(pad, model)
    assert not torch.allclose(next_logits(media, model._text_forward), expected)

    dispatch = model.continuous_dispatch(kv=KVCacheConfig(backend="paged", tokens_per_page=2, attn="gather", radix=RadixConfig()))
    dispatch.submit("text", prompt[0].tolist(), max_new_tokens=2)
    observed = []
    choose = dispatch._text_choices

    def emit_media_once(logits):
        observed.append(logits.clone())
        return [config.image_token_id] if len(observed) == prompt.size(1) else choose(logits)

    dispatch._text_choices = emit_media_once
    events = []
    for _ in range(prompt.size(1) + 1):
        events.extend(dispatch.step())
    torch.testing.assert_close(observed[-1], expected, rtol=4e-5, atol=1e-5)
    torch.testing.assert_close(next_logits(media, model), expected)
    assert [token for _, token, _ in events] == [config.image_token_id, expected.argmax(-1).item()]


def test_audio_window_checkpoint_round_trip(tmp_path):
    from gptqmodel.models.ports.native.gemma4.configuration_gemma4 import Gemma4AudioConfig
    from gptqmodel_torch.dimensions import checkpoint_dimensions, model_dimensions

    window = Gemma4AudioConfig.AudioWindowConfig(chunk_size=6, context_left=4, context_right=2)
    typed = Gemma4AudioConfig(attention_window=window)
    typed.save(tmp_path)
    assert Gemma4AudioConfig.load(tmp_path).attention_window == window
    for audio in (window.to_checkpoint(), {"attention_window": window}):
        source = {"model_type": "gemma4", "audio_config": audio}
        normalized = model_dimensions(source)
        assert normalized["audio_config"]["attention_window"] == window
        assert checkpoint_dimensions(normalized, source=source)["audio_config"] == window.to_checkpoint()



def test_patch_embedding_config_round_trip(tmp_path):
    from gptqmodel.models.ports.native.gemma4_unified.configuration_gemma4_unified import Gemma4UnifiedVisionConfig
    from gptqmodel_torch.dimensions import checkpoint_dimensions, model_dimensions

    group = Gemma4UnifiedVisionConfig.PatchEmbeddingConfig(embedding_dim=1920, positions=560)
    typed = Gemma4UnifiedVisionConfig(patch_embedding=group)
    typed.save(tmp_path)
    assert Gemma4UnifiedVisionConfig.load(tmp_path).patch_embedding == group
    for vision in (group.to_checkpoint(), {"patch_embedding": group}):
        source = {"model_type": "gemma4_unified", "vision_config": vision}
        runtime = model_dimensions(source)
        assert runtime["vision_config"]["patch_embedding"] == group
        assert checkpoint_dimensions(runtime, source=source)["vision_config"] == group.to_checkpoint()
