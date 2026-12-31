# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0
"""Standalone image and video GIT packing, attention, and request isolation."""

import json
from collections import defaultdict

import pytest
import torch

from gptqmodel_torch import BatchingConfig, KVCacheConfig, RadixConfig
from tests.test_standalone_beam import unpack_weights
from tests.test_standalone_llama import _worker


@pytest.fixture(scope="module", params=("gemm", "gptq_v2"))
def git_checkpoint(request, tmp_path_factory):
    from safetensors.torch import save_file
    from transformers import GitConfig, GitForCausalLM

    from gptqmodel_torch.checkpoint import checkpoint_tensors

    source = tmp_path_factory.mktemp("git-source")
    config = GitConfig(
        vision_config={
            "hidden_size": 32, "num_attention_heads": 4, "num_hidden_layers": 1,
            "intermediate_size": 64, "image_size": 8, "patch_size": 4,
        },
        hidden_size=32, num_attention_heads=4, num_hidden_layers=2, intermediate_size=64,
        num_image_with_embedding=2, vocab_size=64, max_position_embeddings=24,
        bos_token_id=1, eos_token_id=2, attn_implementation="eager",
    )
    with torch.random.fork_rng(devices=[]), torch.no_grad():
        torch.manual_seed(45)
        reference = GitForCausalLM(config).eval()
        for i, frame in enumerate(reference.git.img_temporal_embedding):
            frame.normal_(mean=i * 0.5, std=0.25)
    physical = {
        key.replace("git.img_temporal_embedding.", "git.img_temperal_embedding."): value
        for key, value in reference.state_dict().items()
    }
    physical["git.embeddings.position_ids"] = torch.arange(24)[None]
    physical["git.image_encoder.vision_model.embeddings.position_ids"] = torch.arange(5)[None]
    payload = config.to_dict() | {"architectures": ["GitForCausalLM"], "auto_map": {"AutoModel": "missing.Model"}}
    (source / "config.json").write_text(json.dumps(payload))
    (source / "vocab.txt").write_text("[PAD]\n[CLS]\n[SEP]\n")
    save_file(physical, source / "model.safetensors")
    kind = request.param
    packed = source / "packed"
    _worker("convert" if kind == "gemm" else "convert_gptq_v2", source, "cpu", packed)
    tensors = dict(checkpoint_tensors(packed))
    plan = {"attention.self.query", "attention.self.key", "attention.self.value",
            "attention.output.dense", "intermediate.dense", "output.dense"}
    projected = {f"git.encoder.layer.{i}.{name}.qweight" for i in range(2) for name in plan}
    assert {name for name in tensors if name.endswith(".qweight")} == projected
    for name, value in physical.items():
        if name.removesuffix(".weight") + ".qweight" not in projected:
            assert torch.equal(tensors[name.replace("git.img_temperal_embedding.", "git.img_temporal_embedding.")], value)
    assert (packed / "vocab.txt").read_bytes() == (source / "vocab.txt").read_bytes()
    weights = {k: v for k, v in unpack_weights(tensors, kind, 32, torch.float32).items() if not k.endswith(".position_ids")}
    reference.load_state_dict(weights, strict=True)
    return packed, reference


def greedy_trace(model, prompt, pixels, length):
    tokens = prompt
    scores = []
    for _ in range(length):
        logits = model(tokens, pixel_values=pixels, logits_to_keep=1).logits
        scores.append(logits)
        tokens = torch.cat((tokens, logits.argmax(-1)), dim=-1)
    return torch.cat(scores, dim=1)


@pytest.mark.parametrize("device", ["cpu", pytest.param("cuda:0", marks=pytest.mark.skipif(
    not torch.cuda.is_available(), reason="CUDA unavailable",
))])
@torch.inference_mode()
def test_git_packed_prefix_cache_and_dispatch(git_checkpoint, device):
    from gptqmodel_torch import load_checkpoint

    packed, reference = git_checkpoint
    model = load_checkpoint(packed, device=device)
    reference = reference.to(device)
    ids = torch.tensor([[0, 1, 5, 7, 11, 13]], device=device)
    mask = ids.ne(0)
    generator = torch.Generator().manual_seed(27)
    pixels = torch.randn((1, 2, 3, 8, 8), generator=generator).to(device)
    for media, prefix in ((None, 0), (pixels[:, 0], 5), (pixels, 10), (pixels[:, :1], 5)):
        logits = reference(ids, pixel_values=media, attention_mask=mask, use_cache=False).logits
        got = model(ids[:, :4], pixel_values=media, attention_mask=mask[:, :4], use_cache=True)
        assert got.cache.get_seq_length() == prefix + 4
        # A leading text-only padding query has no visible key.
        start = 0 if prefix else 1
        torch.testing.assert_close(got.logits[:, start:], logits[:, start:prefix + 4], atol=1e-5, rtol=1e-5)
        with pytest.raises(ValueError, match="only be supplied at the start"):
            model(ids[:, 4:], pixel_values=pixels, cache=got.cache)
        with pytest.raises(ValueError, match="4-D attention_mask"):
            wrong_mask = torch.ones(1, 1, 2, prefix + 7, dtype=torch.bool, device=device)
            model(ids[:, 4:], attention_mask=wrong_mask, cache=got.cache)
        assert got.cache.get_seq_length() == prefix + 4
        after = model(ids[:, 4:], cache=got.cache)
        assert got.cache.get_seq_length() == prefix + 6
        torch.testing.assert_close(after.logits, logits[:, -2:], atol=1e-5, rtol=1e-5)
    resized = pixels[:, 0, :, :, :4]
    got = model(ids, pixel_values=resized, interpolate_pos_encoding=True).logits
    logits = reference(ids, pixel_values=resized, interpolate_pos_encoding=True, use_cache=False).logits
    torch.testing.assert_close(got, logits, atol=1e-5, rtol=1e-5)
    assert not torch.allclose(model(ids, pixel_values=pixels).logits[:, -1], model(ids, pixel_values=pixels.flip(1)).logits[:, -1])

    prompt = ids[:, 1:]
    engine = model.continuous_dispatch(kv=KVCacheConfig(backend="paged", tokens_per_page=2, attn="gather", radix=RadixConfig()), batching=BatchingConfig(max_batch_size=3))
    engine.submit("text", prompt[0].tolist(), max_new_tokens=3)
    for _ in range(2):
        engine.step()
    radix_pages = tuple(engine._prefix.values())
    assert radix_pages

    expected = {"image": greedy_trace(model, prompt, pixels[:, 0], 3), "video": greedy_trace(model, prompt, pixels, 3)}
    captures = defaultdict(list)
    forward = engine.conditional.forward_step

    def observe(**kwargs):
        logits = forward(**kwargs)
        captures[id(kwargs["context"])].append(logits)
        return logits

    engine.conditional.forward_step = observe
    engine.submit("image", prompt[0].tolist(), processor_inputs={"pixel_values": pixels[:, 0]}, max_new_tokens=3)
    engine.submit("video", prompt[0].tolist(), processor_inputs={"pixel_values": pixels}, max_new_tokens=3)
    pixels.zero_()  # Submission snapshots the image and video, including on GPU streams.
    events = engine.step()
    requests = {name: engine._active[name] for name in expected}
    for name, request in requests.items():
        assert request.context.media_length == (5 if name == "image" else 10)
        assert all(all(page is not other for other in radix_pages) for page in request.pages)
    assert requests["image"].pages[0] is not requests["video"].pages[0]
    events += engine.step() + engine.step()
    got = defaultdict(list)
    for key, token, _ in events:
        if key in expected:
            got[key].append(token)
    for key, logits in expected.items():
        torch.testing.assert_close(torch.stack(captures[id(requests[key].context)], dim=1), logits, atol=1e-5, rtol=1e-5)
        assert got[key] == logits[0].argmax(-1).tolist()
