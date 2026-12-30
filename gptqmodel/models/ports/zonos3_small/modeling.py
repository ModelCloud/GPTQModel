# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0
"""ZONOS3-Small dual-head inference with block attention residuals."""

import json
from pathlib import Path
from typing import NamedTuple

import torch
from torch import nn
from torch.nn import functional as F

from ..runtime import DynamicCache
from ..zac.modeling import ZacComponent
from ..zonos3_mini.modeling import DecoderLayer, Zonos3Mini, Zonos3MiniConfig, mix_depth
from .audio import AudioContext


class Zonos3SmallConfig(Zonos3MiniConfig):
    model_type = "zonos3_small"

    def __post_init__(self, **kwargs):
        kwargs.setdefault("audio_stream_bos_id", kwargs.get("audio_pad_token_id", 4097))
        kwargs.setdefault("audio_stream_eos_id", kwargs.get("audio_eos_token_id", 4096))
        super().__post_init__(**kwargs)


class SpeechOutput(NamedTuple):
    logits: torch.Tensor
    audio_logits: torch.Tensor


class Zonos3Small(nn.Module):
    load_tokenizer = staticmethod(Zonos3Mini.load_tokenizer)
    align_frames = Zonos3Mini.align_frames

    def __init__(self, config):
        super().__init__()
        self.config = config
        width = config.hidden_size
        self.stream_size = config.codebook_size + 2
        self.token_embedding = nn.Embedding(config.vocab, width)
        self.audio_embedding = nn.Embedding(config.context_codebooks * self.stream_size, width)
        self.depth_queries = nn.Parameter(torch.zeros(2 * config.layers_hidden + 1, width))
        self.audio = AudioContext(config)
        self.layers = nn.ModuleList(DecoderLayer(config, i) for i in range(config.layers_hidden))
        self.norm = nn.RMSNorm(width, eps=config.rms_norm_eps)
        self.lm_head = nn.Linear(width, config.text_pad_token_id, bias=False)
        self.audio_lm_head = nn.Linear(width, config.num_codebooks * self.stream_size, bias=False)

    def _embed(self, ids, frames, audio_values, stride):
        cfg = self.config
        slots = ids == cfg.audio_token_id
        codes = ids.new_full((*ids.shape, cfg.context_codebooks), cfg.audio_stream_bos_id)
        if frames is not None:
            if (frames.ndim != 3 or frames.size(0) != ids.size(0) or frames.size(-1) < cfg.context_codebooks
                    or not torch.all(slots.sum(1) == frames.size(1))):
                raise ValueError("Expected one delayed audio frame per placeholder")
            if torch.any((frames < 0) | (frames >= self.stream_size)):
                raise ValueError("Invalid codebook index")
            codes[slots] = frames[..., :cfg.context_codebooks].flatten(0, 1)
        elif slots.any():
            raise ValueError("Missing delayed audio frames")
        offsets = torch.arange(cfg.context_codebooks, device=ids.device) * self.stream_size
        hidden = self.token_embedding(ids) + self.audio_embedding(codes + offsets).sum(-2)
        context = ids == cfg.context_audio_token_id
        if audio_values is not None:
            projected = self.audio(audio_values, stride)
            if ids.size(0) != 1 or context.sum() != len(projected):
                raise ValueError("Expected one context placeholder per projected audio token")
            hidden[context] = projected.to(hidden)
        elif context.any():
            raise ValueError("Missing waveform for audio context")
        return F.rms_norm(hidden, (cfg.hidden_size,), eps=cfg.rms_norm_eps) if cfg.embedding_norm else hidden

    def forward(self, input_ids, audio_input_ids=None, cache=None, logits_to_keep=0, audio_values=None, audio_latents_stride=4):
        cfg = self.config
        sources = [self._embed(input_ids, audio_input_ids, audio_values, audio_latents_stride)]
        # Keep the input and completed blocks. Only the current block accumulates.
        for i, layer in enumerate(self.layers):
            for j in range(2):
                depth = 2 * i + j
                x = mix_depth(sources, self.depth_queries[depth], cfg.rms_norm_eps)
                if j:
                    delta = layer.mlp(layer.post_attn_layernorm(x))
                else:
                    mixer = layer.linear_attn if hasattr(layer, "linear_attn") else layer.self_attn
                    delta = mixer(layer.input_layernorm(x), cache=cache)
                if depth % cfg.attention_residual_block_size:
                    sources[-1] = sources[-1] + delta
                else:
                    sources.append(delta)
        hidden = self.norm(mix_depth(sources, self.depth_queries[-1], cfg.rms_norm_eps))[:, -logits_to_keep:]
        cap = cfg.final_logit_softcapping
        text = self.lm_head(hidden)
        audio = self.audio_lm_head(hidden).unflatten(-1, (cfg.num_codebooks, self.stream_size))
        return SpeechOutput((text / cap).tanh() * cap, (audio / cap).tanh() * cap)

    @staticmethod
    def checkpoint_key(key):
        if key.startswith("audio.tower.layers."):
            return key.replace(".attention_norm.", ".input_layernorm.").replace(".gate_up.", ".fused_gate_up.")
        if key.startswith("model.wave_encoder."):
            return "audio.wave_encoder." + ZacComponent.checkpoint_key(
                key.replace("model.wave_encoder.", "encoder.acoustic_encoder.")
            ).removeprefix("encoder.acoustic_encoder.")
        if key.startswith("model.refcomp_projection."):
            return key.replace("model.refcomp_projection.", "audio.latents_proj.")
        if key.startswith("model.refcomp_transformer."):
            suffix = key.removeprefix("model.refcomp_transformer.")
            if suffix.startswith(("proj1.", "proj2.")):
                return "audio." + suffix
            names = {
                "attention_norm": "input_layernorm",
                "w13": "fused_gate_up",
                "w2": "down",
                "wo": "out",
                "wqkv": "fused_qkv",
                "temp": "temperature",
            }
            return "audio.tower." + ".".join(names.get(part, part) for part in suffix.split("."))
        if key == "lm_head.weight":
            return "audio_lm_head.weight"
        if key == "text_lm_head.weight":
            return "lm_head.weight"
        if key == "model.embeddings.embed_audio_tokens.weight":
            return "audio_embedding.weight"
        return Zonos3Mini.checkpoint_key(key.replace("model.embeddings.", "model."))

    def checkpoint_tensor(self, key, value):
        # The release packs rotary coordinates in groups of the backbone head width.
        def rotate(tensor):
            return tensor.unflatten(0, (-1, self.config.head_dim // 2, 2)).transpose(1, 2).reshape_as(tensor)

        if key.startswith("model.wave_encoder.") and key.endswith((".q_proj.weight", ".k_proj.weight")):
            return rotate(value)
        if key.endswith(".wqkv.weight"):
            q, k, v = value.chunk(3)
            return torch.cat((rotate(q), rotate(k), v))
        if key.endswith(".w13.weight"):
            up, gate = value.chunk(2)
            return torch.cat((gate, up))
        return value

    @classmethod
    def load(cls, src, *, device="cpu", dtype=None):
        from gptqmodel.weight_loader import safe_open

        root = Path(src)
        config = Zonos3SmallConfig.load(root)
        with torch.device("meta"):
            model = cls(config)
        index = json.loads((root / "model.safetensors.index.json").read_text())["weight_map"]
        expected = model.state_dict()
        shards = {}
        for key, name in index.items():
            dest = cls.checkpoint_key(key)
            if dest in expected:
                if Path(name).name != name:
                    raise ValueError("Expected checkpoint shards in the model directory")
                shards.setdefault(name, []).append((key, dest))
        if dtype is None:
            # Mixed precision release shards keep normalization parameters in FP32.
            # Match the hidden-state dtype for all backbone operators.
            name = index["model.embeddings.embed_tokens.weight"]
            if Path(name).name != name:
                raise ValueError("Invalid embedding shard")
            with safe_open(str(root / name), device="cpu") as shard:
                dtype = shard.get_tensor("model.embeddings.embed_tokens.weight").dtype
        state = {}
        for name, keys in shards.items():
            with safe_open(str(root / name), device="cpu") as shard:
                for key, dest in keys:
                    value = shard.get_tensor(key)
                    target_dtype = torch.float32 if dest.startswith("audio.") else dtype
                    state[dest] = model.checkpoint_tensor(key, value).to(device=device, dtype=target_dtype)
        model.load_state_dict(state, strict=True, assign=True)
        return model.eval()

    def prompt(self, text, tokenizer, *, task="tts"):
        if task not in ("tts", "chat") or not text.strip():
            raise ValueError("Expected nonempty text for tts or chat")
        content = text if task == "tts" else " " + text.strip()
        message = f"⟨system⟩⟨{task}⟩⟨user⟩{content}⟨assistant⟩"
        if task == "tts":
            message += "⟨audio⟩"
        ids = tokenizer.encode(message, add_special_tokens=False)
        return torch.tensor([ids], device=self.token_embedding.weight.device)

    def audio_prompt(self, audio_values, tokenizer, *, task="asr", stride=4):
        if task not in ("asr", "caption") or not 1 <= stride <= self.config.audio_latents_per_token:
            raise ValueError("Expected an ASR or caption task and a valid audio stride")
        hop = self.audio.wave_encoder.hop * stride
        count = (audio_values.size(-1) + hop - 1) // hop
        prefix = tokenizer.encode(f"⟨system⟩⟨{task}⟩⟨user⟩⟨audio⟩", add_special_tokens=False)
        suffix = tokenizer.encode("⟨assistant⟩", add_special_tokens=False)
        ids = prefix + [self.config.context_audio_token_id] * count + suffix
        return torch.tensor([ids], device=self.token_embedding.weight.device)

    @torch.no_grad()
    def generate_frames(self, input_ids, max_new_tokens=256, temperature=0.0, top_k=80, top_p=0.69,
                        repetition_penalty=1.0, generator=None):
        cfg = self.config
        if input_ids.ndim != 2 or input_ids.size(0) != 1 or not input_ids.size(1) or input_ids[0, -1] != cfg.audio_start_token_id:
            raise ValueError("Expected a single prompt ending with the audio start token")
        if max_new_tokens < 1 or temperature < 0 or top_k < 1 or not 0 < top_p <= 1 or repetition_penalty <= 0:
            raise ValueError("Invalid generation settings")
        cache = DynamicCache(config=cfg)
        streams = torch.arange(cfg.num_codebooks, device=input_ids.device)
        frames = []
        frame = None
        stop = None
        for step in range(max_new_tokens):
            logits = self(input_ids, frame, cache=cache, logits_to_keep=1).audio_logits[:, 0]
            values = Zonos3Mini.sample_frame(logits, frames, temperature, top_k, top_p,
                                              repetition_penalty if frames else 1.0, generator)
            frame = values.masked_fill(streams > step, cfg.audio_stream_bos_id)[:, None]
            frames.append(frame)
            if stop is None and frame[0, 0, 0] == cfg.audio_stream_eos_id:
                stop = step + cfg.num_codebooks - 1
            if step == stop:
                break
            input_ids = input_ids.new_full((1, 1), cfg.audio_token_id)
        return torch.cat(frames, dim=1)

    @torch.no_grad()
    def generate_text(self, input_ids, max_new_tokens=128, audio_values=None, audio_latents_stride=4):
        if input_ids.ndim != 2 or input_ids.size(0) != 1 or not input_ids.size(1) or max_new_tokens < 1:
            raise ValueError("Expected one nonempty prompt and a positive token limit")
        cache = DynamicCache(config=self.config)
        tokens = []
        for _ in range(max_new_tokens):
            scores = self(input_ids, cache=cache, logits_to_keep=1, audio_values=audio_values,
                          audio_latents_stride=audio_latents_stride).logits
            audio_values = None
            scores[..., self.config.context_audio_token_id] = -torch.inf
            input_ids = scores.argmax(-1)
            tokens.append(input_ids)
            if input_ids.item() == self.config.eos_token_id:
                break
        return torch.cat(tokens, dim=1)
