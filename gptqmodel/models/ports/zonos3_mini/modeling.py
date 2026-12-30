# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0
"""Zonos3 Mini speech-token inference for normalized text and aligned ZAC codes."""

from pathlib import Path

import torch
from torch import nn
from torch.nn import functional as F

from ..native._qwen_delta import GatedDeltaNet
from ..native.qwen2_moe.modeling_qwen2_moe import Qwen2MoeMLP
from ..native.qwen3_next.configuration_qwen3_next import Qwen3NextConfig
from ..runtime import DynamicCache, TokenizersBackend


class Zonos3MiniConfig(Qwen3NextConfig):
    model_type = "zonos3_mini"


class Experts(nn.Module):
    def __init__(self, cfg):
        super().__init__()
        width = cfg.moe_latent_size
        inner = cfg.moe_intermediate_size
        self.fused_gate_up = nn.Parameter(torch.empty(cfg.num_experts, 2 * inner, width))
        self.down = nn.Parameter(torch.empty(cfg.num_experts, width, inner))
        nn.init.normal_(self.fused_gate_up, std=cfg.initializer_range)
        nn.init.normal_(self.down, std=cfg.initializer_range)

    def forward(self, x, indices, weights):
        output = torch.zeros_like(x)
        for expert in indices.unique().tolist():
            row, slot = torch.where(indices == expert)
            gate, up = F.linear(x[row], self.fused_gate_up[expert]).chunk(2, dim=-1)
            value = F.linear(F.silu(gate) * up, self.down[expert])
            output.index_add_(0, row, value * weights[row, slot, None].to(value))
        return output


class LatentMoE(nn.Module):
    def __init__(self, cfg):
        super().__init__()
        width = cfg.hidden_size
        self.top_k = cfg.experts_per_token
        self.router = nn.Linear(width, cfg.num_experts, bias=False)
        self.router.norm = nn.RMSNorm(width, eps=cfg.rms_norm_eps)
        self.router.register_buffer("balancing_biases", torch.zeros(cfg.num_experts))
        self.fc1_latent_proj = nn.Linear(width, cfg.moe_latent_size, bias=False)
        self.experts = Experts(cfg)
        self.fc2_latent_proj = nn.Linear(cfg.moe_latent_size, width, bias=False)

    def forward(self, x):
        flat = x.flatten(0, 1)
        scores = self.router(self.router.norm(flat)).float()
        indices = (scores - self.router.balancing_biases).topk(self.top_k).indices
        weights = scores.gather(1, indices).softmax(-1)
        selected = self.experts(self.fc1_latent_proj(flat), indices, weights)
        return self.fc2_latent_proj(selected).reshape_as(x)


class GatedAttn(nn.Module):
    def __init__(self, cfg, index):
        super().__init__()
        self.index = index
        self.head_dim = cfg.head_dim
        self.kv_groups = cfg.attn_heads // cfg.kv_heads
        self.eps = cfg.qk_norm_eps
        self.theta = cfg.rope_parameters["rope_theta"]
        width = cfg.hidden_size
        self.q = nn.Linear(width, cfg.attn_heads * self.head_dim, bias=False)
        self.k = nn.Linear(width, cfg.kv_heads * self.head_dim, bias=False)
        self.v = nn.Linear(width, cfg.kv_heads * self.head_dim, bias=False)
        self.gate = nn.Linear(width, cfg.attn_heads, bias=False)
        self.out = nn.Linear(cfg.attn_heads * self.head_dim, width, bias=False)
        self.temperature = nn.Parameter(torch.ones(cfg.attn_heads))

    def forward(self, x, cache=None):
        past = cache.get_seq_length(self.index) if cache is not None else 0
        positions = torch.arange(past, past + x.size(1), device=x.device)
        freq = 1 / self.theta ** (torch.arange(0, self.head_dim, 2, device=x.device).float() / self.head_dim)
        phase = torch.outer(positions.float(), freq).repeat(1, 2)

        def heads(values):
            return values.unflatten(-1, (-1, self.head_dim)).transpose(1, 2)

        def rotate(values):
            # Published Q and K interleave the real and imaginary rotary coordinates.
            pairs = heads(values).unflatten(-1, (-1, 2))
            h = F.rms_norm(pairs.transpose(-1, -2).flatten(-2), (self.head_dim,), eps=self.eps)
            a, b = h.chunk(2, dim=-1)
            return h * phase.cos().to(x) + torch.cat((-b, a), -1) * phase.sin().to(x)

        q = rotate(self.q(x)) * self.temperature[:, None, None]
        k, v = rotate(self.k(x)), heads(self.v(x))
        if cache is not None:
            k, v = cache.update(k, v, self.index)
        mask = None
        if past and x.size(1) > 1:
            mask = positions[:, None] >= torch.arange(k.size(2), device=x.device)
        context = F.scaled_dot_product_attention(
            q, k.repeat_interleave(self.kv_groups, 1), v.repeat_interleave(self.kv_groups, 1),
            attn_mask=mask, is_causal=not past,
        )
        gated = context.transpose(1, 2) * self.gate(x).sigmoid().unsqueeze(-1)
        return self.out(gated.flatten(2))


def mix_depth(sources, query, eps):
    if len(sources) == 1:
        return sources[0]
    stack = torch.stack(sources)
    scores = F.rms_norm(stack, (stack.size(-1),), eps=eps) @ query
    return (scores.float().softmax(0).to(stack).unsqueeze(-1) * stack).sum(0)


class DecoderLayer(nn.Module):
    def __init__(self, cfg, index):
        super().__init__()
        self.input_layernorm = nn.RMSNorm(cfg.hidden_size, eps=cfg.rms_norm_eps)
        self.post_attn_layernorm = nn.RMSNorm(cfg.hidden_size, eps=cfg.rms_norm_eps)
        self.eps = cfg.rms_norm_eps
        if cfg.layer_types[index] == "linear_attention":
            self.linear_attn = GatedDeltaNet(cfg, index)
        else:
            self.self_attn = GatedAttn(cfg, index)
        self.mlp = LatentMoE(cfg) if cfg.mlp_layer_types[index] == "sparse" else Qwen2MoeMLP(cfg)

    def forward(self, sources, queries, cache):
        h = self.input_layernorm(mix_depth(sources, queries[0], self.eps))
        mixer = self.linear_attn if hasattr(self, "linear_attn") else self.self_attn
        sources.append(mixer(h, cache=cache))
        h = self.post_attn_layernorm(mix_depth(sources, queries[1], self.eps))
        sources.append(self.mlp(h))


class Zonos3Mini(nn.Module):
    def __init__(self, config):
        super().__init__()
        self.config = config
        width = config.hidden_size
        self.stream_size = config.codebook_size + 2
        self.token_embedding = nn.Embedding(config.vocab, width)
        self.audio_embedding = nn.Embedding(config.num_codebooks * self.stream_size, width)
        self.speaker_proj = nn.Linear(config.speaker_encoder_config["embedding_size"], width)
        self.depth_queries = nn.Parameter(torch.zeros(2 * config.layers_hidden + 1, width))
        self.layers = nn.ModuleList(DecoderLayer(config, i) for i in range(config.layers_hidden))
        self.norm = nn.RMSNorm(width, eps=config.rms_norm_eps)
        self.lm_head = nn.Linear(width, config.num_codebooks * self.stream_size, bias=False)

    def embed_frames(self, frames):
        offsets = torch.arange(self.config.num_codebooks, device=frames.device) * self.stream_size
        if frames.ndim != 3 or frames.size(-1) != self.config.num_codebooks:
            raise ValueError("Expected [batch, steps, codebooks] audio frames")
        if torch.any((frames < 0) | (frames >= self.stream_size)):
            raise ValueError("Invalid codebook index")
        return self.audio_embedding(frames + offsets).sum(-2)

    def forward(self, input_ids, audio_input_ids=None, speaker_embeddings=None, cache=None, logits_to_keep=0):
        cfg = self.config
        hidden = self.token_embedding(input_ids)
        slots = input_ids == cfg.audio_token_id
        if audio_input_ids is None:
            if slots.any():
                raise ValueError("Audio placeholders require audio frames")
        else:
            frames = self.embed_frames(audio_input_ids)
            if frames.size(0) != hidden.size(0) or not torch.all(slots.sum(1) == frames.size(1)):
                raise ValueError("Expected one audio placeholder per frame")
            hidden[slots] = frames.flatten(0, 1)
        speakers = input_ids == cfg.speaker_token_id
        if speaker_embeddings is not None:
            if not torch.all(speakers.sum(1) == 1) or speaker_embeddings.shape != (hidden.size(0), self.speaker_proj.in_features):
                raise ValueError("Expected one speaker placeholder and embedding per prompt")
            hidden[speakers] = self.speaker_proj(speaker_embeddings)
        elif speakers.any():
            raise ValueError("Missing speaker embeddings")
        sources = [F.rms_norm(hidden, (cfg.hidden_size,), eps=cfg.rms_norm_eps)]
        for i, layer in enumerate(self.layers):
            layer(sources, self.depth_queries[2 * i:2 * i + 2], cache)
        hidden = self.norm(mix_depth(sources, self.depth_queries[-1], cfg.rms_norm_eps))
        logits = self.lm_head(hidden[:, -logits_to_keep:]).unflatten(-1, (cfg.num_codebooks, self.stream_size))
        cap = cfg.final_logit_softcapping
        return (logits / cap).tanh() * cap

    @staticmethod
    def checkpoint_key(key):
        key = key.replace(".post_attention_layernorm.", ".post_attn_layernorm.")
        if key.endswith(".experts.gate_up"):
            key = key.removesuffix(".gate_up") + ".fused_gate_up"
        if not key.startswith("model."):
            return key
        key = key.removeprefix("model.")
        key = key.replace("embed_audio_tokens.embed_audio_tokens.", "audio_embedding.")
        key = key.replace("embed_tokens.", "token_embedding.")
        key = key.replace("mlp.gate.", "mlp.router.")
        for old, new in (("q_proj", "q"), ("k_proj", "k"), ("v_proj", "v"), ("o_proj", "out"),
                         ("g_proj", "gate"), ("gate_proj", "gate"), ("up_proj", "up"), ("down_proj", "down"),
                         ("gate_up_proj", "fused_gate_up")):
            key = key.replace("." + old, "." + new)
        return key

    @classmethod
    def load(cls, src):
        from gptqmodel.weight_loader import safe_open

        cfg = Zonos3MiniConfig.load(src)
        with torch.device("meta"):
            model = cls(cfg)
        with safe_open(str(Path(src) / "model.safetensors"), device="cpu") as archive:
            state = {cls.checkpoint_key(k): archive.get_tensor(k).float() for k in archive.keys()
                     if not k.startswith("speaker_encoder.")}
        model.load_state_dict(state, assign=True, strict=True)
        return model.eval()

    def prompt(self, text, tokenizer, *, with_speaker=False):
        """Build a single default-condition prompt from text already in spoken form."""
        if not isinstance(text, str) or not text.strip():
            raise ValueError("Expected nonempty normalized text")
        conditions = "<|loudness_unknown|><|fmax_unknown|><|speaking_rate_unknown|>"
        tokens = tokenizer.encode(conditions + tokenizer.bos_token + text + tokenizer.eos_token,
                                  add_special_tokens=False)
        if with_speaker:
            tokens.insert(0, self.config.speaker_token_id)
        return torch.tensor([tokens], device=self.token_embedding.weight.device)

    @staticmethod
    def load_tokenizer(src):
        return TokenizersBackend.load(src=src)

    @staticmethod
    def sample_frame(scores, history, temperature, top_k, top_p, repetition_penalty, generator):
        scores = scores.float().clone()
        if repetition_penalty != 1:
            # The release penalizes recent repetitions in the first six streams.
            recent = torch.cat(history[-96:], dim=1)[:, -96:, :6].transpose(1, 2)
            selected = scores[:, :6].gather(-1, recent)
            adjusted = torch.where(selected < 0, selected * repetition_penalty, selected / repetition_penalty)
            scores[:, :6].scatter_(-1, recent, adjusted)
        scores = scores[..., :-1]
        if temperature == 0:
            return scores.argmax(-1)
        values, indices = scores.topk(min(top_k, scores.size(-1)))
        probs = (values / temperature).softmax(-1)
        probs = probs.masked_fill(probs.cumsum(-1) - probs >= top_p, 0)
        choice = torch.multinomial(probs.flatten(0, 1), 1, generator=generator)
        return indices.gather(-1, choice.view(*scores.shape[:-1], 1)).squeeze(-1)

    @torch.no_grad()
    def generate_frames(self, input_ids, max_new_tokens=256, silence_frames=3, speaker_embeddings=None,
                        temperature=0.0, top_k=80, top_p=0.69, repetition_penalty=1.0, generator=None):
        """Decode a single prompt into delayed audio streams. Zero temperature selects greedy decoding."""
        if temperature < 0 or top_k < 1 or not 0 < top_p <= 1 or repetition_penalty <= 0:
            raise ValueError("Invalid sampling settings")
        if input_ids.ndim != 2 or input_ids.size(0) != 1 or not input_ids.size(1):
            raise ValueError("Expected a single nonempty prompt")
        if silence_frames < 1 or max_new_tokens < 1:
            raise ValueError("Expected positive silence and generation lengths")
        cfg = self.config
        silence = input_ids.new_tensor(cfg.silence_frame)
        streams = torch.arange(cfg.num_codebooks, device=input_ids.device)
        times = torch.arange(silence_frames, device=input_ids.device)
        prefix = torch.where(times[:, None] >= streams, silence, cfg.audio_stream_bos_id)[None]
        ids = torch.cat((input_ids, input_ids.new_full((1, silence_frames), cfg.audio_token_id)), dim=1)
        cache = DynamicCache(config=cfg)
        frames = [prefix]
        audio = prefix
        stop = None
        for step in range(max_new_tokens):
            logits = self(ids, audio, speaker_embeddings, cache, logits_to_keep=1)
            audio = self.sample_frame(logits[:, 0], frames, temperature, top_k, top_p,
                                      repetition_penalty, generator)[:, None]
            frames.append(audio)
            if stop is None and audio[0, 0, 0] == cfg.audio_stream_eos_id:
                stop = step + cfg.num_codebooks - 1
            if step == stop:
                break
            ids = ids[:, -1:]
            speaker_embeddings = None
        return torch.cat(frames, dim=1)

    def align_frames(self, frames):
        """Undo one frame of delay per codebook and trim incomplete frames."""
        count = self.config.num_codebooks
        if frames.ndim != 3 or frames.size(0) != 1 or frames.size(-1) != count:
            raise ValueError("Expected [1, steps, codebooks] delayed audio")
        length = frames.size(1) - count + 1
        if length < 1:
            raise ValueError("Generate enough steps to populate every codebook")
        codes = torch.stack([frames[:, i:i + length, i] for i in range(count)], dim=1)
        invalid = ((codes >= self.config.codebook_size) | (codes < 0)).any(1)[0].nonzero()
        if invalid.numel():
            codes = codes[:, :, :int(invalid[0, 0])]
        return codes
