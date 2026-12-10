# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0
"""SenseNova Loop media and fixed decoder visits on the standalone Qwen3.5 runtime."""

from functools import partial

import torch
from torch import nn

from .awq import _unpack_columnwise
from .llama import packed_group_size, packed_linear
from .qwen3_vl import StandaloneQwen35VL
from .qwen_hybrid import StandaloneQwenHybrid, _Layer
from .sensenova_loop_ops import MHCRouter, awq_embedding_layout, fixed_visit_plan, mhc_residual_layer


class _AWQEmbedding(nn.Module):
    """Decode only requested rows using the publisher's natural INT4 lane order."""

    def __init__(self, width, vocab, config):
        super().__init__()
        self.embedding_dim, self.num_embeddings = width, vocab
        self.group_size, layout = awq_embedding_layout(config, width, vocab)
        self.groups = width // self.group_size
        for name, shape in layout.items():
            dtype = torch.float32 if name == "scales" else torch.int32
            self.register_buffer(name, torch.empty(shape, dtype=dtype))
        self.activation_dtype = torch.bfloat16

    def forward(self, token_ids):
        rows = token_ids.flatten()
        weights = _unpack_columnwise(self.qweight.index_select(0, rows), 4, dtype=torch.int32)
        zeros = _unpack_columnwise(self.qzeros.index_select(0, rows), 4, self.groups, dtype=torch.int32)
        scale = self.scales.index_select(0, rows)
        x = (weights.unflatten(-1, (self.groups, self.group_size)) - zeros.unsqueeze(-1)) * scale.unsqueeze(-1)
        return x.reshape(*token_ids.shape, self.embedding_dim).to(self.activation_dtype)


class _MultistreamLayer(_Layer):
    def __init__(self, config, index, group):
        super().__init__(config, index, group)
        settings = config["mhc"]
        self.open_streams = index == settings["start"]
        self.close_streams = index == settings["end"] - 1
        self.mhc_attn = MHCRouter(config["hidden_size"], settings)
        self.mhc_ffn = MHCRouter(config["hidden_size"], settings)

    def forward(self, hidden, rotary, mask, recurrent_mask, cache, *, cache_index=None):
        return mhc_residual_layer(
            hidden, self.mhc_attn, self.mhc_ffn,
            lambda x: self.attention_branch(x, rotary, mask, recurrent_mask, cache, cache_index=cache_index),
            lambda x: self.feed_forward(self.post_attention_layernorm(x)),
            open_streams=self.open_streams, close_streams=self.close_streams,
        )


class _LoopText(StandaloneQwenHybrid):
    def __init__(self, config, *, loop, plan, mhc):
        super().__init__({**config, "mhc": mhc})
        self.loop = loop
        self.loop_plan = plan
        self.layer_windows = (None,) * len(self.loop_plan)
        quant = self.config.get("quantization_config") or {}
        if quant.get("embedding") is not None:
            if quant.get("quant_method") != "awq" or not quant.get("lm_head") or self.config["tie_word_embeddings"]:
                raise ValueError("SenseNova AWQ requires separately exported embedding and LM head tensors")
            width, vocab = self.config["hidden_size"], self.config["vocab_size"]
            self.model.embed_tokens = _AWQEmbedding(width, vocab, quant["embedding"])
            self.lm_head = packed_linear(self.config, width, vocab, packed_group_size(self.config), False)

    @property
    def device(self):
        embedding = self.get_input_embeddings()
        return embedding.qweight.device if isinstance(embedding, _AWQEmbedding) else super().device

    @property
    def dtype(self):
        embedding = self.get_input_embeddings()
        return embedding.activation_dtype if isinstance(embedding, _AWQEmbedding) else super().dtype

    @staticmethod
    def layer_class(config, index, group):
        mhc = config["mhc"]
        cls = _MultistreamLayer if mhc is not None and mhc["start"] <= index < mhc["end"] else _Layer
        return cls(config, index, group)

    def run_visits(self, hidden, rotary, mask, recurrent_mask, cache):
        for visit, physical in enumerate(self.loop_plan):
            hidden = self.model.layers[physical](hidden, rotary, mask, recurrent_mask, cache, cache_index=visit)
        return hidden


class StandaloneSenseNovaLoop(StandaloneQwen35VL):
    family = "sensenova_loop"
    architecture = "SenseNovaLoopForConditionalGeneration"
    architecture_aliases = ("Qwen3_5LoopForConditionalGeneration",)
    text_type_aliases = ("qwen3_5_text",)
    vision_type_aliases = ("qwen3_5_vision",)
    auxiliary_tensor_keys = ("model.language_model.loop_gate.logits",)

    def _attach_decoder(self, text, decoder_class=None):
        mhc = self.config.get("mhc")
        loop = self.config.get("loop_settings")
        plan = fixed_visit_plan(loop, mhc, text["num_hidden_layers"], text.get("layer_types") or ())
        decoder = super()._attach_decoder(text, partial(_LoopText, loop=loop, plan=plan, mhc=mhc))
        self.keep_in_fp32 = {
            f"model.language_model.{name}" for name, _ in decoder.model.named_parameters() if ".mhc_" in name
        } | {"A_log", "dt_bias"}
        if isinstance(decoder.get_input_embeddings(), _AWQEmbedding):
            self.activation_dtype_key = "model.visual.patch_embed.proj.weight"
            self.keep_in_fp32.add("model.language_model.embed_tokens.scales")
        return decoder

    @property
    def device(self):
        return self.calibration_decoder.device

    @property
    def dtype(self):
        return self.calibration_decoder.dtype

    def initialize_runtime_buffers(self, device):
        embedding = self.get_input_embeddings()
        if isinstance(embedding, _AWQEmbedding):
            embedding.activation_dtype = self.model.visual.patch_embed.proj.weight.dtype
