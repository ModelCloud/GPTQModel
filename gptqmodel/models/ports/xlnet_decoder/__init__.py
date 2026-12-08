# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0
from dataclasses import dataclass

import torch
from torch import nn
from transformers.configuration_utils import PreTrainedConfig
from transformers.generation import GenerationMixin
from transformers.modeling_layers import GradientCheckpointingLayer
from transformers.utils import ModelOutput
from transformers.utils.generic import can_return_tuple

from gptqmodel_torch.activations import ACT2FN

from ..native.auto import NativePreTrainedModel


class XLNetConfig(PreTrainedConfig):
    model_type = "xlnet"
    attribute_map = {"hidden_size": "d_model", "num_attention_heads": "n_head", "num_hidden_layers": "n_layer"}
    vocab_size: int = 32000
    d_model: int = 1024
    n_layer: int = 24
    n_head: int = 16
    d_inner: int = 4096
    d_head: int | None = None
    ff_activation: str = "gelu"
    attn_type: str = "bi"
    initializer_range: float = 0.02
    layer_norm_eps: float = 1e-12
    dropout: float = 0.1
    mem_len: int | None = 512
    reuse_len: int | None = None
    use_mems_eval: bool = True
    use_mems_train: bool = False
    bi_data: bool = False
    clamp_len: int = -1
    same_length: bool = False
    pad_token_id: int = 5
    bos_token_id: int = 1
    eos_token_id: int = 2
    tie_word_embeddings: bool = True

    def __post_init__(self, **kwargs):
        if self.d_head is None:
            self.d_head = self.d_model // self.n_head
        super().__post_init__(**kwargs)


@dataclass
class XLNetDecoderOutput(ModelOutput):
    loss: torch.Tensor | None = None
    logits: torch.Tensor | None = None
    mems: tuple[torch.Tensor, ...] | None = None
    hidden_states: tuple[torch.Tensor, ...] | None = None
    attentions: tuple | None = None


class _RelativeAttention(nn.Module):
    """Content, relative-position and segment scores from XLNet's two-stream attention."""

    def __init__(self, config):
        super().__init__()
        for name in ("q", "k", "v", "o", "r"):
            self.register_parameter(name, nn.Parameter(torch.empty(config.d_model, config.n_head, config.d_head)))
        for name in ("r_r_bias", "r_s_bias", "r_w_bias"):
            self.register_parameter(name, nn.Parameter(torch.empty(config.n_head, config.d_head)))
        self.seg_embed = nn.Parameter(torch.empty(2, config.n_head, config.d_head))
        self.scale = config.d_head**-0.5
        self.layer_norm = nn.LayerNorm(config.d_model, eps=config.layer_norm_eps)
        self.dropout = nn.Dropout(config.dropout)

    def kv(self, hidden):
        return torch.einsum("bkd,dnh->bknh", hidden, self.k), torch.einsum("bkd,dnh->bknh", hidden, self.v)

    def forward(self, hidden, keys, values, positional_keys, rel_index, segments, blocked, target_mapping=None):
        queries = torch.einsum("bqd,dnh->bqnh", hidden, self.q)
        if target_mapping is not None:
            queries = torch.einsum("btq,btnh->bqnh", target_mapping, queries)
        content = torch.einsum("bqnh,bknh->bnqk", queries + self.r_w_bias, keys)
        position = torch.einsum("bqnh,brnh->bnqr", queries + self.r_r_bias, positional_keys)
        scores = content + position.gather(-1, rel_index.expand_as(content))
        if segments is not None:
            seg = torch.einsum("bqnh,cnh->bnqc", queries + self.r_s_bias, self.seg_embed)
            scores = scores + torch.where(segments[:, None], seg[..., 1:2], seg[..., :1])
        scores = (scores * self.scale).masked_fill(blocked[:, None], torch.finfo(scores.dtype).min)
        probs = self.dropout(scores.float().softmax(-1).to(values.dtype))
        context = torch.einsum("bnqk,bknh->bqnh", probs, values)
        if target_mapping is not None:
            context = torch.einsum("btq,bqnh->btnh", target_mapping, context)
        projected = torch.einsum("bqnh,dnh->bqd", context, self.o)
        return self.layer_norm(hidden + self.dropout(projected)), probs


class _FeedForward(nn.Module):
    def __init__(self, config):
        super().__init__()
        self.layer_1 = nn.Linear(config.d_model, config.d_inner)
        self.layer_2 = nn.Linear(config.d_inner, config.d_model)
        self.layer_norm = nn.LayerNorm(config.d_model, eps=config.layer_norm_eps)
        self.activation = ACT2FN[config.ff_activation]
        self.dropout = nn.Dropout(config.dropout)

    def forward(self, hidden):
        delta = self.layer_2(self.dropout(self.activation(self.layer_1(hidden))))
        return self.layer_norm(hidden + self.dropout(delta))


class _Layer(GradientCheckpointingLayer):
    def __init__(self, config):
        super().__init__()
        self.rel_attn = _RelativeAttention(config)
        self.ff = _FeedForward(config)

    def forward(
        self,
        hidden_states,
        *,
        positions,
        rel_index,
        content_mask,
        query_mask,
        segments=None,
        query=None,
        target_mapping=None,
        memory=None,
        output_attentions=False,
        **kwargs,
    ):
        source = hidden_states if memory is None else torch.cat((memory, hidden_states), 1)
        keys, values = self.rel_attn.kv(source)
        pos_keys = torch.einsum("brd,dnh->brnh", positions, self.rel_attn.r)
        hidden, h_probs = self.rel_attn(hidden_states, keys, values, pos_keys, rel_index, segments, content_mask)
        hidden = self.ff(hidden)
        g_probs = None
        if query is not None:
            query, g_probs = self.rel_attn(
                query, keys, values, pos_keys, rel_index, segments, query_mask, target_mapping
            )
            query = self.ff(query)
        if query is None and not output_attentions:
            return hidden
        return hidden, query, (h_probs, g_probs) if query is not None else h_probs


class XLNetLMHeadModel(NativePreTrainedModel, GenerationMixin):
    config_class = XLNetConfig
    base_model_prefix = "transformer"
    _tied_weights_keys = {"lm_loss.weight": "transformer.word_embedding.weight"}
    _is_stateful = True

    def __init__(self, config):
        if config.attn_type != "uni":
            raise ValueError("XLNet decoder quantization requires attn_type='uni' for causal calibration")
        super().__init__(config)
        self.transformer = nn.Module()
        self.transformer.mask_emb = nn.Parameter(torch.empty(1, 1, config.d_model))
        self.transformer.word_embedding = nn.Embedding(config.vocab_size, config.d_model)
        self.transformer.layer = nn.ModuleList(_Layer(config) for _ in range(config.n_layer))
        self.lm_loss = nn.Linear(config.d_model, config.vocab_size)
        self.dropout = nn.Dropout(config.dropout)
        self.post_init()

    def _init_weights(self, module):
        super()._init_weights(module)
        if isinstance(module, _RelativeAttention):
            for parameter in module.parameters(recurse=False):
                nn.init.normal_(parameter, std=self.config.initializer_range)
        if hasattr(module, "mask_emb"):
            nn.init.normal_(module.mask_emb, std=self.config.initializer_range)

    def get_input_embeddings(self):
        return self.transformer.word_embedding

    def get_output_embeddings(self):
        return self.lm_loss

    def prepare_inputs_for_generation(self, input_ids, mems=None, use_mems=None, **kwargs):
        # The last two positions include the previous placeholder and new sample.
        # Replay the boundary after removing it from the preceding hidden-state memory.
        if mems:
            input_ids = input_ids[:, -2:]
            mems = tuple(memory[:-2] for memory in mems)
        ids = nn.functional.pad(input_ids, (0, 1), value=0)
        perm = ids.new_zeros(ids.shape[0], ids.shape[1], ids.shape[1], dtype=self.dtype)
        perm[:, :, -1] = 1
        return {"input_ids": ids, "perm_mask": perm, "target_mapping": perm[:, :1], "use_mems": use_mems, "mems": mems}

    def _relative_positions(self, length, count, device, dtype, batch):
        steps = torch.arange(count, -1, -1, device=device, dtype=torch.float)
        steps = steps.clamp_max(self.config.clamp_len) if self.config.clamp_len > 0 else steps
        inverse = 10000.0 ** (
            -torch.arange(0, self.config.d_model, 2, device=device, dtype=torch.float) / self.config.d_model
        )
        angles = (steps[:, None] * inverse[None])[None]
        if self.config.bi_data:
            if batch % 2:
                raise ValueError("XLNet bi_data requires forward/backward batch pairs")
            angles = torch.cat([angles.expand(batch // 2, -1, -1), (-angles).expand(batch // 2, -1, -1)])
        positions = self.dropout(torch.cat((angles.sin(), angles.cos()), -1).to(dtype))
        index = torch.arange(count, device=device)[None, :] - torch.arange(length, device=device)[:, None] + length
        return positions, index[None, None].clamp(max=count)

    @can_return_tuple
    def forward(
        self,
        input_ids=None,
        attention_mask=None,
        mems=None,
        perm_mask=None,
        target_mapping=None,
        token_type_ids=None,
        input_mask=None,
        inputs_embeds=None,
        labels=None,
        use_mems=None,
        output_attentions=False,
        output_hidden_states=False,
        logits_to_keep=0,
        **kwargs,
    ):
        if (input_ids is None) == (inputs_embeds is None):
            raise ValueError("Specify exactly one of input_ids and inputs_embeds")
        if input_mask is not None and attention_mask is not None:
            raise ValueError("Specify either input_mask or attention_mask")
        hidden = self.transformer.word_embedding(input_ids) if inputs_embeds is None else inputs_embeds
        hidden = self.dropout(hidden)
        b, s, _ = hidden.shape
        memory_len = mems[0].shape[0] if mems is not None else 0
        k = s + memory_len
        device = hidden.device
        qpos = torch.arange(s, device=device)[:, None] + memory_len
        kpos = torch.arange(k, device=device)[None]
        causal = kpos > qpos
        if self.config.same_length:
            causal = causal | (kpos < qpos - memory_len)
        blocked = causal.expand(b, -1, -1)
        if perm_mask is not None:
            blocked = blocked | nn.functional.pad(perm_mask.bool(), (memory_len, 0))
        padding = (
            input_mask.bool()
            if input_mask is not None
            else ~attention_mask.bool()
            if attention_mask is not None
            else None
        )
        if padding is not None:
            blocked = blocked | nn.functional.pad(padding, (memory_len, 0))[:, None]
        content_mask = blocked & (kpos != qpos)
        segments = (
            None
            if token_type_ids is None
            else token_type_ids[:, :, None] != nn.functional.pad(token_type_ids, (memory_len, 0))[:, None]
        )
        pos, index = self._relative_positions(s, k, device, hidden.dtype, b)
        query = (
            None
            if target_mapping is None
            else self.dropout(self.transformer.mask_emb.expand(b, target_mapping.shape[1], -1))
        )
        if target_mapping is not None:
            target_mapping = target_mapping.to(hidden.dtype)
        if use_mems is None:
            use_mems = self.config.use_mems_train if self.training else self.config.use_mems_eval
        memories = []
        states = []
        attentions = []
        for i, layer in enumerate(self.transformer.layer):
            memory = mems[i].transpose(0, 1) if mems is not None else None
            if use_mems:
                saved = (
                    hidden[:, : self.config.reuse_len]
                    if self.config.reuse_len and self.config.reuse_len > 0
                    else hidden
                )
                if memory is not None:
                    saved = torch.cat((memory, saved), 1)
                if self.config.mem_len and self.config.mem_len > 0:
                    saved = saved[:, -self.config.mem_len :]
                memories.append(saved.transpose(0, 1).detach())
            if output_hidden_states:
                states.extend([hidden, query] if query is not None else [hidden])
            result = layer(
                hidden,
                positions=pos,
                rel_index=index,
                content_mask=content_mask,
                query_mask=blocked,
                segments=segments,
                query=query,
                target_mapping=target_mapping,
                memory=memory,
                output_attentions=output_attentions,
            )
            if query is None and not output_attentions:
                hidden = result
            else:
                hidden, query, probs = result
                if output_attentions:
                    attentions.append(probs)
        if output_hidden_states:
            states.extend([hidden, query] if query is not None else [hidden])
        output = self.dropout(query if query is not None else hidden)
        select = slice(-logits_to_keep, None) if isinstance(logits_to_keep, int) else logits_to_keep
        logits = self.lm_loss(output[:, select])
        loss = nn.functional.cross_entropy(logits.flatten(0, 1), labels.flatten()) if labels is not None else None
        return XLNetDecoderOutput(
            loss=loss,
            logits=logits,
            mems=tuple(memories) if use_mems else None,
            hidden_states=tuple(states) if output_hidden_states else None,
            attentions=tuple(attentions) if output_attentions else None,
        )
