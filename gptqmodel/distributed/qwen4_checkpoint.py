# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0
"""Read BF16 text shards prepared from the affine Qwen4 MoE layout."""

import torch
from torch import nn

from gptqmodel_torch.qwen4_ple import TorchNGramEmbedding

from ..weight_loader.session import CheckpointSession
from .engine import DistributedInference


class _HostTable(nn.Module):
    """Keep each prime-sized n-gram vocabulary file-backed and transfer selected rows."""

    def __init__(self, checkpoint, name, embedding):
        super().__init__()
        self.tables = []
        self.offsets = embedding.head_offsets
        width = embedding.ngram_embedding.embedding_dim
        for i, size in enumerate(embedding.head_vocab_sizes):
            ref = checkpoint.ref(f"{name}.{i}.weight")
            if tuple(ref.shape) != (size, width) or ref.dtype != torch.bfloat16:
                raise ValueError(f"Invalid n-gram table {ref.name}")
            self.tables.append(ref.load())

    def forward(self, ids):
        indices = ids.cpu()
        rows = [table[indices[..., i] - self.offsets[i]] for i, table in enumerate(self.tables)]
        return torch.stack(rows, -2).to(ids.device)


class _HashBuffers(TorchNGramEmbedding):
    @staticmethod
    def make_embedding(config, rows, width):
        return nn.Identity()


def _depthwise_filter(weight):
    # Safetensors drops the singleton-axis stride of a transposed [channel, kernel, 1]
    # filter. Restore that layout so cuDNN uses the source BF16 convolution path.
    if weight.ndim != 3 or weight.shape[1] != 1:
        raise ValueError("Expected a depthwise [channel, 1, kernel] filter")
    return weight.transpose(1, 2).clone(memory_format=torch.contiguous_format).transpose(1, 2)


def _source(key):
    for local, source in (
        (".token_embedding.", ".embed_tokens."),
        (".mlp.router.", ".mlp.gate."),
        (".indexer.q_norm.", ".indexer.q_layernorm."),
        (".indexer.k_norm.", ".indexer.k_layernorm."),
        (".block_inject_weight.", ".input_mix_weight_down."),
    ):
        key = key.replace(local, source)
    for prefix, fields in (("shared_expert", ("gate", "up", "down")), ("self_attn", ("q", "k", "v", "out"))):
        for field in fields:
            target = "o" if field == "out" else field
            key = key.replace(f".{prefix}.{field}.", f".{prefix}.{target}_proj.")
    return key


def _bank(checkpoint, key, param, context):
    topology = context.topology
    prefix, field = key.split(".experts.")
    fields = ("gate", "up") if field == "gate_up_proj" else ("down",)
    local = torch.empty_like(param, device=context.device)
    start = len(local) * topology.tp_rank
    for part, dest in zip(fields, local.chunk(len(fields), dim=1), strict=True):
        ref = checkpoint.ref(f"{prefix}.switch_mlp.{part}_proj.weight")
        if tuple(ref.shape) != (len(local) * topology.tp_size, *dest.shape[1:]) or ref.dtype != param.dtype:
            raise ValueError(f"Invalid expert bank {ref.name}")
        dest.copy_(ref.load(rows=(start, start + len(local))))
    return local


def load_prepared_text(path, metadata, context):
    from ..models.ports.qwen4_moe import Qwen4MoeForCausalLM, Qwen4MoeTextConfig

    if metadata.get("model_type") != Qwen4MoeTextConfig.model_type:
        raise ValueError("Expected prepared Qwen4 MoE text weights")
    config = Qwen4MoeTextConfig.from_dict({k: v for k, v in metadata.items() if k != "checkpoint_layout"})
    checkpoint = CheckpointSession(path)
    with torch.device("meta"):
        model = Qwen4MoeForCausalLM.build(config, dtype=torch.bfloat16).eval()
    model.set_experts_implementation("grouped_mm")
    engine = DistributedInference(model, context)
    decoder = model.base_model
    decoder.rotary_emb = type(decoder.rotary_emb)(config).to(context.device)
    for idx in engine.stage.layer_range:
        layer = decoder.layers[idx]
        if layer.ple is None:
            continue
        embedding = layer.ple.ple_embedding
        buffers = _HashBuffers(config, config.ple.embed_dim, idx, embedding.ple_layer_index)
        for name, value in buffers.named_buffers():
            setattr(embedding, name, value.to(context.device))
        embedding.ngram_embedding = _HostTable(
            checkpoint, f"model.layers.{idx}.ple.ple_embedding.ngram_embedding", embedding,
        )
    for key, param in list(model.named_parameters()):
        path, field = key.rsplit(".", 1)
        if ".mlp.experts." in key:
            weight = _bank(checkpoint, key, param, context)
        else:
            weight = checkpoint.ref(_source(key)).load()
            if ".block_inject_weight." in key:
                weight = weight[config.hc_lowrank:]
            elif ".input_mix_weight_down." in key:
                weight = weight[:config.hc_lowrank]
            if "norm" in key and ".linear_attn.norm." not in key:
                weight = weight - 1
            if weight.shape != param.shape or weight.dtype != param.dtype:
                raise ValueError(f"Invalid prepared parameter {key}")
            if key.endswith(".conv1d.weight"):
                weight = _depthwise_filter(weight)
            weight = weight.to(context.device)
        setattr(model.get_submodule(path), field, nn.Parameter(weight, requires_grad=False))
    return engine
