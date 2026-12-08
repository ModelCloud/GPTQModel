# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0
"""Layerwise GPTQ calibration of dense standalone text decoders on CPU."""

import math
from dataclasses import dataclass

import torch
from torch import nn

from .awq_quantize import _awq_affine_qparams, _awq_bound_affine_codes
from .checkpoint import checkpoint_float_dtype
from .gptq import GPTQLinear, _pack_last
from .llama import _window_mask


def _inverse_factor(hessian, damp_percent, desc_act):
    """Factor the observed Gram matrix, consuming its diagonal for damping."""
    if not math.isfinite(damp_percent) or damp_percent <= 0:
        raise ValueError("damp_percent must be positive and finite")
    if not torch.isfinite(hessian).all():
        raise ValueError("Non-finite calibration Hessian")
    diag = hessian.diagonal()
    dead = diag == 0
    order = torch.argsort(diag, descending=True, stable=True) if desc_act else torch.arange(len(diag))
    diag[dead] = 1
    diag.add_(diag.mean() * damp_percent)
    if desc_act:
        hessian = hessian[order][:, order]
    lower, info = torch.linalg.cholesky_ex(hessian)
    del hessian, diag
    if info.item():
        raise ValueError("Calibration Hessian is not positive definite; increase damp_percent")
    inverse = torch.cholesky_inverse(lower)
    del lower
    return torch.linalg.cholesky(inverse, upper=True), order, dead


def _quantize_projection(weight, factor, order, dead, group_size, checkpoint_format):
    outputs, inputs = weight.shape
    group = inputs if group_size == -1 else group_size
    if inputs % 8 or outputs % 8 or group < 1 or inputs % group:
        raise ValueError("Calibrated INT4 GPTQ requires aligned projection and group dimensions")
    work = weight[:, order].float()
    work[:, dead[order]] = 0
    # Fit the group grid in checkpoint precision. Every feedback step must
    # reconstruct from the scale that the inference kernel will actually read.
    scales, zeros, repair = _awq_affine_qparams(work.to(weight.dtype).reshape(-1, group), 4)
    scales = scales.reshape(outputs, -1)
    zeros = zeros.reshape(outputs, -1)
    codes = torch.empty(outputs, inputs, dtype=torch.uint8)
    for start in range(0, inputs, 128):
        end = min(inputs, start + 128)
        block = work[:, start:end]
        errors = torch.empty_like(block)
        for i in range(start, end):
            j = i - start
            scale = scales[:, i // group].float()
            zero = zeros[:, i // group].float()
            code = (block[:, j] / scale).round().add_(zero).clamp_(0, 15)
            if repair:
                code = _awq_bound_affine_codes(code.to(weight.dtype), zero, scale, 15).float()
            decoded = (code - zero) * scale
            errors[:, j] = (block[:, j] - decoded) / factor[i, i]
            codes[:, order[i]] = code.to(torch.uint8)
            block[:, j:].addr_(errors[:, j], factor[i, i:end], alpha=-1)
        if end < inputs:
            work[:, end:].addmm_(errors, factor[start:end, end:], alpha=-1)
        if not torch.isfinite(errors).all():
            raise ValueError("Non-finite GPTQ error feedback")
    logical_zeros = zeros.T.int()
    stored_zeros = (logical_zeros - 1) & 15 if checkpoint_format == "gptq" else logical_zeros
    group_map = torch.empty(inputs, dtype=torch.int32)
    group_map[order] = torch.arange(inputs, dtype=torch.int32) // group
    return {
        "qweight": _pack_last(codes).T.contiguous(),
        "qzeros": _pack_last(stored_zeros).contiguous(),
        "scales": scales.T.contiguous(),
        "g_idx": group_map,
    }


def _hidden_batches(data, model, embedding):
    batches = []
    for sample in data:
        ids = torch.as_tensor(sample, device="cpu")
        if ids.ndim == 1:
            ids = ids.unsqueeze(0)
        if ids.ndim != 2 or not ids.numel() or ids.dtype not in (torch.int32, torch.int64):
            raise ValueError("Calibration samples must be nonempty unpadded token-ID sequences or matrices")
        if ids.min() < 0 or ids.max() >= embedding.size(0):
            raise ValueError("Calibration token ID is outside model vocabulary")
        pos = torch.arange(ids.size(1), device=ids.device)[None]
        hidden = model.prepare_embeddings(model.embed(ids.long()))
        batches.append(model.add_position_embeddings(hidden, pos))
    if not batches:
        raise ValueError("At least one calibration sample is required")
    return batches


def _collect_factor(first, hidden, run, damp_percent, desc_act):
    gram = torch.zeros((first.in_features, first.in_features), dtype=torch.float32)
    tokens = 0

    def record(module, args):
        nonlocal tokens
        x = args[0].reshape(-1, module.in_features).float()
        gram.addmm_(x.T, x)
        tokens += x.size(0)

    hook = first.register_forward_pre_hook(record)
    try:
        for x in hidden:
            run(x)
    finally:
        hook.remove()
    if tokens == 0:
        raise ValueError("Calibration did not observe a projection input")
    return _inverse_factor(gram.div_(tokens), damp_percent, desc_act)


_GROUPS = (
    ("self_attn.q_proj", "self_attn.k_proj", "self_attn.v_proj"),
    ("self_attn.o_proj",),
    ("mlp.gate_proj", "mlp.up_proj"),
    ("mlp.down_proj",),
)


@dataclass(frozen=True)
class CalibrationPlan:
    groups: tuple[tuple[str, ...], ...] = _GROUPS
    layers: str = "model.layers"
    extra_embeddings: tuple[str, ...] = ()

    def layer_groups(self, layer):
        return self.groups

    def layer_inputs(self, layer):
        return ()

    def replay(self, model, layer, hidden, positions, mask):
        return layer(hidden, positions, mask, None)

    def projection_keys(self, model):
        return {
            f"{self.layers}.{i}.{path}.weight"
            for i, layer in enumerate(model.get_submodule(self.layers))
            for group in self.layer_groups(layer)
            for path in group
        }


class _DeciPlan(CalibrationPlan):
    def layer_groups(self, layer):
        groups = []
        for name, replacement, full in (
            ("self_attn", "linear_attn", _GROUPS[:2]),
            ("mlp", "linear_mlp", _GROUPS[2:]),
        ):
            module = getattr(layer, name, None)
            if module is not None:
                groups.extend(((f"{name}.{replacement}",),) if hasattr(module, replacement) else full)
        return groups


class _LfmPlan(CalibrationPlan):
    def layer_groups(self, layer):
        if hasattr(layer, "conv"):
            operator = (("conv.in_proj",), ("conv.out_proj",))
        else:
            operator = (_GROUPS[0], (f"self_attn.{layer.self_attn.output_projection_name}",))
        return (*operator, ("feed_forward.w1", "feed_forward.w3"), ("feed_forward.w2",))

    def replay(self, model, layer, hidden, positions, mask):
        return layer(hidden, positions, mask, None, None)


class _PanguPlan(CalibrationPlan):
    def layer_groups(self, layer):
        if layer.top_query:
            q, k, v = self.groups[0]
            return ((q,), (k, v), *self.groups[1:])
        return self.groups

    def layer_inputs(self, layer):
        return ("transformer.wqe", "transformer.ln_f") if layer.top_query else ()

    def replay(self, model, layer, hidden, positions, mask):
        return model.run_block(layer, hidden, positions, mask, None)


_GATED = CalibrationPlan()
_TWO_PROJECTION = CalibrationPlan((*_GROUPS[:2], ("mlp.up_proj",), _GROUPS[3]))
_FUSED_ATTENTION = (("self_attention.query_key_value",), ("self_attention.dense",))
_FUSED_MLP = (("mlp.dense_h_to_4h",), ("mlp.dense_4h_to_h",))
_NEOX = CalibrationPlan((("attention.query_key_value",), ("attention.dense",), *_FUSED_MLP), "gpt_neox.layers")
_NESTED_ATTENTION = (
    ("attn.attention.q_proj", "attn.attention.k_proj", "attn.attention.v_proj"),
    ("attn.attention.out_proj",),
)
_GPTJ_MLP = (("mlp.fc_in",), ("mlp.fc_out",))
_GPT2 = CalibrationPlan(
    (("attn.c_attn",), ("attn.c_proj",), ("mlp.c_fc",), ("mlp.c_proj",)),
    "transformer.h", ("transformer.wpe",),
)
_FALCON = CalibrationPlan((*_FUSED_ATTENTION, *_FUSED_MLP), "transformer.h")
_CALIBRATION_PLANS = dict.fromkeys((
    "diffllama", "doge", "emu3", "emu3_text_model", "glm", "glm4",
    "cohere", "cohere2", "cohere_compass_text", "cwm", "gemma", "gemma2", "gemma3_text", "granite", "granite_swa", "helium",
    "ernie4_5", "exaone4", "exaone4_5_text", "minicpm",
    "hunyuan_v1_dense", "hyperclovax", "instella", "internlm", "internlm3", "iquestcoder", "llama",
    "mimo", "ministral", "ministral3", "mistral", "mobilellm", "olmo",
    "olmo2", "olmo3", "qwen2", "qwen3", "seed_oss", "smollm3", "stablelm", "stablelm_epoch", "vaultgemma", "xverse", "yi",
), _GATED)
_CALIBRATION_PLANS.update(dict.fromkeys(("qwen2_vl_text", "qwen2_5_vl_text"), CalibrationPlan(layers="layers")))
_CALIBRATION_PLANS.update(dict.fromkeys(("deci", "nemotron-nas"), _DeciPlan()))
_CALIBRATION_PLANS.update(dict.fromkeys(("lfm2", "lfm3"), _LfmPlan()))
_CALIBRATION_PLANS.update(dict.fromkeys(("apertus", "apertus1p5_text", "arcee", "jais2", "nemotron"), _TWO_PROJECTION))
_CALIBRATION_PLANS.update(dict.fromkeys(("falcon", "refinedweb", "refinedwebmodel"), _FALCON))
_CALIBRATION_PLANS.update(dict.fromkeys(("gpt2", "gpt-sw3", "gpt_bigcode"), _GPT2))
_CALIBRATION_PLANS.update({
    "baichuan": CalibrationPlan((("self_attn.W_pack",), *_GROUPS[1:])),
    "bloom": CalibrationPlan(
        _FALCON.groups, _FALCON.layers, ("transformer.word_embeddings_layernorm",),
    ),
    "codegen": CalibrationPlan(
        (("attn.qkv_proj",), ("attn.out_proj",), *_GPTJ_MLP),
        "transformer.h",
    ),
    "ctrl": CalibrationPlan((
        ("multi_head_attention.Wq", "multi_head_attention.Wk", "multi_head_attention.Wv"),
        ("multi_head_attention.dense",), ("ffn.0",), ("ffn.2",),
    ), "transformer.h"),
    "exaone": CalibrationPlan(
        (*_NESTED_ATTENTION, ("mlp.c_fc_0", "mlp.c_fc_1"), ("mlp.c_proj",)),
        "transformer.h",
    ),
    "gpt_neo": CalibrationPlan((*_NESTED_ATTENTION, *_GPT2.groups[2:]), _GPT2.layers, _GPT2.extra_embeddings),
    "gpt_pangu": _PanguPlan(
        (("attn.q_proj", "attn.k_proj", "attn.v_proj"), *_GPT2.groups[1:]), _GPT2.layers, _GPT2.extra_embeddings,
    ),
    "gpt_neox": _NEOX,
    "gpt_neox_japanese": CalibrationPlan(_NEOX.groups, "gpt_neox_japanese.layers"),
    "gptj": CalibrationPlan(
        (("attn.q_proj", "attn.k_proj", "attn.v_proj"), ("attn.out_proj",), *_GPTJ_MLP),
        "transformer.h",
    ),
    "mpt": CalibrationPlan((("attn.Wqkv",), ("attn.out_proj",), ("ffn.up_proj",), ("ffn.down_proj",)), "transformer.blocks"),
    "nanochat": CalibrationPlan((*_GROUPS[:2], ("mlp.fc1",), ("mlp.fc2",))),
    "modernbert-decoder": CalibrationPlan(
        (("attn.q_proj", "attn.k_proj", "attn.v_proj"), ("attn.Wo",), ("mlp.Wi",), ("mlp.Wo",)),
        extra_embeddings=("model.embeddings.norm",),
    ),
    "openai-gpt": CalibrationPlan(_GPT2.groups, _GPT2.layers, ("transformer.positions_embed",)),
    "opt": CalibrationPlan(
        (_GROUPS[0], ("self_attn.out_proj",), ("fc1",), ("fc2",)),
        "model.decoder.layers", ("model.decoder.project_in", "model.decoder.embed_positions"),
    ),
    "persimmon": CalibrationPlan((("self_attn.query_key_value",), ("self_attn.dense",), *_FUSED_MLP)),
    "phi": CalibrationPlan(((*_GROUPS[0], "mlp.fc1"), ("self_attn.dense",), ("mlp.fc2",))),
    "internlm2": CalibrationPlan((("attention.wqkv",), ("attention.wo",), ("feed_forward.w1", "feed_forward.w3"), ("feed_forward.w2",))),
    "phi3": CalibrationPlan((("self_attn.qkv_proj",), *_GROUPS[1:])),
    "starcoder2": CalibrationPlan((*_GROUPS[:2], ("mlp.c_fc",), ("mlp.c_proj",))),
    "youtu": CalibrationPlan((
        ("self_attn.q_a_proj", "self_attn.kv_a_proj_with_mqa"),
        ("self_attn.q_b_proj",),
        ("self_attn.kv_b_proj",),
        *_GROUPS[1:],
    )),
    "telechat": CalibrationPlan(
        (("self_attention.query", "self_attention.key_value"), ("self_attention.dense",), *_GROUPS[2:]),
        "transformer.h", ("transformer.word_embeddings_layernorm",),
    ),
})


def calibration_plan(model_type):
    return _CALIBRATION_PLANS.get(model_type.lower()) if isinstance(model_type, str) else None


def _load_parameters(module, prefix, index, dtype, keep_in_fp32):
    for name, slot in module.state_dict(keep_vars=True).items():
        key = f"{prefix}.{name}"
        tensor = index.refs[key].load()
        if tensor.is_floating_point():
            tensor = tensor.to(checkpoint_float_dtype(key, dtype, keep_in_fp32))
        if not torch.isfinite(tensor).all():
            raise ValueError(f"Non-finite dense checkpoint tensor: {prefix}.{name}")
        path, _, leaf = name.rpartition(".")
        target = module.get_submodule(path)
        value = nn.Parameter(tensor, requires_grad=False) if isinstance(slot, nn.Parameter) else tensor
        setattr(target, leaf, value)


@torch.no_grad()
def calibrated_decoder_tensors(
    model, index, calibration_data, plan, *, group_size, checkpoint_format, damp_percent, desc_act,
):
    """Yield packed decoder weights after sequential GPTQ calibration on unpadded token batches."""
    embedding_key = getattr(model, "tied_embedding_key", "model.embed_tokens.weight")
    embed = index.refs.get(embedding_key) or index.refs[getattr(model, "tied_head_key", "lm_head.weight")]
    embedding = embed.load()
    replay_dtype = embedding.dtype
    keep_in_fp32 = frozenset(getattr(model, "keep_in_fp32", ()))
    embedding_module = model.get_submodule(embedding_key.removesuffix(".weight"))
    shell_weight = embedding_module.weight
    embedding_module.weight = nn.Parameter(embedding, requires_grad=False)
    for path in plan.extra_embeddings:
        _load_parameters(model.get_submodule(path), path, index, replay_dtype, keep_in_fp32)
    hidden = _hidden_batches(calibration_data, model, embedding)
    embedding_module.weight = shell_weight
    for path in plan.extra_embeddings:
        model.get_submodule(path).to_empty(device="meta")
    del embedding
    layers = model.get_submodule(plan.layers)
    windows = model.layer_windows[::getattr(model, "layer_repetitions", 1)]
    for layer_idx, (layer, window) in enumerate(zip(layers, windows, strict=True)):
        prefix = f"{plan.layers}.{layer_idx}"
        # All unprocessed projections are original dense weights. Processed
        # projections replay through the same packed kernel used on reload.
        groups = plan.layer_groups(layer)
        for group in groups:
            for path in group:
                packed = layer.get_submodule(path)
                with torch.device("meta"):
                    dense = nn.Linear(packed.in_features, packed.out_features, bias=packed.bias is not None)
                layer.set_submodule(path, dense)
        _load_parameters(layer, prefix, index, replay_dtype, keep_in_fp32)
        inputs = tuple((path, model.get_submodule(path)) for path in plan.layer_inputs(layer))
        for path, module in inputs:
            _load_parameters(module, path, index, replay_dtype, keep_in_fp32)

        def run(x):
            length = x.size(1)
            pos = torch.arange(length, device=x.device)[None]
            rotations = model.rotary_embeddings(pos, x.dtype)
            mask = None if window is None else _window_mask(None, None, 0, length, window, x, layer_idx)
            return plan.replay(model, layer, x, rotations, mask)

        for group in groups:
            first = layer.get_submodule(group[0])
            factor, order, dead = _collect_factor(first, hidden, run, damp_percent, desc_act)
            for path in group:
                dense = layer.get_submodule(path)
                ref = index.refs[f"{prefix}.{path}.weight"]
                # Match the loader's default embedding dtype during replay while
                # selecting and serializing scales in the source weight dtype.
                source_weight = dense.weight if ref.dtype == replay_dtype else ref.load()
                values = _quantize_projection(source_weight, factor, order, dead, group_size, checkpoint_format)
                del source_weight
                with torch.device("meta"):
                    packed = GPTQLinear(dense.in_features, dense.out_features, group_size,
                                        dense.bias is not None, checkpoint_format=checkpoint_format)
                for name, value in values.items():
                    yield f"{prefix}.{path}.{name}", value
                    if name == "scales":
                        packed.set_scales(value)
                    else:
                        setattr(packed, name, value)
                packed.bias = dense.bias
                layer.set_submodule(path, packed)
            del factor, first, dense
        for i, x in enumerate(hidden):
            hidden[i] = run(x)
        # Release this block before materializing the next one.
        layers[layer_idx] = nn.Identity()
        for _, module in inputs:
            module.to_empty(device="meta")
        if groups:
            del packed, values
