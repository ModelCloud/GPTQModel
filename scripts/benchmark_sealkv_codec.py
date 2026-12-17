# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0
"""Offline SealKV codec ablation on captured Qwen3 activations.

Requires torch. Run from the checkout root. The probe uses the repository's
Torch codec and measures FP64 attention on fixed activations. It does not
execute GPT-QModel generation or native packed attention.
"""

import argparse
import ctypes
import importlib
import math
import subprocess
import sys
import tempfile
from pathlib import Path
from types import ModuleType

import torch


ROOT = Path(__file__).resolve().parents[1]
MODEL = "Qwen/Qwen3-0.6B"
LAYER_HEADS = ((0, 0), (13, 3), (27, 7))
TRAIN = "docs/weight-loader.md"
HOLDOUT = ("README.md", "docs/cptc.md", "docs/transformers5-model-ports.md")


def load_codec():
    # These two source files also run independently of GPT-QModel's model
    # loader, compiled extensions, and optional checkpoint dependencies.
    for package, folder in (
        ("_probe", "gptqmodel"),
        ("_probe.utils", "gptqmodel/utils"),
        ("_probe.quantization", "gptqmodel/quantization"),
    ):
        module = ModuleType(package)
        module.__path__ = [str(ROOT / folder)]
        sys.modules[package] = module
    return importlib.import_module("_probe.utils.sealkv")


def qwen_captures(texts, tokens, revision, local_only, windows=1, calibration_text=None, all_head_layers=()):
    from gptqmodel.models.ports.native.auto import NativeForCausalLM
    from gptqmodel_torch.nn import apply_rotary_pos_emb
    from gptqmodel_torch.tokenization._framework import AutoTokenizer

    tokenizer = AutoTokenizer.from_pretrained(MODEL, revision=revision, local_files_only=local_only)
    model = NativeForCausalLM.from_pretrained(
        MODEL, revision=revision, local_files_only=local_only, dtype=torch.bfloat16,
    ).eval()
    captured = {}

    def capture(module, args, kwargs, head):
        hidden = kwargs["hidden_states"] if "hidden_states" in kwargs else args[0]
        shape = (*hidden.shape[:-1], -1, module.head_dim)
        q = module.q_norm(module.q(hidden).view(shape)).transpose(1, 2)
        k = module.k_norm(module.k(hidden).view(shape)).transpose(1, 2)
        v = module.v(hidden).view(shape).transpose(1, 2)
        q, k = apply_rotary_pos_emb(q, k, *kwargs["position_embeddings"])
        group = module.num_key_value_groups
        for index in range(k.shape[1]) if head is None else (head,):
            key = (module.layer_idx, index) if head is None else module.layer_idx
            captured[key] = tuple(
                x.float().clone() for x in (q[0, index * group:(index + 1) * group], k[0, index], v[0, index])
            )

    layer_heads = [(layer, None) for layer in all_head_layers] if all_head_layers else LAYER_HEADS
    for layer, head in layer_heads:
        model.model.layers[layer].self_attn.register_forward_pre_hook(
            lambda module, args, kwargs, head=head: capture(module, args, kwargs, head), with_kwargs=True,
        )
    sources = [(path, windows) for path in texts]
    if calibration_text is not None:
        sources.insert(0, (calibration_text, 1))
    for path, count in sources:
        text = (ROOT / path).read_text()
        args = {"max_length": tokens, "truncation": True} if count == 1 else {"verbose": False}
        ids = tokenizer(text, return_tensors="pt", **args)
        length = ids.input_ids.shape[-1]
        if length < tokens * count:
            raise ValueError(f"{path} has fewer than {tokens * count} tokens")
        for index in range(count):
            start = 0 if count == 1 else index * (length - tokens) // (count - 1)
            window = {name: value[:, start:start + tokens] for name, value in ids.items()}
            with torch.inference_mode():
                model(**window, use_cache=False, logits_to_keep=1)
            label = path if count == 1 else f"{path}#window{index}"
            yield label, captured.copy()


def rate_book(distribution="gaussian", *, bits=2):
    # L=10 coefficients from the repository's CPTC weight codec. Keep the
    # state map fixed within each width and vary the analytic marginal separately.
    taps = {2: (0x41C0, 0x41C0), 3: (0x8A80, 0x9540)}[bits]
    windows = torch.arange(1024)
    index = sum(((windows * tap) & 65535) >> 10 for tap in taps)
    counts = torch.bincount(index, minlength=127).double()
    edges = torch.cat((counts.new_zeros(1), counts.cumsum(0))) / len(windows)
    if distribution == "laplace":
        # For a variance-one Laplace variable, this is E[X 1(X > edge)].
        b = 1 / math.sqrt(2)
        tail = torch.minimum(edges, 1 - edges)
        log_tail = (2 * tail).clamp_min(torch.finfo(edges.dtype).tiny).log()
        first_moment = b * tail * (1 - log_tail)
    elif distribution == "gaussian_mixture":
        # A fixed 95%/5% centered Gaussian mixture with a 2:1 deviation ratio.
        # Renormalize the total variance to one before placing the cells.
        fraction = 0.05
        narrow = (1 + 3 * fraction) ** -0.5
        wide = 2 * narrow
        lo, hi = torch.full_like(edges, -24), torch.full_like(edges, 24)
        for _ in range(48):
            mid = (lo + hi) * 0.5
            cdf = (1 - fraction) * torch.special.ndtr(mid / narrow) + fraction * torch.special.ndtr(mid / wide)
            lo, hi = torch.where(cdf < edges, mid, lo), torch.where(cdf < edges, hi, mid)
        edge = (lo + hi) * 0.5
        first_moment = (
            (1 - fraction) * narrow * torch.exp(-0.5 * (edge / narrow).square())
            + fraction * wide * torch.exp(-0.5 * (edge / wide).square())
        ) / math.sqrt(2 * math.pi)
        first_moment = torch.where((edges == 0) | (edges == 1), 0, first_moment)
    else:
        first_moment = torch.exp(-0.5 * torch.special.ndtri(edges).square()) / math.sqrt(2 * math.pi)
    table = -2 * first_moment.diff() * len(windows) / counts.clamp_min(1)
    return table[index].bfloat16().float()


def k3v3_cases(stock, *, factorial=False):
    rate3 = rate_book(bits=3)
    mean = {"optimize_mean": True}
    baseline = ("K3V3", 3, 3, stock, {})
    treatments = (
        ("K3V3_rate3_table", 3, 3, rate3, {}),
        ("K3V3_mean", 3, 3, stock, mean),
        ("K3V3_rate3_mean", 3, 3, rate3, mean),
    )
    if factorial:
        return [baseline, *treatments]
    return [
        baseline,
        ("K4V4_reference", 4, 4, stock, {}),
        ("K3V3_rate2_table", 3, 3, rate_book(), {}),
        *treatments,
        ("K3V3_rate3_mean_joint", 3, 3, rate3, {**mean, "block_refit": "joint"}),
        ("K3V3_rate3_mean_ridge", 3, 3, rate3, {**mean, "block_refit": "ridge_joint"}),
    ]


def k3v2_cases(stock, one_mad):
    rate2 = rate_book()
    rate3 = rate_book(bits=3)
    mean = {"optimize_mean": True}
    return (
        ("K3V2", 3, 2, stock, stock, {}, {}),
        ("K3V2_stock_mean", 3, 2, stock, stock, mean, {}),
        ("K3V2_rate2_shared", 3, 2, rate2, rate2, {}, {}),
        ("K3V2_rate3_shared", 3, 2, rate3, rate3, {}, {}),
        ("K3V2_rate3_key_rate2_value", 3, 2, rate3, rate2, {}, {}),
        ("K3V2_rate3_shared_mean", 3, 2, rate3, rate3, mean, {}),
        ("K3V2_1mad", 3, 2, one_mad, one_mad, {}, {}),
    )


def make_encoder(codec, backend, batch_rows, threads):
    if backend == "torch":
        return codec._encode
    if backend == "cpu-simd":
        with tempfile.TemporaryDirectory() as scratch:
            library = Path(scratch) / "sealkv_probe.so"
            subprocess.run(
                ["c++", "-O3", "-ffp-contract=off", "-std=c++17", "-shared", "-fPIC", "-pthread",
                 str(ROOT / "scripts/sealkv_probe_encoder.cpp"), "-o", str(library)],
                check=True,
            )
            cpp = ctypes.CDLL(str(library))
        cpp.sealkv_probe_encode.argtypes = [ctypes.c_void_p] * 3 + [ctypes.c_int] * 3
        cpp.sealkv_probe_encode.restype = None

        def encode(rows, bits, book):
            rows = rows.contiguous()
            output = torch.empty((rows.shape[0], 128 * bits // 8), dtype=torch.uint8)
            cpp.sealkv_probe_encode(rows.data_ptr(), book.data_ptr(), output.data_ptr(), rows.shape[0], bits, threads)
            return output
    else:
        import mlx.core as mx
        import numpy as np

        mlx_codec = importlib.import_module("_probe.utils.sealkv_mlx")

        def encode(rows, bits, book):
            codebook = mx.array(book)
            chunks = []
            for chunk in rows.split(batch_rows):
                packed = mlx_codec.encode(mx.array(chunk.contiguous()), bits, codebook)
                chunks.append(torch.from_numpy(np.array(packed)))
            return torch.cat(chunks)

    generator = torch.Generator().manual_seed(73)
    example = torch.randn(64, 128, generator=generator) * 2
    _, stock = codec._codec_tables(128, 0, "cptc")
    _, one_mad = codec._codec_tables(128, 0, "1mad")
    for table in (stock, rate_book(), rate_book(bits=3), one_mad):
        for bits in (2, 3, 4):
            torch.testing.assert_close(encode(example, bits, table), codec._encode(example, bits, table), rtol=0, atol=0)
    return encode


def encode_weighted(codec, rows, book, column_weights, *, two_sided=False):
    """Same 2-bit trellis with optional weighted costs and a two-sided start search."""
    paths = []
    for batch in rows.split(64):
        errors = batch.new_zeros(len(batch), 256)
        for col in range(5, -1, -1):
            costs = errors.repeat_interleave(4, 1) + (book - batch[:, col, None]).square() * column_weights[col]
            errors = costs.reshape(-1, 4, 256).amin(1)
        if two_sided:
            # At the circular seam, combine the ending cost with the cost of
            # starting in that state. Traverse the other side via outgoing arcs.
            start_costs = torch.zeros_like(errors)
            for col in range(batch.shape[1] - 6, batch.shape[1]):
                costs = start_costs.repeat(1, 4) + (book - batch[:, col, None]).square() * column_weights[col]
                start_costs = costs.reshape(-1, 256, 4).amin(-1)
            errors += start_costs
        boundary = errors.argmin(1, keepdim=True)
        errors.fill_(float("inf")).scatter_(1, boundary, 0)
        back = []
        for col in range(batch.shape[1] - 1, -1, -1):
            costs = errors.repeat_interleave(4, 1) + (book - batch[:, col, None]).square() * column_weights[col]
            candidates = costs.reshape(-1, 4, 256)
            errors = candidates.amin(1)
            back.append(candidates.argmin(1).byte())
        state = boundary
        symbols = []
        for choice in reversed(back):
            symbols.append(state & 3)
            state = (choice.gather(1, state).long() * 256 + state) >> 2
        paths.append(torch.cat(symbols, dim=1))
    return codec._pack_codes(torch.cat(paths), 2)


def refit_block_records(rows, codes, mean, step, scales, mode):
    """Refit existing BF16 records for a fixed trellis path."""
    basis = None
    if mode == "gram_scales":
        basis = rows * 8**0.5 / rows.square().sum((-2, -1), keepdim=True).sqrt().clamp_min(1e-12)
    elif mode in ("local_scales", "local_joint"):
        axis = rows.mean(-2, keepdim=True)
        axis = axis / axis.norm(dim=-1, keepdim=True).clamp_min(1e-12)
        early, late = rows.chunk(2, dim=-2)
        drift = late.mean(-2, keepdim=True) - early.mean(-2, keepdim=True)
        drift -= (drift * axis).sum(-1, keepdim=True) * axis
        drift = drift / drift.norm(dim=-1, keepdim=True).clamp_min(1e-12)
        basis = 2 * torch.cat((axis, drift), dim=-2)

    def metric(x):
        return x if basis is None else x + (x @ basis.transpose(-2, -1)) @ basis

    def inner(x, y):
        return (x * y).sum(-1, keepdim=True)

    weighted_codes = metric(codes)
    code_energy = inner(weighted_codes, codes).clamp_min(1e-20)
    code_rows = inner(weighted_codes, rows)
    levels = (mean / step.clamp_min(1e-30)).round()

    def fit(levels, current_step, current_scales):
        code_mean = inner(weighted_codes, levels)
        weighted_mean = metric(levels)
        if mode == "ridge_joint":
            # Penalize deviations from the existing records in the units of
            # their contribution to reconstructed energy, with unit strength.
            residual = rows - current_step * levels - codes * current_scales
            code_residual = inner(weighted_codes, residual)
            projection = code_mean / (2 * code_energy)
            curvature = (2 * inner(weighted_mean, levels) - code_mean * projection).sum(-2, keepdim=True)
            correlation = (inner(weighted_mean, residual) - code_residual * projection).sum(-2, keepdim=True)
            offset = (correlation / curvature.clamp_min(1e-20)).where(curvature > 1e-20, 0)
            candidate_step = (current_step + offset).clamp_min(0).bfloat16().float()
            delta = (code_residual - (candidate_step - current_step) * code_mean) / (2 * code_energy)
            target = (current_scales + delta).clamp_min(0).bfloat16().float()
            return levels * candidate_step, candidate_step, target
        if mode == "centered_joint":
            count = rows.shape[-2]
            token_sum = rows.sum(-2, keepdim=True)
            # Half weight on the shared token error and full weight on its
            # centered component. Build the (token count + 1) normal system.
            row_gram = torch.diag_embed(code_energy.squeeze(-1)) - (codes @ codes.transpose(-2, -1)) / (2 * count)
            cross = code_mean * 0.5
            mean_gram = inner(weighted_mean, levels) * (count * 0.5)
            system = torch.cat((torch.cat((row_gram, cross), -1), torch.cat((cross.transpose(-2, -1), mean_gram), -1)), -2)
            system.diagonal(dim1=-2, dim2=-1).clamp_min_(1e-12)
            rhs = torch.cat((code_rows - inner(codes, token_sum) / (2 * count), inner(weighted_mean, token_sum) * 0.5), -2)
            solution, info = torch.linalg.solve_ex(system, rhs)
            solution = solution.clamp_min(0).bfloat16().float()
            valid = (info == 0)[:, None, None] & solution.isfinite().all(-2, keepdim=True)
            candidate_step = torch.where(valid, solution[:, -1:], current_step)
            target = torch.where(valid, solution[:, :-1], current_scales)
            return levels * candidate_step, candidate_step, target
        if mode in ("joint", "joint_codes", "local_joint"):
            # Eliminate each row scale from the normal equations and solve
            # the remaining scalar equation for the shared mean step.
            projection = code_mean / code_energy
            curvature = (inner(weighted_mean, levels) - code_mean * projection).sum(-2, keepdim=True)
            correlation = (inner(weighted_mean, rows) - code_rows * projection).sum(-2, keepdim=True)
            target = (correlation / curvature.clamp_min(1e-20)).clamp_min(0).bfloat16().float()
            valid = (curvature > 1e-20) & target.isfinite()
            current_step = torch.where(valid, target, current_step)
        target = ((code_rows - current_step * code_mean) / code_energy).clamp_min(0).bfloat16().float()
        return levels * current_step, current_step, torch.where(target.isfinite(), target, current_scales)

    def choose(candidate, incumbent):
        def error(mean, _, scales):
            residual = rows - mean - codes * scales
            if mode == "centered_joint":
                averaged = residual.mean(-2, keepdim=True)
                return (
                    (residual - averaged).square().sum((-2, -1), keepdim=True)
                    + (rows.shape[-2] * 0.5) * averaged.square().sum(-1, keepdim=True)
                )
            return inner(residual, metric(residual)).sum(-2, keepdim=True)

        improves = error(*candidate) < error(*incumbent)
        return tuple(torch.where(improves, new, old) for new, old in zip(candidate, incumbent))

    best = choose(fit(levels, step, scales), (mean, step, scales))
    if mode == "joint_codes":
        fitted_mean, fitted_step, fitted_scales = best
        offset = (rows - codes * fitted_scales).mean(-2, keepdim=True)
        updated = (offset / fitted_step.clamp_min(1e-30)).round().clamp(-8, 7)
        best = choose(fit(updated, fitted_step, fitted_scales), (fitted_mean, fitted_step, fitted_scales))
    return best[0], best[2]


def reconstruct(
    codec, x, bits, signs, book, start, end, *, fit=False, gain=1.0, weights=None, rms=False,
    exact_mean=False, refit_mean=False, pre_sign=False, scale_covariance=None, scale_factor=None,
    optimize_mean=False, two_sided=False, radial=None, scale_mean=False, peak_floor=False, stored_scale=False,
    trim_mean=False, relative_mean=False, block_refit=None, encoder=None,
):
    dim = x.shape[-1]
    encode_rotation, decode_rotation = (
        (codec._rotate, codec._unrotate) if pre_sign else (codec._unrotate, codec._rotate)
    )
    rotated = encode_rotation(x[start:end].clone(), signs).unflatten(0, (-1, 16))
    if scale_mean:
        row_rms = rotated.square().mean(-1, keepdim=True).sqrt().clamp_min(1e-12)
        unit_rows = rotated / row_rms
        centered = unit_rows - unit_rows.mean(-2, keepdim=True)
        block_gain = (centered.square().mean((-2, -1), keepdim=True).sqrt() / 2).clamp_min(1e-12)
        row_scale = (row_rms * block_gain).bfloat16().float()
        rotated = rotated / row_scale
    mean = rotated.mean(dim=-2, keepdim=True)
    if trim_mean:
        total = mean * rotated.shape[-2]
        trimmed = total - rotated.amin(-2, keepdim=True) - rotated.amax(-2, keepdim=True)
        mean = trimmed / (rotated.shape[-2] - 2)
    if relative_mean:
        energy = (rotated - mean).square().mean(-1, keepdim=True)
        row_weights = (energy + 0.25 * energy.mean(-2, keepdim=True)).clamp_min(1e-12).reciprocal()
        mean = (rotated * row_weights).sum(-2, keepdim=True) / row_weights.sum(-2, keepdim=True)
    if not exact_mean:
        step = (mean.abs().amax(-1, keepdim=True) / 7).bfloat16().float()
        rounded_mean = (mean / step.clamp_min(1e-30)).round().clamp(-8, 7) * step
        if optimize_mean:
            best_error = (mean - rounded_mean).square().sum(-1, keepdim=True)
            original_step = step
            for shrink in (0.85, 0.7):
                candidate_step = (original_step * shrink).bfloat16().float()
                candidate_mean = (mean / candidate_step.clamp_min(1e-30)).round().clamp(-8, 7) * candidate_step
                error = (mean - candidate_mean).square().sum(-1, keepdim=True)
                better = error < best_error
                best_error = torch.where(better, error, best_error)
                step = torch.where(better, candidate_step, step)
                rounded_mean = torch.where(better, candidate_mean, rounded_mean)
        mean = rounded_mean
    residual = (rotated - mean).flatten(0, 1)
    magnitude = residual.square().mean(-1, keepdim=True).sqrt() if rms else residual.std(-1, correction=0, keepdim=True)
    scale = torch.ones_like(magnitude) if scale_mean else magnitude.clamp_min(1e-12) * (gain / 2)
    if peak_floor:
        scale = torch.maximum(scale, residual.abs().amax(-1, keepdim=True) / book.abs().amax())
    if stored_scale:
        scale = scale.bfloat16().float()
    normalized = residual / scale
    if weights is None and not two_sided:
        encode = codec._encode if encoder is None else encoder
        packed = encode(normalized, bits, book)
    else:
        column_weights = normalized.new_ones(dim) if weights is None else weights
        packed = encode_weighted(codec, normalized, book, column_weights, two_sided=two_sided)
    symbols = codec._unpack_codes(packed, bits, dim)
    index = symbols.clone()
    for offset in range(1, math.ceil(10 / bits)):
        index |= symbols.roll(-offset, -1) << (offset * bits)
    codes = book[index & 1023]
    if fit or scale_covariance is not None or scale_factor is not None:
        if scale_factor is not None:
            ridge, basis = scale_factor
            projected_codes = codes @ basis
            numerator = ridge * (codes * residual).sum(-1, keepdim=True) + (
                projected_codes * (residual @ basis)
            ).sum(-1, keepdim=True)
            denominator = ridge * codes.square().sum(-1, keepdim=True) + projected_codes.square().sum(-1, keepdim=True)
        else:
            weighted_codes = codes
            if scale_covariance is not None:
                weighted_codes = codes @ scale_covariance
            elif weights is not None:
                weighted_codes = codes * weights
            numerator = (weighted_codes * residual).sum(-1, keepdim=True)
            denominator = (weighted_codes * codes).sum(-1, keepdim=True)
        optimum = numerator / denominator
        # Pick the better of the two actual BF16 scales. Keep the original on ties.
        old = scale.bfloat16().float()
        new = torch.where(optimum.isfinite(), optimum.clamp_min(0), old).bfloat16().float()
        # Under a positive semidefinite quadratic, the better feasible scale
        # is whichever is closer to the unrounded optimum.
        scale = torch.where((new - optimum).abs() < (old - optimum).abs(), new, old)
    else:
        scale = scale.bfloat16().float()
    if radial:
        energy = residual.square().sum(-1, keepdim=True)
        if radial == "norm":
            gain = (energy / codes.square().sum(-1, keepdim=True)).sqrt()
        else:
            gain = energy / (residual * codes).sum(-1, keepdim=True)
        gain = torch.where(gain.isfinite() & (gain > 0), gain, scale)
        # Use a half-step toward the target and bound the change on unusual rows.
        scale = torch.lerp(scale, gain, 0.5).clamp(0.85 * scale, 1.15 * scale).bfloat16().float()
    codes = codes.unflatten(0, (-1, 16))
    scale = scale.unflatten(0, (-1, 16))
    if block_refit:
        mean, scale = refit_block_records(rotated, codes, mean, step, scale, block_refit)
    decoded = codes * scale
    if refit_mean:
        optimum_mean = (rotated - decoded).mean(dim=-2, keepdim=True)
        mean = (optimum_mean / step.clamp_min(1e-30)).round().clamp(-8, 7) * step
    output = x.clone()
    reconstruction = decoded + mean
    if scale_mean:
        reconstruction *= row_scale
    output[start:end] = decode_rotation(reconstruction, signs).flatten(0, 1)
    return output


def attention_metrics(q, k, v, kq, vq, start, end, query_count):
    q = q[:, -query_count:]
    q, k, v, kq, vq = (x.double() for x in (q, k, v, kq, vq))
    positions = torch.arange(k.shape[0])
    causal = positions[None, :] > positions[-query_count:, None]
    ref = (q @ k.T) / math.sqrt(k.shape[-1])
    trial = (q @ kq.T) / math.sqrt(k.shape[-1])
    ref_logp = ref.masked_fill(causal, -torch.inf).log_softmax(-1)
    trial_logp = trial.masked_fill(causal, -torch.inf).log_softmax(-1)
    ref_p, trial_p = ref_logp.exp(), trial_logp.exp()
    kl = (ref_p * (ref_logp - trial_logp).masked_fill(causal, 0)).sum(-1).mean()
    out = ref_p @ v
    output_nmse = ((trial_p @ vq - out).square().sum() / out.square().sum()).item()
    logit_mse = (trial[..., start:end] - ref[..., start:end]).square().mean().item()
    key_nmse = ((kq - k).square().sum() / k[start:end].square().sum()).item()
    value_nmse = ((vq - v).square().sum() / v[start:end].square().sum()).item()
    return key_nmse, value_nmse, logit_mse, kl.item(), output_nmse


def choose_blocks(score, group_size):
    """Choose one block in each complete group using only that group's scores."""
    count = score.numel() // group_size
    groups = score[:count * group_size].view(count, group_size)
    selected = torch.arange(count, device=score.device) * group_size + groups.argmax(-1)
    mask = torch.zeros_like(score, dtype=torch.bool)
    mask[selected] = True
    return mask


def budgeted_keys(codec, sample, signs, book, rate2, start, end, query_count, *, encoder=None):
    q, k, v = sample
    k2 = reconstruct(codec, k, 2, signs, book, start, end, encoder=encoder)
    k3 = reconstruct(codec, k, 3, signs, book, start, end, encoder=encoder)
    k2_rate2 = reconstruct(codec, k, 2, signs, rate2, start, end, encoder=encoder)
    v2 = reconstruct(codec, v, 2, signs, book, start, end, encoder=encoder)
    blocks = k[start:end].unflatten(0, (-1, 16)).double()
    source_energy = blocks.square().sum((-2, -1))
    residual_energy = (blocks - blocks.mean(-2, keepdim=True)).square().sum((-2, -1))
    error2 = (k2[start:end].unflatten(0, (-1, 16)) - blocks).square().sum((-2, -1))
    error3 = (k3[start:end].unflatten(0, (-1, 16)) - blocks).square().sum((-2, -1))
    error_rate2 = (k2_rate2[start:end].unflatten(0, (-1, 16)) - blocks).square().sum((-2, -1))

    def score_keys(label, always, alternative, mask):
        trial = always.clone()
        if mask is not None:
            trial[start:end] = torch.where(mask.repeat_interleave(16)[:, None], alternative[start:end], trial[start:end])
        metrics = attention_metrics(q, k, v, trial, v2, start, end, query_count)
        return label, metrics

    yield score_keys("K2V2", k2, None, None)
    yield score_keys("K3V2", k3, None, None)
    yield score_keys("rate2_key", k2_rate2, None, None)
    # This control pays for two K2 encodes per block. It measures how much
    # block-wise table selection can gain with this squared-error criterion.
    yield score_keys("adaptive_table_control", k2, k2_rate2, error_rate2 < error2)
    for group_size in (4, 8):
        scores = {
            "uniform": torch.zeros_like(residual_energy),
            "residual_energy": residual_energy,
            "relative_residual": residual_energy / source_energy.clamp_min(1e-30),
            "measured_k2_error": error2,
            "measured_k3_gain_control": error2 - error3,
        }
        for label, score in scores.items():
            yield score_keys(f"one_in_{group_size}_{label}", k2, k3, choose_blocks(score, group_size))
    # Restrict alternate-table use to one hard block per group, using only the
    # pre-encode residual energy to choose it. Each selected block uses K2.
    yield score_keys("one_in_8_rate2_residual", k2, k2_rate2, choose_blocks(residual_energy, 8))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--revision", required=True)
    parser.add_argument("--tokens", default=768, type=int)
    parser.add_argument("--threads", default=2, type=int)
    parser.add_argument("--local-only", action="store_true")
    parser.add_argument("--prompt", action="append", help="text file for evaluation, repeatable")
    parser.add_argument("--windows-per-prompt", default=1, type=int, help="evenly spaced disjoint windows in each file")
    parser.add_argument("--encoder", choices=("torch", "cpu-simd"), default="torch")
    variants = parser.add_mutually_exclusive_group()
    variants.add_argument("--extra", action="store_true", help="measure rotation, mean, and covariance scale variants")
    variants.add_argument("--scale-ranks", action="store_true", help="measure low-rank covariance scale variants")
    variants.add_argument("--calibration-free", action="store_true", help="measure variants that only use the sealed block")
    variants.add_argument("--scaled-mean", action="store_true", help="measure a token-scaled block mean")
    variants.add_argument("--budgeted-keys", action="store_true", help="measure bounded K3 and alternate-table allocation")
    variants.add_argument("--strict-k2v2", action="store_true", help="measure one-pass, calibration-free K2V2 variants")
    variants.add_argument("--strict-centering", action="store_true", help="measure K2V2 with locally trimmed key means")
    variants.add_argument("--block-refit", action="store_true", help="measure one-pass K2V2 block record refits")
    variants.add_argument("--regularized-refit", action="store_true", help="measure K2V2 ridge and token-centered refits")
    variants.add_argument("--relative-mean", action="store_true", help="measure K2V2 with a weighted block mean")
    variants.add_argument("--k3v3", action="store_true", help="test whether K2V2 encoder changes transfer to K3V3")
    variants.add_argument("--k3v3-factorial", action="store_true", help="compare K3V3 table and mean changes independently")
    variants.add_argument("--k3v2", action="store_true", help="compare shared and specialized K3V2 tables and key means")
    args = parser.parse_args()
    query_count, start = 32, 128
    end = (args.tokens - query_count - 256) // 16 * 16
    if end <= start:
        parser.error("use enough tokens for a sealed block, sink, recent window, and query slice")
    if min(args.windows_per_prompt, args.threads) < 1:
        parser.error("use positive window and thread counts")
    torch.set_num_threads(args.threads)
    codec = load_codec()
    encoder = make_encoder(codec, args.encoder, 4096, args.threads)
    signs, default = codec._codec_tables(128, 0, "cptc")
    tuned = rate_book()
    _, one_mad = codec._codec_tables(128, 0, "1mad")
    cases = (
        ("K2V2", 2, 2, default, default, {}, {}),
        ("K3V3", 3, 3, default, default, {}, {}),
        ("K4V4", 4, 4, default, default, {}, {}),
        ("K4V2", 4, 2, default, default, {}, {}),
        ("K3V2", 3, 2, default, default, {}, {}),
        ("K2V3", 2, 3, default, default, {}, {}),
        ("K2V4", 2, 4, default, default, {}, {}),
        ("rate2_key", 2, 2, tuned, default, {}, {}),
        ("rate2_both", 2, 2, tuned, tuned, {}, {}),
        ("1mad_both", 2, 2, one_mad, one_mad, {}, {}),
        ("fit_key", 2, 2, default, default, {"fit": True}, {}),
        ("fit_both", 2, 2, default, default, {"fit": True}, {"fit": True}),
        ("rate2_fit_both", 2, 2, tuned, tuned, {"fit": True}, {"fit": True}),
        ("std_gain_0.90_key", 2, 2, default, default, {"gain": 0.9}, {}),
        ("std_gain_1.10_key", 2, 2, default, default, {"gain": 1.1}, {}),
        ("rms_key", 2, 2, default, default, {"rms": True}, {}),
        ("exact_mean_both", 2, 2, default, default, {"exact_mean": True}, {"exact_mean": True}),
        ("query_diag_key", 2, 2, default, default, None, {}),
        ("query_diag_fit_key", 2, 2, default, default, None, {}),
    )
    if args.extra:
        cases = (
            cases[0],
            ("refit_mean_key", 2, 2, default, default, {"refit_mean": True}, {}),
            ("refit_mean_both", 2, 2, default, default, {"refit_mean": True}, {"refit_mean": True}),
            ("full_covariance_fit_key", 2, 2, default, default, None, {}),
            ("pre_sign_both", 2, 2, default, default, {"pre_sign": True}, {"pre_sign": True}),
            ("selected_seed_both", 2, 2, default, default, {}, {}),
        )
    ranks = (1, 2, 4, 8, 16)
    if args.scale_ranks:
        cases = (
            cases[0],
            ("full_covariance_fit_key", 2, 2, default, default, None, {}),
            *((f"rank_{rank}_fit_key", 2, 2, default, default, None, {}) for rank in ranks),
            ("rate2_rank4_fit_key", 2, 2, tuned, tuned, None, {}),
        )
    if args.calibration_free:
        cases = (
            cases[0],
            ("rate2_key", 2, 2, tuned, default, {}, {}),
            ("rate2_value", 2, 2, default, tuned, {}, {}),
            ("rate2_both", 2, 2, tuned, tuned, {}, {}),
            ("mean_clip_key", 2, 2, default, default, {"optimize_mean": True}, {}),
            ("two_sided_key", 2, 2, default, default, {"two_sided": True}, {}),
            ("two_sided_and_rate2", 2, 2, tuned, tuned, {"two_sided": True}, {}),
            ("norm_key", 2, 2, default, default, {"radial": "norm"}, {}),
            ("projection_key", 2, 2, default, default, {"radial": "projection"}, {}),
            ("projection_and_rate2", 2, 2, tuned, tuned, {"radial": "projection"}, {}),
            ("mean_clip_and_rate2", 2, 2, tuned, tuned, {"optimize_mean": True}, {}),
        )
    if args.scaled_mean:
        cases = (
            cases[0],
            ("scaled_mean_key", 2, 2, default, default, {"scale_mean": True}, {}),
            ("scaled_mean_and_rate2", 2, 2, tuned, tuned, {"scale_mean": True}, {}),
            ("scaled_mean_clip_key", 2, 2, default, default, {"scale_mean": True, "optimize_mean": True}, {}),
        )
    if args.strict_k2v2:
        mixture = rate_book("gaussian_mixture")
        laplace = rate_book("laplace")
        cases = (
            cases[0],
            ("K3V3_reference", 3, 3, default, default, {}, {}),
            ("K4V4_reference", 4, 4, default, default, {}, {}),
            ("rate2_gaussian", 2, 2, tuned, tuned, {}, {}),
            ("rate2_mixture", 2, 2, mixture, mixture, {}, {}),
            ("rate2_laplace", 2, 2, laplace, laplace, {}, {}),
            ("rate2_gaussian_mean", 2, 2, tuned, tuned, {"optimize_mean": True}, {}),
            ("rate2_mixture_mean", 2, 2, mixture, mixture, {"optimize_mean": True}, {}),
            ("rate2_gaussian_peak", 2, 2, tuned, tuned, {"peak_floor": True}, {}),
            ("rate2_mixture_peak", 2, 2, mixture, mixture, {"peak_floor": True}, {}),
            ("rate2_gaussian_stored_scale", 2, 2, tuned, tuned, {"stored_scale": True}, {}),
        )
    if args.strict_centering:
        cases = (
            cases[0],
            ("trimmed_mean_key", 2, 2, default, default, {"trim_mean": True}, {}),
            ("rate2_trimmed_mean_key", 2, 2, tuned, tuned, {"trim_mean": True}, {}),
            ("rate2_trimmed_mean_and_clip_key", 2, 2, tuned, tuned, {"trim_mean": True, "optimize_mean": True}, {}),
        )
    if args.block_refit or args.regularized_refit:
        clips = {"optimize_mean": True}
        joint = {"block_refit": "joint"}
        cases = (
            cases[0],
            ("rate2_gaussian", 2, 2, tuned, tuned, {}, {}),
            ("rate2_gaussian_mean", 2, 2, tuned, tuned, clips, {}),
            ("rate2_joint_key", 2, 2, tuned, tuned, joint, {}),
            ("rate2_mean_joint_key", 2, 2, tuned, tuned, {**clips, **joint}, {}),
            ("rate2_mean_joint_both", 2, 2, tuned, tuned, {**clips, **joint}, joint),
            ("rate2_mean_joint_codes_key", 2, 2, tuned, tuned, {**clips, "block_refit": "joint_codes"}, {}),
            ("rate2_mean_local_scales", 2, 2, tuned, tuned, {**clips, "block_refit": "local_scales"}, {}),
            ("rate2_mean_local_joint", 2, 2, tuned, tuned, {**clips, "block_refit": "local_joint"}, {}),
            ("rate2_mean_gram_scales", 2, 2, tuned, tuned, {**clips, "block_refit": "gram_scales"}, {}),
        )
        if args.regularized_refit:
            cases = (
                cases[0], cases[2],
                ("rate2_mean_ridge_key", 2, 2, tuned, tuned, {**clips, "block_refit": "ridge_joint"}, {}),
                ("rate2_mean_centered_key", 2, 2, tuned, tuned, {**clips, "block_refit": "centered_joint"}, {}),
            )
    calibration_free = (
        args.calibration_free or args.scaled_mean or args.budgeted_keys or args.strict_k2v2 or args.strict_centering
        or args.block_refit or args.regularized_refit or args.relative_mean or args.k3v3 or args.k3v3_factorial or args.k3v2
    )
    if args.k3v3 or args.k3v3_factorial:
        cases = tuple(
            (label, kb, vb, book, book, options, {})
            for label, kb, vb, book, options in k3v3_cases(default, factorial=args.k3v3_factorial)
        )
    if args.k3v2:
        cases = k3v2_cases(default, one_mad)
    if args.relative_mean:
        clips = {"optimize_mean": True}
        relative = {**clips, "relative_mean": True}
        cases = (
            cases[0],
            ("rate2_gaussian_mean", 2, 2, tuned, tuned, clips, {}),
            ("rate2_relative_mean_key", 2, 2, tuned, tuned, relative, {}),
            ("rate2_relative_mean_ridge_key", 2, 2, tuned, tuned, {**relative, "block_refit": "ridge_joint"}, {}),
        )
    holdout = args.prompt or HOLDOUT
    captures = qwen_captures(
        holdout, args.tokens, args.revision, args.local_only, args.windows_per_prompt,
        calibration_text=None if calibration_free else TRAIN,
    )
    train = {} if calibration_free else next(captures)[1]
    query_diag = {}
    full_covariance = {}
    low_rank = {}
    selected_signs = {}
    for layer, (q, k, v) in train.items():
        rotated_q = codec._unrotate(q.clone(), signs).flatten(0, 1)
        diagonal = rotated_q.square().mean(0)
        query_diag[layer] = 0.5 + 0.5 * diagonal / diagonal.mean()
        full_covariance[layer] = 0.8 * (rotated_q.T @ rotated_q) / (rotated_q.shape[0] * diagonal.mean())
        full_covariance[layer].diagonal().add_(0.2)
        if args.scale_ranks:
            eigenvalues, eigenvectors = torch.linalg.eigh(full_covariance[layer].double())
            low_rank[layer] = {}
            for rank in ranks:
                tail = eigenvalues[:-rank].mean()
                vectors = eigenvectors[:, -rank:]
                basis = vectors * (eigenvalues[-rank:] - tail).sqrt()
                low_rank[layer][rank] = (float(tail), basis.float())
        if args.extra:
            candidates = []
            for seed in range(5):
                candidate, _ = codec._codec_tables(128, seed, "cptc")
                key = reconstruct(codec, k, 2, candidate, default, start, end, encoder=encoder)
                kl = attention_metrics(q, k, v, key, v, start, end, query_count)[3]
                candidates.append((kl, seed, candidate))
            _, seed, selected_signs[layer] = min(candidates)
            print(f"Layer {layer} selected seed {seed}", file=sys.stderr)

    print("prompt,layer,mode,key_nmse,value_nmse,logit_mse,attention_kl,output_nmse", flush=True)
    for path, sample in captures:
        for layer, (q, k, v) in sample.items():
            if args.budgeted_keys:
                for label, metrics in budgeted_keys(
                    codec, (q, k, v), signs, default, tuned, start, end, query_count, encoder=encoder,
                ):
                    print(f"{path},{layer},{label}," + ",".join(f"{value:.9g}" for value in metrics), flush=True)
                continue
            cache = {"k": {}, "v": {}}
            for label, kb, vb, kbook, vbook, key_options, value_options in cases:
                if key_options is None:
                    if label == "full_covariance_fit_key":
                        key_options = {"scale_covariance": full_covariance[layer]}
                    elif label.startswith("rank_"):
                        rank = int(label.split("_")[1])
                        key_options = {"scale_factor": low_rank[layer][rank]}
                    elif label == "rate2_rank4_fit_key":
                        key_options = {"scale_factor": low_rank[layer][4]}
                    else:
                        key_options = {"weights": query_diag[layer], "fit": label == "query_diag_fit_key"}
                trial_signs = selected_signs[layer] if label == "selected_seed_both" else signs
                for name, x, bits, book, options in (
                    ("k", k, kb, kbook, key_options), ("v", v, vb, vbook, value_options),
                ):
                    key = (bits, id(book), id(trial_signs), tuple(sorted(options.items())))
                    if key not in cache[name]:
                        cache[name][key] = reconstruct(codec, x, bits, trial_signs, book, start, end, encoder=encoder, **options)
                    if name == "k":
                        kq = cache[name][key]
                    else:
                        vq = cache[name][key]
                metrics = attention_metrics(q, k, v, kq, vq, start, end, query_count)
                print(f"{path},{layer},{label}," + ",".join(f"{value:.9g}" for value in metrics), flush=True)


if __name__ == "__main__":
    main()
