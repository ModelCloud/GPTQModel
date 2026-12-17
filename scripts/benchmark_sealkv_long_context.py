# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0
"""Replay one real Qwen3 layer-0 KV head with 32K, 64K and 128K causal histories."""

import argparse
import subprocess
from pathlib import Path

import torch
import torch.nn.functional as F
from benchmark_sealkv_codec import (
    MODEL,
    ROOT,
    attention_metrics,
    k3v2_cases,
    k3v3_cases,
    load_codec,
    make_encoder,
    rate_book,
    reconstruct,
)


def corpus_documents(corpus_ref, text_file):
    if text_file is not None:
        yield text_file.read_text()
        return
    if corpus_ref is None:
        for path in sorted((ROOT / "docs").rglob("*.md")):
            yield path.read_text()
        return
    files = subprocess.check_output(["git", "ls-tree", "-r", "--name-only", corpus_ref, "docs"], cwd=ROOT, text=True)
    for path in sorted(Path(name) for name in files.splitlines() if name.endswith(".md")):
        yield subprocess.check_output(["git", "show", f"{corpus_ref}:{path.as_posix()}"], cwd=ROOT, text=True)


@torch.inference_mode()
def capture_first_layer(length, revision, local_only, head, corpus_ref, text_file=None):
    from gptqmodel.models.ports.native.auto import AutoConfig, NativeForCausalLM
    from gptqmodel_torch.nn import apply_rotary_pos_emb
    from gptqmodel_torch.tokenization._framework import AutoTokenizer

    tokenizer = AutoTokenizer.from_pretrained(MODEL, revision=revision, local_files_only=local_only)
    config = AutoConfig.from_pretrained(MODEL, revision=revision, local_files_only=local_only)
    config.max_position_embeddings = 131072
    config.rope_parameters = {
        **config.rope_parameters,
        "rope_type": "yarn",
        "factor": 4.0,
        "original_max_position_embeddings": 32768,
    }
    model = NativeForCausalLM.from_pretrained(
        MODEL, config=config, revision=revision, local_files_only=local_only, dtype=torch.bfloat16,
    ).eval().model
    first = model.layers[0]
    attention = first.self_attn
    dim = attention.head_dim
    group = attention.num_key_value_groups
    if not 0 <= head < config.num_key_value_heads:
        raise ValueError("KV head is out of range")

    ids = []
    for document in corpus_documents(corpus_ref, text_file):
        ids.extend(tokenizer.encode(document, add_special_tokens=False, verbose=False))
        if len(ids) >= length:
            break
    if len(ids) < length:
        raise ValueError(f"The evaluation corpus supplied {len(ids)} of {length} requested tokens")
    tokens = torch.tensor(ids[:length])[None, :]
    queries, keys, values = [], [], []

    def project(hidden, linear, offset, heads):
        columns = slice(offset * dim, (offset + heads) * dim)
        bias = None if linear.bias is None else linear.bias[columns]
        return F.linear(hidden, linear.weight[columns], bias).unflatten(-1, (heads, dim))

    for start in range(0, length, 4096):
        chunk = tokens[:, start:start + 4096]
        hidden = first.input_layernorm(model.token_embedding(chunk))
        q = attention.q_norm(project(hidden, attention.q, head * group, group)).transpose(1, 2)
        k = attention.k_norm(project(hidden, attention.k, head, 1)).transpose(1, 2)
        v = project(hidden, attention.v, head, 1)
        positions = torch.arange(start, start + chunk.shape[1])[None, :]
        q, k = apply_rotary_pos_emb(q, k, *model.rotary_emb(hidden, positions))
        queries.append(q[0])
        keys.append(k[0, 0])
        values.append(v[0, :, 0])
    return torch.cat(queries, dim=1), torch.cat(keys).float(), torch.cat(values).float()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--revision", required=True)
    parser.add_argument("--contexts", type=int, nargs="+", default=[32768, 65536, 131072])
    parser.add_argument("--head", type=int, default=0)
    parser.add_argument("--encoder", choices=("torch", "mlx", "cpu-simd"), default="torch")
    parser.add_argument("--batch-rows", type=int, default=4096)
    parser.add_argument("--threads", type=int, default=2)
    parser.add_argument("--local-only", action="store_true")
    modes = parser.add_mutually_exclusive_group()
    modes.add_argument("--k3v3", action="store_true", help="test whether K2V2 encoder changes transfer to K3V3")
    modes.add_argument("--k3v3-factorial", action="store_true", help="compare K3V3 table and mean changes independently")
    modes.add_argument("--k3v2", action="store_true", help="compare shared and specialized K3V2 tables and key means")
    corpus = parser.add_mutually_exclusive_group()
    corpus.add_argument("--corpus-ref", help="read docs at a fixed git revision for reproducibility")
    corpus.add_argument("--text-file", type=Path, help="use a UTF-8 evaluation corpus instead of repository docs")
    args = parser.parse_args()
    if min(args.contexts) < 432 or max(args.contexts) > 131072 or min(args.batch_rows, args.threads) < 1:
        parser.error("contexts must be 432 to 131072 tokens, with positive batch size and thread count")
    torch.set_num_threads(args.threads)
    codec = load_codec()
    encoder = make_encoder(codec, args.encoder, args.batch_rows, args.threads)
    signs, default = codec._codec_tables(128, 0, "cptc")
    rate2 = rate_book()
    q, k, v = capture_first_layer(max(args.contexts), args.revision, args.local_only, args.head, args.corpus_ref, args.text_file)
    sink, queries, window = 128, 32, 256
    end = (max(args.contexts) - queries - window) // 16 * 16
    cases = (
        ("K2V2", 2, 2, default, {}),
        ("K3V2_reference", 3, 2, default, {}),
        ("K3V3_reference", 3, 3, default, {}),
        ("K4V4_reference", 4, 4, default, {}),
        ("rate2_gaussian", 2, 2, rate2, {}),
        ("rate2_gaussian_mean", 2, 2, rate2, {"optimize_mean": True}),
        ("rate2_mean_joint_key", 2, 2, rate2, {"optimize_mean": True, "block_refit": "joint"}),
        ("rate2_mean_ridge_key", 2, 2, rate2, {"optimize_mean": True, "block_refit": "ridge_joint"}),
        ("rate2_mean_local_scales", 2, 2, rate2, {"optimize_mean": True, "block_refit": "local_scales"}),
    )
    if args.k3v3 or args.k3v3_factorial:
        cases = k3v3_cases(default, factorial=args.k3v3_factorial)
    if args.k3v2:
        _, one_mad = codec._codec_tables(128, 0, "1mad")
        variants = k3v2_cases(default, one_mad)
    else:
        variants = tuple((label, kb, vb, book, book, key_options, {}) for label, kb, vb, book, key_options in cases)
    previous_key_variant = None
    value_cache = {}
    print("context,kv_head,mode,key_nmse,value_nmse,logit_mse,attention_kl,output_nmse", flush=True)
    for label, key_bits, value_bits, key_book, value_book, key_options, value_options in variants:
        key_variant = (key_bits, id(key_book), tuple(sorted(key_options.items())))
        value_variant = (value_bits, id(value_book), tuple(sorted(value_options.items())))
        if key_variant != previous_key_variant:
            kq = reconstruct(codec, k, key_bits, signs, key_book, sink, end, encoder=encoder, **key_options)
            previous_key_variant = key_variant
        if value_variant not in value_cache:
            value_cache[value_variant] = reconstruct(
                codec, v, value_bits, signs, value_book, sink, end, encoder=encoder, **value_options,
            )
        for length in args.contexts:
            sealed_end = (length - queries - window) // 16 * 16
            trial_k, trial_v = k[:length].clone(), v[:length].clone()
            trial_k[sink:sealed_end] = kq[sink:sealed_end]
            trial_v[sink:sealed_end] = value_cache[value_variant][sink:sealed_end]
            metrics = attention_metrics(q[:, :length], k[:length], v[:length], trial_k, trial_v, sink, sealed_end, queries)
            print(f"{length},{args.head},{label}," + ",".join(f"{value:.9g}" for value in metrics), flush=True)


if __name__ == "__main__":
    main()
