"""Screen checkpoint-only RoPE-pair key preconditioners against shared rate-2."""
import argparse
import csv
import sys

import torch
from benchmark_sealkv_codec import (
    HOLDOUT,
    MODEL,
    attn_metrics,
    load_codec,
    make_encoder,
    qwen_captures,
    rate_book,
    reconstruct,
)
from benchmark_sealkv_long_context import capture_first_layer
from huggingface_hub import hf_hub_download
from safetensors import safe_open


def normalize(scale):
    return (scale / scale.log().mean().exp()).clamp(0.5, 2)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--head", type=int, default=0)
    parser.add_argument("--revision", default="c1899de289a04d12100db370d81485cdf75e47ca")
    parser.add_argument("--corpus-ref", default="dce130c")
    parser.add_argument("--short", action="store_true", help="screen layers 0, 13 and 27 on six documents")
    parser.add_argument("--expanded", action="store_true", help="sample every KV head in seven layers at two windows per source")
    args = parser.parse_args()
    torch.set_num_threads(4)
    lengths = (32768, 65536, 131072)
    codec = load_codec()
    encode = make_encoder(codec, "cpu-simd", 4096, 4)
    signs, stock = codec._codec_tables(128, 0, "cptc")
    shared = rate_book()
    checkpoint = hf_hub_download(MODEL, "model.safetensors", revision=args.revision, local_files_only=True)
    with safe_open(checkpoint, framework="pt") as weights:
        def gains(layer, name):
            gain = weights.get_tensor(f"model.layers.{layer}.self_attn.{name}_norm.weight").float()
            return gain.reshape(2, -1).square().mean(0).sqrt().repeat(2).clamp_min(1e-6)

        writer = csv.writer(sys.stdout)
        if args.expanded:
            layers = (0, 4, 9, 13, 18, 23, 27)
            prompts = (*HOLDOUT, "gptqmodel/utils/sealkv_cuda.py", "AGENTS.md", "docs/weight-loader.md",
                       "docs/sealkv-k2v2-research.md", "gptqmodel/utils/sealkv_mlx.py")
            scales = {layer: normalize((gains(layer, "q") / gains(layer, "k")).sqrt()) for layer in layers}
            writer.writerow(("window", "layer", "head", "encoder", "kl", "output_nmse"))
            for window, samples in qwen_captures(prompts, 768, args.revision, True, windows=2, all_head_layers=layers):
                for (layer, head), (q, k, v) in samples.items():
                    for table, modes in ((stock, ("stock",)), (shared, ("shared", "balanced"))):
                        vt = reconstruct(codec, v, 2, signs, table, 128, 480, encoder=encode)
                        for mode in modes:
                            scale = scales[layer] if mode == "balanced" else 1.0
                            kt = reconstruct(codec, k * scale, 2, signs, table, 128, 480, encoder=encode)
                            kt[128:480] /= scale
                            kt[:128], kt[480:] = k[:128], k[480:]
                            metrics = attn_metrics(q, k, v, kt, vt, 128, 480, 32)
                            writer.writerow((window, layer, head, mode, *metrics[-2:]))
                sys.stdout.flush()
            return
        if args.short:
            writer.writerow(("prompt", "layer", "encoder", "kl", "output_nmse"))
            prompts = (*HOLDOUT, "gptqmodel/utils/sealkv_cuda.py", "AGENTS.md", "docs/weight-loader.md")
            for prompt, samples in qwen_captures(prompts, 768, args.revision, True):
                for layer, (q, k, v) in samples.items():
                    for mode, table in (("stock", stock), ("shared", shared), ("balanced", shared)):
                        scale = torch.ones_like(k[0]) if mode != "balanced" else (gains(layer, "q") / gains(layer, "k")).sqrt()
                        scale = normalize(scale)
                        def short_replay(x):
                            return reconstruct(codec, x, 2, signs, table, 128, 480, encoder=encode)
                        kt = k.clone()
                        kt[128:480] = short_replay(k * scale)[128:480] / scale
                        metrics = attn_metrics(q, k, v, kt, short_replay(v), 128, 480, 32)
                        writer.writerow((prompt, layer, mode, *metrics[-2:]))
            return
        q_gain, k_gain = gains(0, "q"), gains(0, "k")

    q, k, v = capture_first_layer(max(lengths), args.revision, True, args.head, args.corpus_ref)
    start, end = 128, max(lengths) - 288

    def replay(x, table):
        return reconstruct(codec, x, 2, signs, table, start, end, encoder=encode)

    writer = csv.writer(sys.stdout)
    writer.writerow(("head", "context", "encoder", "key_nmse", "value_nmse", "logit_mse", "kl", "output_nmse"))
    for table, modes in ((stock, ["stock"]), (shared, ["shared", "query", "balanced"])):
        vhat = replay(v, table)
        for mode in modes:
            scale = torch.ones_like(q_gain)
            if mode == "query":
                scale = q_gain.sqrt()
            if mode == "balanced":
                scale = (q_gain / k_gain).sqrt()
            scale = normalize(scale)
            khat = replay(k * scale, table) / scale
            for length in lengths:
                stop = length - 288
                kt, vt = k[:length].clone(), v[:length].clone()
                kt[start:stop], vt[start:stop] = khat[start:stop], vhat[start:stop]
                metrics = attn_metrics(q[:, :length], k[:length], v[:length], kt, vt, start, stop, 32)
                writer.writerow((args.head, length, mode, *metrics))
                sys.stdout.flush()


if __name__ == "__main__":
    main()
