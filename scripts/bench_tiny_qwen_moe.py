# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0
"""Compare eager and optimized tiny MoE inference with seeded synthetic weights."""

import argparse
import gc
import time

import torch

from gptqmodel import KVBitsConfig, OptimizationConfig, QuantizeConfig, SealKVConfig
from gptqmodel.models.definitions.qwen3_moe import Qwen3MoeQModel
from gptqmodel.models.definitions.qwen4 import Qwen4MoeTextQModel
from gptqmodel.models.fusion import ContinuousProjections
from gptqmodel.models.ports.native.qwen3_moe.configuration_qwen3_moe import Qwen3MoeConfig
from gptqmodel.models.ports.native.qwen3_moe.modeling_qwen3_moe import Qwen3MoeForCausalLM
from gptqmodel.models.ports.qwen4.decode_graph import Qwen4DecodeGraph
from gptqmodel.models.ports.qwen4_moe import Qwen4MoeForCausalLM, Qwen4MoeTextConfig
from gptqmodel.models.ports.runtime.moe import decode_experts
from gptqmodel.nn_modules.qlinear.torch import TorchLinear
from gptqmodel.quantization import FORMAT
from gptqmodel_nfx.nf12.nn import NF12Embedding, NF12Linear
from gptqmodel_torch import BatchConfig, KVCacheConfig


@torch.inference_mode(False)
def build(qwen3):
    torch.manual_seed(101)
    opts = {
        "vocab_size": 1024,
        "hidden_size": 512,
        "num_attention_heads": 8,
        "num_key_value_heads": 2,
        "head_dim": 64,
        "num_experts": 4,
        "num_experts_per_tok": 2,
        "moe_intermediate_size": 128,
        "max_position_embeddings": 40960,
        "tie_word_embeddings": False,
    }
    if qwen3:
        model = Qwen3MoeForCausalLM(Qwen3MoeConfig(**opts, num_hidden_layers=2, intermediate_size=512))
    else:
        model = Qwen4MoeForCausalLM(
            Qwen4MoeTextConfig(
                **opts,
                num_hidden_layers=3,
                layer_types=["linear_attention", "linear_attention", "indexed_attention"],
                linear_num_key_heads=2,
                linear_num_value_heads=4,
                linear_conv_kernel_dim=2,
                hc_count=2,
                hc_lowrank=8,
                indexer_n_heads=2,
                indexer_kv_heads=1,
                indexer_budget=4,
                indexer_compress_ratio=2,
                eos_token_id=2,
                pad_token_id=0,
                rope_parameters={
                    "rope_type": "default",
                    "rope_theta": 10000.0,
                    "partial_rotary_factor": 0.5,
                    "mrope_section": [1, 1, 0],
                },
                ple_embed_dim=16,
                ple_conv_kernel_size=2,
                heads_per_ngram=2,
                ngram_vocab_size_base=48,
                ngram_size=3,
                make_ngram_vocab_size_divisible_by=8,
                split_ngram_parts=1,
                shared_expert_intermediate_size=128,
                linear_key_head_dim=64,
                linear_value_head_dim=64,
                indexer_head_dim=64,
                ple_layer_ids=[],
            )
        )
    model.bfloat16().eval()
    for layer in model.model.layers:
        if not hasattr(layer, "self_attn"):
            continue
        for name in ["q", "k", "v", "out"]:
            mod = getattr(layer.self_attn, name)
            k, n = mod.in_features, mod.out_features
            quant = TorchLinear(
                bits=4,
                group_size=128,
                sym=True,
                desc_act=False,
                in_features=k,
                out_features=n,
                bias=False,
                register_buffers=True,
                dtype=torch.bfloat16,
                format=FORMAT.GPTQ_V2,
            )
            scales = torch.full((n, k // 128), 1 / 128, dtype=torch.bfloat16)
            quant.pack_block(
                mod, scales, torch.full_like(scales, 8).float(), torch.arange(k, dtype=torch.int32) // 128
            )
            quant._init_wf_unsqueeze_buffers()
            setattr(layer.self_attn, name, quant.eval())
    model.cuda()
    wrapper = (Qwen3MoeQModel if qwen3 else Qwen4MoeTextQModel)(
        model, quantized=True, quantization=QuantizeConfig(bits=4, group_size=128, sym=True), fusion_enabled=False
    )
    model.set_experts_implementation("grouped_mm")
    return wrapper


@torch.inference_mode()
def benchmark(qwen3, batch, prompt_length, steps, compact_kv=True):
    if not qwen3:
        print("Qwen4 compact_kv", compact_kv, flush=True)
    wrapper = build(qwen3)
    model = wrapper.model
    model.set_input_embeddings(NF12Embedding.from_embedding(model.get_input_embeddings()).eval())
    model.set_output_embeddings(NF12Linear.from_linear(model.get_output_embeddings()).eval())
    ids = torch.randint(3, 1024, (batch, prompt_length), device="cuda")

    def start():
        torch.cuda.synchronize()
        torch.cuda.reset_peak_memory_stats()
        return time.perf_counter()

    def stop(t, count):
        torch.cuda.synchronize()
        return round(count / (time.perf_counter() - t), 1), round(torch.cuda.max_memory_allocated() / 1048576, 1)

    def run(optimized):
        policy = OptimizationConfig(
            fusion=optimized,
            trace_fusion=optimized,
            compile_decode=optimized,
            compile_prefill=optimized,
            mode="reduce-overhead" if optimized else None,
        )
        wrapper.optimize(policy)
        print("PLAN", wrapper.execution_plan().routes, flush=True)
        chunk = 1024
        if qwen3:
            kv = KVCacheConfig(
                backend="paged",
                tokens_per_page=4096,
                radix=None,
                attn="gather",
                quantization=SealKVConfig(bits=KVBitsConfig(4, 4)),
            )
            dispatch = wrapper.continuous_dispatch(
                batching=BatchConfig(batch=batch),
                prefill_chunk_size=chunk,
                prefill_graph=optimized,
                decode_graph=optimized,
                kv=kv,
            )
        else:
            runner = ContinuousProjections(policy)
            runner.prefill_width = batch * 128
            graph = (
                Qwen4DecodeGraph(model, runner, batch, prompt_length + steps, compact_kv=compact_kv)
                if optimized
                else None
            )

        def measure(inputs, decode_steps):
            length = inputs.shape[1]
            if qwen3:
                for i, t in enumerate(inputs.tolist()):
                    dispatch.submit(i, t, max_new_tokens=decode_steps + 1)
                t = start()
                while not (events := dispatch.step()):
                    pass
                assert len(events) == batch
                p = stop(t, batch * length)
                out = [events]
                t = start()
                for _ in range(decode_steps):
                    out.append(dispatch.step())
                rate = stop(t, batch * decode_steps)
                assert all(len(e) == batch for e in out)
                return p, rate, torch.tensor([[v for _, v, _ in e] for e in out])
            t = start()
            if graph:
                out = [graph.prefill(inputs)]
            else:
                cache = None
                with runner(True, batch * 128):
                    for part in inputs.split(128, dim=1):
                        r = model(input_ids=part, cache=cache, use_cache=True, logits_to_keep=1)
                        cache = r.cache
                out = [r.logits[:, -1].argmax(-1)]
            p = stop(t, batch * length)
            t = start()
            if graph:
                generated = graph.decode(out[0], decode_steps)
                rate = stop(t, batch * decode_steps)
                return p, rate, torch.cat((out[0][None], generated)).cpu()
            with runner(False, batch), decode_experts(model.config):
                for _ in range(decode_steps):
                    r = model(input_ids=out[-1][:, None], cache=r.cache, use_cache=True, logits_to_keep=1)
                    out.append(r.logits[:, -1].argmax(-1))
            rate = stop(t, batch * decode_steps)
            return p, rate, torch.stack(out).cpu()

        def stats():
            if qwen3:
                return dispatch.graph_stats()
            if graph:
                return graph.workspace.captures, graph.workspace.replays, len(runner.prefill_regions)
            return 0, 0, 0

        measure(ids[:, :4096] if qwen3 else ids[:, :512], 4)
        warm = stats()

        def captures():
            if qwen3:
                return {name: item["captures"] for name, item in stats().items()}
            return stats()[0], len(runner.prefill_regions)

        before = captures()
        print("WARM", warm, flush=True)
        p, r, out = measure(ids, steps)
        assert captures() == before, "Capture during measured run"
        if optimized:
            if qwen3:
                assert stats()["decode"]["replays"] - warm["decode"]["replays"] == steps
            else:
                assert graph.workspace.replays - warm[1] == steps
        print(
            "optimized", optimized, "prefill (tok/s, MiB)", p, "decode (tok/s, MiB)", r, "graphs", stats(), flush=True
        )
        return out

    ref = run(False)
    gc.collect()
    torch.cuda.empty_cache()
    actual = run(True)
    print("AGREE", int((ref == actual).sum()), ref.numel(), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("model", choices=["qwen3", "qwen4"])
    parser.add_argument("--batch", type=int, default=4, choices=range(1, 9))
    parser.add_argument("--prompt", type=int, default=32768)
    parser.add_argument("--steps", type=int, default=256)
    parser.add_argument(
        "--compact-kv",
        action=argparse.BooleanOptionalAction,
        help="Gather selected Qwen4 rows before SDPA (default enabled)",
    )
    args = parser.parse_args()
    if args.compact_kv is not None and args.model != "qwen4":
        parser.error("--compact-kv is specific to Qwen4")
    if args.prompt < 4096 or args.prompt % 4096 or args.steps < 1 or args.prompt + args.steps > 40960:
        parser.error("Use full 4096-token pages, positive decode steps and at most 40960 total tokens")
    benchmark(args.model == "qwen3", args.batch, args.prompt, args.steps, args.compact_kv is not False)
