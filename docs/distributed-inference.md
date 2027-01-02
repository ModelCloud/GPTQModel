# Distributed decoder inference

Use one `DistributedConfig(mode="tensor", size=2)` for two-way tensor parallelism. Combine configurations in a tuple to use more than one mode. Each mode can occur once. The product of the sizes must equal the number of processes. Omitted modes have size one. Omitting `distributed` keeps the existing loader.

## Launch

Save this example as `parallel.py` and run `torchrun --standalone --nproc-per-node=8 parallel.py /path/to/Llama-3.2-1B-Instruct` on one CUDA host. Use a local safetensors checkpoint with its config.

```python
import sys
import torch
from gptqmodel import DistributedConfig, DtypeConfig, GPTQModel

modes = (
    DistributedConfig(mode="data", size=2),
    DistributedConfig(mode="tensor", size=2),
    DistributedConfig(mode="pipeline", size=2),
)
with GPTQModel.load(sys.argv[1], distributed=modes,
                    dtypes=DtypeConfig(compute=torch.bfloat16)) as engine:
    print(engine.rank_report())
    ids = torch.tensor([[1, 2, 3], [1, 5, 6], [1, 7, 8]])
    tokens = engine.generate(ids, max_new_tokens=16, microbatch_size=1)
    if engine.context.topology.rank == 0:
        print(tokens.tolist())
```

Call collective methods in the same order on all ranks. Pass the same unpadded integer batch and generation options everywhere. Generation returns the prompt and continuation in original row order on every rank. Use `engine.forward(ids)` for last-token FP32 logits. Setting temperature above zero enables seeded sampling. With EOS configured, fixed-size generation pads finished rows to the requested length.

## Execution and ownership

Before distributed loading, each process using the regular local loader owned the complete decoder.

```mermaid
flowchart LR
    C[Checkpoint] --> M[Local model]
    M --> D[All decoder layers and KV]
    D --> L[Logits and sampling]
```

With distributed loading, each replica owns a subset of requests. Each pipeline stage keeps its local layers and cache. Tensor ranks within a stage reduce partial outputs before adding bias.

```mermaid
flowchart LR
    R[Requests] --> A[Replica 0]
    R --> B[Replica 1]
    A --> S[First stage with local tensor shards]
    B --> T[First stage with local tensor shards]
    S -->|Hidden states| U[Final stage and head]
    T -->|Hidden states| V[Final stage and head]
    U -->|Token IDs| A
    V -->|Token IDs| B
    U --> O[Ordered results]
    V --> O
```

- **Data** distributes fixed batches by strided row index. For variable prompts use the scheduler below. Each replica has its own KV and RNG state.
- **Tensor** splits query and gated projections by output channel and attention output and down projections by input channel. Whole KV heads are shared across ranks for supported GQA and MQA shapes. The embedding and output head remain replicated within their respective stages. One rank samples for the replica.
- **Pipeline** assigns contiguous layers by count, giving earlier stages any remainder. The first stage embeds tokens and the last applies the final norm and output projection. Each endpoint loads its copy of tied weights when split. Use microbatches for independent requests. Pipeline sends require matching shape, activation dtype and call order.

Use `gptqmodel.distributed.resolve_inference_plan(model, topology)` with a native meta model and `ParallelTopology.from_config(modes, world_size=8, rank=0)` before allocating weights. Inspect `engine.plan` after loading. The rank report deduplicates model storage and gives logical dense KV and pipeline send bytes per local token. Those estimates exclude cache compression, allocator overhead, collective traffic and graph workspaces.

## Continuous requests

Inside the engine context, submit and cancel on global rank zero. All ranks participate in the loop.

```python
from gptqmodel import DistributedScheduler

queue = DistributedScheduler(engine, max_batch_size=4, max_cache_tokens=8192)
if engine.context.topology.rank == 0:
    queue.submit("first", [1, 2, 3], max_new_tokens=12)
    queue.submit("second", [1, 4], max_new_tokens=6, temperature=0.7, seed=7)
while queue.running():
    for request_id, token in queue.step().items():
        print(request_id, token)
```

Each replica reserves logical prompt and generation capacity. Requests stay assigned to one replica. Rank zero may call `queue.cancel(request_id)` or submit more work between ticks. Replicas synchronize each tick. Different lengths or temperatures can require separate forwards.

## Supported paths and limits

- Dense checkpoint streaming supports native Llama, Qwen3 and Qwen3 MoE with split expert weights. The loader partitions on meta and fills local weights, including fused expert banks. The loader can read a full source tensor on CPU when taking a strided column slice.
- Explicit `backend=BACKEND.GPTQ_TORCH` supports direct Llama and Qwen3 GPTQ INT4 slices with symmetric aligned groups, int32 packing, canonical indices, no activation order and an unpacked head. Automatic packed loading, including Marlin, initially needs the complete checkpoint to fit per GPU. NF12 validation covers projection sharding and escape indices.
- Dense gated MLP fusion and separate prefill and decode CUDA graphs are opt-in via `OptimizationConfig(fusion=True, compile_prefill=True, compile_decode=True, backend="cudagraphs")` from `gptqmodel.models.execution`. Each phase captures one local shape per layer. Other shapes run eagerly. KV writes, reductions, sampling and stage transport stay outside the graphs.
- The default cache is dynamic. For SealKV use `KVCacheConfig(backend="paged", tokens_per_page=4096, quantization=SealKVConfig())` from `gptqmodel_torch.kv_policy` as the `kv` argument. This path requires SM80+ CUDA, BF16 SDPA, head width 64, uniform full attention, one contiguous prefill and single-token decode.
- The pipeline rejects shared or recurrent cache dependencies. There is no automatic cost balancing, independent replica clock, rank restart or cross-node validation. A failing rank can interrupt the job. Use a launcher timeout and restart the group.

## Validation

On one eight-GPU NVIDIA host, Llama 3.2 1B Instruct FP32 SDPA matched the unsharded reference on all 32 generated tokens in each row. Four prompts contained 32 tokens each, followed by eight greedy tokens. No compared logits exceeded absolute and relative tolerances of 0.0001. Peak allocated memory per rank excludes checkpoint loading.

| Data | Tensor | Pipeline | Maximum absolute logit error | Peak GiB |
| ---: | ---: | ---: | ---: | ---: |
| 2 | 1 | 1 | 2.1e-05 | 4.62 |
| 1 | 2 | 1 | 1.85e-05 | 2.81 |
| 1 | 4 | 1 | 1.96e-05 | 1.90 |
| 1 | 1 | 2 | 0 | 2.82 |
| 1 | 1 | 4 | 0 | 1.91 |
| 2 | 2 | 1 | 1.78e-05 | 2.81 |
| 2 | 1 | 2 | 2.1e-05 | 2.81 |
| 1 | 2 | 2 | 1.85e-05 | 1.91 |
| 2 | 2 | 2 | 1.78e-05 | 1.90 |

Additional checks measure numerical agreement on small prompt sets. Corpus accuracy remains unmeasured.

| Checkpoint and comparison | Observed result |
| --- | --- |
| Qwen3-30B-A3B BF16, tensor 2 × pipeline 2 vs one rank | 16/16 generated tokens matched. Maximum absolute logit difference 0.6875, cosine similarity about 0.9998. Peak allocation during loading fell from 56.87 to 14.51 GiB per GPU. |
| Llama 3.2 1B GPTQ INT4 Marlin, tensor 2 × pipeline 2 vs one rank | 15/15 generated tokens matched. Maximum absolute logit difference 0.03125, minimum cosine similarity 0.9999935. |
| Llama 3.2 1B GPTQ INT4 Torch, direct vs full loading on two tensor ranks | Identical tested logits. Peak allocation during loading fell from 986.63 to 743.55 MiB per rank. Both two-rank loaders differed from one rank on the fourth of four generated tokens for prompt IDs [1, 3, 8, 2]. |

## Long-context throughput

Llama 3.2 1B Instruct BF16, data 2 × tensor 2 × pipeline 2, SealKV K4V4, local fused gate/up and separate phase graphs. Each row uses one warm request (two for 32K batch eight) with synthetic prompts and 256 generated tokens per sequence. Warmup, initial capture and loading are excluded. Batch is global. At batch one the second replica is idle. In a separate 32K batch-four check, all 1,024 generated tokens matched eager execution with the same sharding and SealKV policy. Replaying the optimized path also reproduced all 1,024 tokens. This comparison isolates fusion and graph execution. It does not measure the effect of KV quantization.

TTFT measures time to the first sampled token. Inter-token latency uses the change in the slowest elapsed GPU time at consecutive token broadcasts. Decode throughput excludes the first token. Request throughput uses wall time including prefill and final gathering. Peak memory shows the largest per-rank PyTorch allocation and allocator reservation in GiB.

| Prompt | Batch | TTFT ms | Inter-token p50 / p95 ms | Prefill tok/s | Decode tok/s | Request tok/s | Allocated / reserved GiB |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 4096 | 1 | 79.3 | 8.90 / 10.23 | 51,652 | 110.2 | 106.9 | 1.14 / 1.48 |
| 4096 | 2 | 76.0 | 9.45 / 10.33 | 107,850 | 211.0 | 205.4 | 1.14 / 1.48 |
| 4096 | 4 | 134.8 | 8.98 / 9.98 | 121,527 | 437.5 | 415.1 | 1.34 / 1.97 |
| 4096 | 8 | 244.6 | 9.20 / 9.81 | 133,954 | 866.9 | 788.1 | 1.73 / 2.95 |
| 32768 | 1 | 616.6 | 12.16 / 12.23 | 53,144 | 82.0 | 68.7 | 2.52 / 4.89 |
| 32768 | 2 | 619.1 | 12.18 / 12.24 | 105,858 | 164.3 | 137.5 | 2.52 / 4.89 |
| 32768 | 4 | 1225.2 | 16.73 / 16.77 | 106,980 | 239.2 | 186.5 | 4.09 / 8.75 |
| 32768 | 8 | 2462.5 | 23.98 / 24.05 | 106,455 | 333.6 | 238.7 | 7.22 / 16.44 |

The eight local layers on rank zero shared buffers by phase, shape, dtype and stream. Rank zero recorded 16 captures during warmup, 2,048 local graph replays per 256-token request and zero recaptures in these samples. At 32K batch eight, sharing reduced peak allocated memory from 17.72 to 7.22 GiB and reserved memory from 83.29 to 16.44 GiB. The short measurements can vary with host activity.

## Reproduce

Run from the repository with the native CUDA extensions available. Set `MODEL` to the dense Llama checkpoint directory. The first command tests correctness on all eight ranks, including cancellation, idle replicas, microbatches and graph reuse. The second compares FP32 output with an unsharded reference. The third times warm serving. Add `--check-eager` to compare against the same distributed model and cache before enabling graph capture and fusion.

```bash
torchrun --standalone --nproc-per-node=8 tests/test_distributed_inference.py
torchrun --standalone --nproc-per-node=8 -m scripts.bench_parallel_inference \
    --model "$MODEL" --dp 2 --tp 2 --pp 2 --attn sdpa --dtype float32 \
    --batch 4 --prompt 32 --decode 8 --warmup 1 --runs 2
torchrun --standalone --nproc-per-node=8 -m scripts.bench_parallel_serving \
    --model "$MODEL" --dp 2 --tp 2 --pp 2 --sealkv \
    --batch 8 --prompt 32768 --decode 256 --runs 2
```

## Qwen4-35B-A3B text inference

The native Qwen4 MoE text model declares multiple residual streams. Each pipeline stage retains the original layer indices and owns its recurrent and indexed-attention state. It transfers all residual streams at the boundary. Only the final stage combines them. Use unpadded token IDs and native dynamic caching. Distributed SealKV, graph capture and multimodal inputs are unsupported for this path.

The tensor group partitions routed weights on the expert axis. This is whole-expert parallelism within the tensor group. Attention and shared experts are replicated. The number of routed experts must divide evenly across ranks. A rank with zero selected experts still participates in the collective.

```mermaid
flowchart TD
    R[Router selects top-k slots] --> A[Previous channel split]
    A --> B[Round partial down projections and mix locally]
    B --> C[Sum partial mixtures across ranks]
    R --> D[Whole expert ownership]
    D --> E[Compute complete outputs for owned slots]
    E --> F[Zero unowned slots and sum across ranks]
    F --> G[Apply routing weights once in original slot order]
```

For `mlx-community/Qwen4-35B-A3B-4bit` at revision `8f55c0174eea7d6ee46ccaefdc1b59b219800209`, prepare the seven affine INT4 shards once. Use a new destination with at least 110 GiB free. The staging script expands weights into BF16 safetensors and preserves the source names for conversion at load time. These files are specific to this loader. Keep the original tokenizer. The n-gram tables are mapped on the host and selected rows are transferred at runtime.

```bash
python -m scripts.prepare_qwen4_moe /models/Qwen4-35B-A3B-4bit /models/qwen4-prepared
torchrun --standalone --nproc-per-node=8 parallel.py /models/qwen4-prepared
```

Use the `parallel.py` example above. For a resident native text model, `DistributedInference(model, context)` partitions the model in place. Use the same per-replica batch geometry when comparing against one GPU. Batch partitioning alone can change expert selection. The logical KV estimate in the rank report covers indexed attention only and excludes recurrent state, compression metadata and host tables.
