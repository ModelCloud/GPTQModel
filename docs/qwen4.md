# Qwen4 in GPT-QModel

[Qwen4-35B-A3B](https://huggingface.co/Qwen/Qwen4-35B-A3B) declares
`qwen4_moe` with text and vision subconfigs. Its pinned BF16 checkpoint
contains 33 SafeTensors shards totaling 113.6 GB. The decoder has 40 layers,
256 routed experts per MoE block, and a sharded n-gram embedding for PLE.

The Qwen4 dense and MoE models use an independent implementation verified
against [Transformers main at `c7dbc44`](https://github.com/huggingface/transformers/commit/c7dbc44b01662fbf53f9e39bd0ab1902f3e4a20c).
GPT-QModel runs them on the Transformers 5.26 framework ABI. The published
Qwen4 tokenizer is available in the checkpoint's `tokenizer-compat` directory.
The local loader reads that serialized bundle through the shared tokenizer implementation.
The multimodal processor uses the bundle's chat template when the checkpoint
does not provide a processor template.

| Checkpoint type | Definition | Decoder path |
| --- | --- | --- |
| `qwen4` | `Qwen4QModel` | `model.language_model.layers` |
| `qwen4_text` | `Qwen4TextQModel` | `model.layers` |
| `qwen4_moe` | `Qwen4MoeQModel` | `model.language_model.layers` |
| `qwen4_moe_text` | `Qwen4MoeTextQModel` | `model.layers` |
| `qwen4_exp` and `qwen4_exp_text` | Experimental Qwen4 definitions | Determined by the experimental config |

The aliases `qwen4_dense`, `qwen4_dense_text`, `qwen4dense`, and `qwen4moe`
resolve to their corresponding released classes. Composite checkpoints that
explicitly select causal-LM or language-only operation use the text definition.

```mermaid
flowchart TD
    Load["GPTQModel.load"] --> Config["NativeConfig reads model_type"]
    Config --> Selection["select_model_definition"]
    Selection -->|qwen4| Dense["Qwen4 dense"]
    Selection -->|qwen4_moe| MoE["Qwen4 MoE"]
    Selection -->|qwen4_exp| Exp["Qwen4-Exp"]
    Dense --> Runtime["Local model and decoder plan"]
    MoE --> Runtime
    Exp --> Runtime
```

| Decision | Prior behavior | Current behavior |
| --- | --- | --- |
| `qwen4_moe` | Experimental causal-LM alias | Released MoE class with the checkpoint's vision tower |
| `qwen4` | Experimental architecture alias | Released dense class with dense FFNs |
| Sparse decoder replay | Experimental mask layout | Compression counts carried independently of the token mask |

QSA attention projections, Gated DeltaNet projections, and dense or routed
FFN weights are in the quantization plan. The indexer, routers, hyper-connections,
PLE, and vision tower stay dense by default. AWQ uses plain quantization with empty fold
declarations. The port uses a dynamic sparse KV cache. Auxiliary MTP tensors
stay outside the generation graph.

The tests compare tiny-model logits and cached generation against the pinned
Transformers revision. `tools/qwen4_synth.py` produces experimental Qwen4 fixtures.


## Packed engram lookup

`PackedEngramEmbedding.forward` gathers packed rows and row scales. On CPU,
`_cpu_book_indices` reads each circular 10-bit window directly from the
gathered bytes. Some 3-bit positions cross three bytes. The last windows wrap
to the start of the same row, and the codebook, scale, and rotation produce
the output in the table's dtype.

```mermaid
flowchart LR
    A["PackedEngramEmbedding.forward"] --> B["Gather packed rows"]
    B --> C{"CPU?"}
    C -->|"Yes"| D["_cpu_book_indices"]
    C -->|"No"| E["Unpack symbols and assemble circular indices"]
    D --> F["Codebook lookup, row scale, and rotation"]
    E --> F
```

CPU lookup previously unpacked each symbol into an int64 tensor and rolled the
expanded rows to assemble indices. Direct byte extraction keeps the same
circular indices and leaves the checkpoint representation intact.

## Full-checkpoint engram benchmark

On the released Qwen4-35B-A3B BF16 checkpoint at revision
`849378c8db0d4537b7c6731738147378729d8920`, `GPTQModel.load` packed the tagged
PLE table at each width. The benchmark scored five fixed passages (131 next-token
predictions in English, French and Chinese) with teacher forcing. Agreement counts
positions where the model and BF16 picked the same most likely token.

| Engram format | Model weights (GiB) | Sample perplexity ↓ | Top-1 agreement with BF16 | Cached decode (tokens/s) |
| --- | ---: | ---: | ---: | ---: |
| BF16 | 104.2 | 12.638 | 131/131 | 0.742 |
| 2-bit | 71.2 | 12.729 | 119/131 | 0.744 |
| 3-bit | 73.5 | 12.869 | 123/131 | 0.742 |
| 4-bit | 75.9 | 12.987 | 122/131 | 0.726 |

The CUDA encoder ran on an NVIDIA GB10. All four configurations ran inference
on the host CPU using BF16, 12 OpenMP threads and batch size one. Decode timing
excludes prefill and reports the median of three eight-step greedy runs after one
warmup. The short text sample is a smoke test for language quality.

Reproduce with [the benchmark script](../scripts/benchmark_qwen4_engrams.py).

```bash
for bits in 0 2 3 4; do
    OMP_NUM_THREADS=12 python scripts/benchmark_qwen4_engrams.py "$CHECKPOINT" --device cpu --bits "$bits"
done
```

## Cached decoding

Qwen4's indexed cache layers own the completed compression centers and
incomplete group tails. `Qwen4Cache` applies the same row indices to KV tensors,
recurrent states, and compression state during beam reorder, batch repeat,
and batch selection. Reset clears the compression state for the next prompt.

| Operation | Previous behavior | Current behavior |
| --- | --- | --- |
| Reorder, repeat, or select rows | Compression rows could stay in their old order or the recurrent layer could reject the call | Apply the same row indices to every stream |
| Reset | The cache kept its previous centers and tail | Clear both compression streams |
| Remove tokens with `crop` | KV could shrink before a later layer failed or while compression history still described the original sequence | Restore indexed groups from recorded tokens, or reject before changing the cache |

```mermaid
flowchart TD
    B["Batch repeat or selection"] --> I["Build row indices"]
    I --> R["Qwen4Cache.reorder_cache"]
    R --> L["Reorder KV and recurrent states"]
    R --> C["Reorder centers, tails and recorded group rows"]
    P["Qwen4Cache.crop removes tokens"] --> H{"Only indexed layers and enough recorded tokens?"}
    H -->|Yes| T["Restore partial groups and truncate KV"]
    H -->|No| E["Raise before updating cache state"]
```

A crop can turn a completed group into a partial group. The indexed cache can
reconstruct the tail when `activate_past_recording()` retained the original
token projections for the removed tokens. The recurrent mixer keeps only the
final state of a forward. Released Qwen4 layouts with recurrent layers reject
speculative decoding and nonzero crop requests. To roll back those layouts,
reset the cache and prefill the retained prefix. `crop(0)` leaves those
caches as they are.

## Packed text prefill

A cache-free packed forward uses the cumulative sequence lengths supplied in
`cu_seq_lens_q`. Indexed attention masks its own segments. The decoder also
slices PLE token IDs, hidden states and recurrent masks at the same boundaries
before applying PLE or gated delta attention. Each recurrent call starts with
empty history and its outputs are rejoined at the original sequence positions.

| Consumer | Previous packed input | Current packed input |
| --- | --- | --- |
| PLE n-gram hashes and convolution | Concatenated documents | Each segment independently |
| Gated delta convolution and recurrence | Concatenated documents | Each segment independently |
| Indexed attention | Segment-aware mask | Segment-aware mask |
| Residuals and feed-forward blocks | Concatenated tokens | Concatenated tokens |

```mermaid
flowchart TD
    Q["Qwen4TextModel.forward"] --> D["Qwen4DecoderLayer.forward"]
    D --> I["Indexed attention uses packed boundaries"]
    D --> P["Slice PLE and gated delta inputs per segment"]
    P --> H["Compute with independent recurrent history"]
    H --> J["Rejoin outputs in token order"]
    I --> F["Continue decoder residual and feed-forward updates"]
    J --> F
```
