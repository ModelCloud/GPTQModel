# Qwen4 in GPT-QModel

[Qwen4-35B-A3B](https://huggingface.co/Qwen/Qwen4-35B-A3B) declares
`qwen4_moe` with text and vision subconfigs. Its pinned BF16 checkpoint
contains 33 SafeTensors shards totaling 113.6 GB. The decoder has 40 layers,
256 routed experts per MoE block, and a sharded n-gram embedding for PLE.

The Qwen4 dense and MoE models use an independent implementation verified
against [Transformers main at `c7dbc44`](https://github.com/huggingface/transformers/commit/c7dbc44b01662fbf53f9e39bd0ab1902f3e4a20c).
GPT-QModel runs them on the Transformers 5.25 framework ABI. The published
Qwen4 tokenizer is available in the checkpoint's `tokenizer-compat` directory.
The local loader reads that serialized bundle, and Tokenicer handles normalization.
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
PLE, and vision tower stay dense. AWQ uses plain quantization with empty fold
declarations. The port uses a dynamic sparse KV cache. Auxiliary MTP tensors
stay outside the generation graph.

The tests compare tiny-model logits and cached generation against the pinned
Transformers revision. `tools/qwen4_synth.py` produces experimental Qwen4 fixtures.
