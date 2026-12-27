# Frozen CPU behavior

Oracle is GPT-QModel ba2d8c384ae8381aaa4b5e92c275582935612ef9, Python 3.13.18, Torch 2.16.0+cpu, Transformers 5.26.0, safetensors 0.8.0, tokenizers 0.23.3. CPU eval without gradients, deterministic algorithms, one intra-op and one inter-op thread. FP32 default and logits. The reference loader rejects FP32 compute, so use the checkpoint BF16 stream dtype and native E4M3, E8M0 and packed E2M1. Keep FP32 parameters as stored. Synthetic weights use Torch seeds 123 and 20261224. Treat supplied bytes as authoritative. Each input and output file was identical in two independent processes loading the same checkpoint afresh. Checksums cover every file here except checksums.json itself.

Directories 1 and 2 are complete independent indexed checkpoints for one and two output groups. Pair each with the matching numbered inputs and expected files. Load via GPTQModel.load on CPU. No checkpoint Python. Use model defaults unless specified. Each case begins with empty state.

| Expected field | Observation |
|---|---|
| full, features | Prompt, uncached, all logits and requested MTP features |
| padded | Batch and mask, uncached, all positions including zeros |
| long_full | Uncached long sequence |
| chunksN | Long sequence split at exclusive endpoints 64, 127, 130 with one persistent base cache. Each output covers only its own piece |
| decodeN | Separate cache, endpoints 126, 127, 128, 129, 130 |
| chunks_lengths, decode_lengths | Sequence lengths after each transition |
| draft_ids, draft_logits, confidence | Last prompt token per row and full prompt features, fresh default draft cache, zero temperature |
| generate_C_S | Prompt plus up to four new tokens. C is use_cache and S is do_sample. Reset Torch seed 456 before each call. Sampling uses top_p 0.95, top_k 0 and temperature 1. Greedy uses defaults with sampling disabled. Tiny EOS is 2 |
| encoded | Tokenizer encoding of the literal t4. Synthetic WordLevel vocabulary only. Model token IDs take precedence for generation |

The quant pair uses directory 2, seed 789, GPTQ 4 bits, group 32, desc_act and act_group_aware false. Use the two calibration rows directly with min_length zero and select layers.0.self_attn.wq_a and layers.1.self_attn.wkv_b. Observe all uncached logits on calibration and greedy cached generation up to three new tokens including prompt. Fields packed and packed_ids precede save_quantized. Fields reload and reload_ids follow a fresh CPU load of that export.

Require exact field sets, shapes and dtypes. Compare integers, tokens, lengths and padded zeros exactly. Reject nonfinite results. For floating outputs require absolute error at most atol plus rtol times the absolute frozen value, elementwise against the specific case. Use atol 0.00001 and rtol 0.00001 for all FP32 logits including draft and GPTQ, 0.000001 each for confidence, and zero each for BF16 features. These are same-environment regression bounds. Replays had zero drift. Small FP32 tolerances allow reduction order roundoff and the bounded sigmoid needs less absolute slack. BF16 taps already include rounding. Do not use one path's outputs to judge another. No accelerator, full-size quality or publisher tokenizer claim.
