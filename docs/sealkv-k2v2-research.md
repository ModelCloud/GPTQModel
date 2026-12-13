# Improving SealKV K2V2 without adding work to attention

Audited GPT-QModel `main` at `ac4215c77c04281d09315c2e58046497f3820c9e`. The subsequent key allocation sweep uses `bc5d02fb8897748e69e9cfb40fdd6e1b222bd521`. The experiments test alternate encoders on fixed Qwen3-0.6B activations.

The research branch incorporates upstream `13cc464`, including [the batched CUDA replay update](https://github.com/ModelCloud/GPTQModel/pull/8817). That update combines replay launches during dense materialization. The CPU attention replay below cannot measure its CUDA performance.

**Prioritize calibration-free candidates with bounded seal-time work.** Start with a uniform rate-2 CPTC table, then add a local search over the existing 4-bit key-mean scale. Both use the existing packed format and attention kernel. The four-direction key-scale experiment reduced median attention KL by 35% and attention-output NMSE by 22%, but requires offline query calibration. It remains a comparison point for the calibration-free work. The experiments measure fixed activations. Native GPU timings and end-to-end generation on the target workloads are still needed.

The primary target is **2-bit keys and 2-bit values throughout the sealed cache**, with the stock metadata footprint and BF16 protection policy. At head width 128 the sealed rate remains 2.3828125 bits per K/V coordinate, before arena slack and protected regions. K3V2, K3V3 and K4V4 are reference points for the remaining quality gap. The adaptive mixed-rate and calibrated results below are historical comparisons.

## Single-pass K2V2 refinement

The strict sweep keeps the 10-bit trellis depth, one Viterbi pass per row, one table shared by keys and values, and the existing format. Compared with the rate-2 Gaussian table, two analytic alternatives give more reconstruction range to tail coordinates. The Gaussian mixture is 95% narrow and 5% wide, with a 2:1 deviation ratio. The Laplace prior uses scale \(1/\sqrt{2}\). Both have unit variance before the codec's factor of two. The 1,024-entry BF16 tables are derived from the conditional mean of each fixed CPTC probability cell. A replacement uses the same index, storage and lookup arithmetic. No model activations are used to build the table. [CPTC](https://arxiv.org/abs/2611.22019)

Three seal-time alternatives also preserve the record. A peak-aware scale floor uses the larger of `std / 2` and `absmax / max_abs_code` to keep the largest residual within the table range. It adds a row maximum reduction. Encoding against the actual BF16-rounded scale tests whether early rounding avoids an encoder/decoder mismatch. A trimmed key mean discards one maximum and one minimum per rotated channel over the 16-token block. It can be combined with the existing mean-scale search, with two extra reductions in block centering. The probe measures the local variants without query statistics.

Median paired ratios over 18 Qwen3-0.6B prompt–layer samples. Lower is better. The maximum is the worst paired output ratio in this sample, including improvements and regressions.

| Method | Attention KL ratio | Output NMSE ratio | Output improved | Maximum output ratio |
|---|---:|---:|---:|---:|
| Stock K2V2 | 1.000 | 1.000 | — | 1.000 |
| Rate-2 Gaussian table | 0.950 | 0.853 | 12/18 | 1.586 |
| Rate-2 Gaussian-mixture table | 0.922 | 0.849 | 11/18 | 1.987 |
| Rate-2 Laplace table | 1.187 | 1.104 | 7/18 | 3.606 |
| Rate-2 Gaussian table plus mean-scale search | 0.964 | 0.762 | 14/18 | 1.660 |
| Rate-2 Gaussian-mixture table plus mean-scale search | 0.925 | 0.802 | 12/18 | 2.575 |
| Rate-2 Gaussian table plus peak-aware scale floor | 0.997 | 0.849 | 11/18 | 2.187 |
| Rate-2 Gaussian table plus BF16 scale before encoding | 0.944 | 0.829 | 13/18 | 2.024 |
| Rate-2 Gaussian table plus trimmed key mean | 1.049 | 0.873 | 12/18 | 2.105 |
| Rate-2 Gaussian table plus trimmed key mean and mean-scale search | 1.098 | 0.894 | 11/18 | 3.579 |
| K3V3 reference | 0.267 | 0.212 | 18/18 | 0.665 |
| K4V4 reference | 0.066 | 0.040 | 18/18 | 0.256 |

The Gaussian mixture gave a similar median to the Gaussian table and a worse tail. The Laplace table, peak floor, early BF16 rounding, and trimmed key mean did not establish an advantage for default use. The Gaussian table with the existing mean-scale search remains the leading stack by median output error. Its worst sample still regressed, and the gap to K4V4 remains substantial on fixed activations.

To judge near-lossless quality, compare **end-to-end** stock K2V2, the candidate K2V2, and K4V4 with paired prompts and sampling seeds. Record task scores and their uncertainty for long retrieval, reasoning, and code. Compare time to first token, steady decode throughput and p99 sealing latency against stock K2V2 at equal batch and context. Fixed-activation KL and output NMSE help screen ideas, but they cannot establish parity with K4V4 or no throughput regression.

```sh
mkdir -p research
python scripts/benchmark_sealkv_codec.py --revision c1899de289a04d12100db370d81485cdf75e47ca \
  --strict-k2v2 > research/sealkv_k2v2_strict_first.csv
python scripts/benchmark_sealkv_codec.py --revision c1899de289a04d12100db370d81485cdf75e47ca \
  --strict-k2v2 --prompt gptqmodel/utils/sealkv_cuda.py --prompt AGENTS.md \
  --prompt docs/weight-loader.md > research/sealkv_k2v2_strict_second.csv
python scripts/benchmark_sealkv_codec.py --revision c1899de289a04d12100db370d81485cdf75e47ca \
  --strict-centering --prompt README.md --prompt docs/cptc.md --prompt docs/transformers5-model-ports.md \
  --prompt gptqmodel/utils/sealkv_cuda.py --prompt AGENTS.md --prompt docs/weight-loader.md \
  > research/sealkv_k2v2_strict_centering.csv
```

## Joint block-record refits

After encoding one trellis path, write each rotated row as \(x_i\approx a m+s_i c_i\), where \(m\) is the existing INT4 block-mean vector, \(a\) is its BF16 step, \(c_i\) is the decoded trellis row, and \(s_i\) is the existing BF16 row scale. Solve for \(s_i(a)=c_i^\top(x_i-am)/\lVert c_i\rVert^2\), then substitute it into the mean-step normal equation. This leaves a single scalar solve with a Schur complement. Recompute the row scales using the BF16-rounded mean step, and compare the actual BF16 records to the incumbent under the fitting objective.

The extensions use the current block alone. One variant alternates once with an INT4 mean-code update. A second applies ridge shrinkage toward the incumbent records, in units of reconstructed energy. A third downweights error shared across the tokens of a block and solves a 17-variable normal system. The low-rank variants use either the block mean and the orthogonalized early-to-late change, or the normalized Gram matrix of the current keys, to weight the scale fit. These are query-free geometry proxies. All variants use one encode per row and the existing metadata. The fit work is seal-time overhead, with more effort for the token-centered solve than for the scalar Schur complement.

| Added to the Gaussian rate-2 table and mean-scale search | Median output NMSE ratio | Output improved | Worst output NMSE ratio |
|---|---:|---:|---:|
| No additional refit | 0.762 | 14/18 | 1.660 |
| Joint key mean-step and row-scale refit | 0.740 | 13/18 | 2.042 |
| Joint refit on K and V | 0.747 | 13/18 | 2.049 |
| Joint refit with one INT4 mean-code update | 0.750 | 13/18 | 2.042 |
| Key scale refit using two local directions | 0.981 | 10/18 | 2.931 |
| Key scale refit using the current block's Gram matrix | 0.912 | 11/18 | 2.649 |
| Ridge-regularized joint key refit | 0.760 | 14/18 | 1.639 |
| Token-centered joint key refit | 0.747 | 13/18 | 2.061 |
| Key block mean weighted by inverse residual energy with a floor | 1.175 | 5/18 | 4.892 |
| Residual-weighted mean plus ridge-regularized joint key refit | 1.139 | 5/18 | 4.585 |

Ratios use the same 18 short-context samples and are relative to stock K2V2. The unconstrained joint refit made a small median improvement over the prior stack and a much larger regression in one sample. The ridge fit improved median attention KL relative to the prior stack, from 0.964 to 0.900 of stock, with almost the same median output error. Weighting the initial block mean by inverse residual energy worsened median output NMSE, with or without ridge. The closed-form, ridge and token-centered solvers matched independent FP64 normal-system solutions after BF16 rounding on a seeded block. The short-probe switches `--block-refit`, `--regularized-refit`, and `--relative-mean` reproduce these ablations with the same prompts as the strict sweep.

## 32K, 64K and 128K attention replay

The long probe uses real Qwen3-0.6B layer-0 Q, K and V projections, KV heads 0, 2, 4 and 7, and both query heads mapped to each. It uses a contiguous 131,072-token stream from repository documents and fixed YaRN factor 4, taking prefixes at each of the three context lengths. The 32 evaluation queries per head attend over their full causal histories. The first 128 keys and values and the recent window stay dense, with the sealed prefix reconstructed at its actual length for each query group. The standalone SIMD bench encoder checks packed-byte parity against the repository's Torch encoder at widths 2, 3 and 4. The attention calculation uses FP64. The benchmark exercises one layer and a single corpus, without autoregressive error accumulation or CUDA attention. [Qwen3 long-context configuration](https://huggingface.co/Qwen/Qwen3-32B#processing-long-texts)

Median output NMSE ratios across four heads at each context length, paired to stock K2V2. Lower is better.

| Variant | 32,768 | 65,536 | 131,072 | Improved head–length pairs |
|---|---:|---:|---:|---:|
| Stock K2V2 | 1.000 | 1.000 | 1.000 | — |
| Rate-2 Gaussian table | 1.082 | 0.943 | 1.021 | 7/12 |
| Gaussian table plus mean-scale search | 1.008 | 0.960 | 1.028 | 7/12 |
| Add joint key refit | 1.021 | 0.943 | 1.024 | 7/12 |
| Add ridge-regularized joint key refit | 1.015 | 0.954 | 1.023 | 7/12 |
| Add local two-direction scale fit | 1.026 | 0.961 | 1.033 | 7/12 |
| Stock K3V2 | 0.579 | 0.485 | 1.084 | 10/12 |
| Stock K3V3 | 0.578 | 0.493 | 1.119 | 10/12 |
| K4V4 reference | 0.046 | 0.080 | 0.261 | 12/12 |

The short-context stack's output gains did not carry consistently across the long heads and lengths. The best pooled median among the strict K2V2 candidates was the Gaussian table alone at 0.959 of stock, with a worst case of 1.970. The joint fit reduced pooled attention KL to 0.895 and had little effect on the pooled output median versus the prior stack. Keep the table-only candidate as the first native comparison and retain the stacks as ablations until long-context generation and performance confirm a winner.

Stock K3V2 and K3V3 share identical attention probabilities in this fixed-query probe. Their median attention KL ratios versus stock K2V2 are 0.226, 0.216 and 0.426 at 32K, 64K and 128K, with improvements in all 12 head–length pairs. K3V2 and K3V3 also have close output NMSE at each length. At 128K both have slightly higher median output NMSE than stock K2V2 in these four heads, despite better attention probabilities. K4V4 has substantially lower output NMSE at all three lengths here. End-to-end differences can include changes to later queries and values, which this replay holds fixed.

```sh
mkdir -p research
for kv_probe_head in 0 2 4 7; do
  python scripts/benchmark_sealkv_long_context.py --revision c1899de289a04d12100db370d81485cdf75e47ca \
    --corpus-ref 1e57ae9 --contexts 32768 65536 131072 --head "$kv_probe_head" --encoder cpu-simd --threads 8 \
    > "research/sealkv_k2v2_long_context_cpu_head${kv_probe_head}.csv"
done
```

For the next CUDA run use the same three cache lengths for matched prefill, steady decode and seal-step timing. For end-to-end generation at the model's maximum RoPE span, reserve continuation positions inside the requested span or configure a span that covers both the input and generation. Keep the same setting for stock K2V2, each candidate, and K4V4.

K3V2 also serves as a stock asymmetric control. For head width 128 its sealed footprint is 92.25 bytes per token and KV head, versus 76.25 bytes for K2V2 and 108.25 bytes for K3V3. This is 21% more sealed bytes than K2V2 and 15% fewer than K3V3. These figures include stock packed scale and mean metadata and exclude the shared table, arena slack and BF16 regions. The 3-bit CUDA unpack path uses a different word layout, so equal trellis depth is insufficient to infer equal decode throughput. Run the stock comparisons with `--bits 2 3 --all-pairs` in the benchmark below. [CUDA unpacker](../gptqmodel/utils/sealkv_cuda.py#L397)

```sh
python scripts/benchmark_sealkv_attention.py --prefill-seal --batch 1 8 --context 32768 65536 131072 --bits 2 4
python scripts/benchmark_sealkv_attention.py --materialize --batch 1 8 --context 32768 65536 131072 --bits 2 4
python scripts/benchmark_sealkv_attention.py --decode-step --batch 1 8 --context 32768 65536 131072 --bits 2 4
```

### Transfer to K3V3

Test stock K3V3, a fixed Gaussian lookup using the published L=10 rate-3 taps, and the rate-2 table as a direct-transfer control. The local mean-scale search, joint refit and ridge refit act on K. The selected table is shared by K and V. All cases keep the 3-bit K and V payload, the same block records, and one trellis encode per row. The mean and scale methods add seal-time work, while a static table substitution uses the existing encode and decode schedules. This sweep needs neither calibration nor training. [CPTC coefficients](../gptqmodel/quantization/cptc.py#L16), [CPTC paper](https://arxiv.org/abs/2611.22019)

Median paired attention-output NMSE ratios to stock K3V3. The short sweep covers 18 prompt–layer samples, and each long length covers the same four layer-0 KV heads. Lower is better.

| Variant | 768 tokens | 32K | 64K | 128K | Long head–length pairs improved |
|---|---:|---:|---:|---:|---:|
| Stock K3V3 | 1.000 | 1.000 | 1.000 | 1.000 | — |
| Reuse rate-2 table | 0.769 | 1.081 | 0.788 | 0.894 | 7/12 |
| Rate-3 table | 0.774 | 0.911 | 0.901 | 0.942 | 8/12 |
| Key mean-scale search with stock table | 0.847 | 0.914 | 0.955 | 1.000 | 8/12 |
| Rate-3 table plus key mean-scale search | 0.788 | 0.741 | 0.952 | 0.845 | 10/12 |
| Add joint key refit | 0.776 | 0.739 | 0.949 | 0.878 | 10/12 |
| Add ridge key refit | 0.796 | 0.742 | 0.950 | 0.859 | 10/12 |
| Stock K4V4 reference | 0.153 | 0.081 | 0.165 | 0.226 | 12/12 |

The rate-3 table is the first native A/B because it requires no additional encode or decode operations. The rate-3 table plus mean-scale search had the lowest pooled long output NMSE ratio, 0.855, and reduced attention KL in all 12 long head–length pairs. Its worst long output ratio was 1.085. At short context it won 11 of 18 samples and had a worst output ratio of 2.475. The joint and ridge refits failed to improve the pooled long output median further. The long and short results are fixed-activation measurements rather than end-to-end accuracy or CUDA timing.

```sh
python scripts/benchmark_sealkv_codec.py --revision c1899de289a04d12100db370d81485cdf75e47ca \
  --k3v3 --prompt README.md --prompt docs/cptc.md --prompt docs/transformers5-model-ports.md \
  --prompt gptqmodel/utils/sealkv_cuda.py --prompt AGENTS.md --prompt docs/weight-loader.md \
  > research/sealkv_k3v3_short.csv
for kv_probe_head in 0 2 4 7; do
  python scripts/benchmark_sealkv_long_context.py --revision c1899de289a04d12100db370d81485cdf75e47ca \
    --corpus-ref 1e57ae9 --head "$kv_probe_head" --encoder cpu-simd --threads 8 --k3v3 \
    > "research/sealkv_k3v3_long_head${kv_probe_head}.csv"
done
```

### K3V3 table and mean-search interaction on fresh inputs

The paired experiment evaluates stock, rate-3 table only, key mean-scale search only, and the stack. The three sources are *Moby-Dick*, Python source files under `gptqmodel/quantization` and `gptqmodel/utils`, and GSM8K test questions followed by their reference solutions. For each short corpus, use eight disjoint 768-token windows spaced across the entire stream, and one KV head at each of layers 0, 13 and 27. For each long corpus, use its first 131,072 tokens with the pinned Qwen3 checkpoint and fixed YaRN settings. Replay layer 0 at 32K, 64K and 128K for KV heads 0, 2, 4 and 7. The nested lengths and heads share their source tokens, so treat their ratios as descriptive paired observations. GSM8K is an activation source here. These are not generated math answers or task-accuracy measurements. [Project Gutenberg](https://www.gutenberg.org/ebooks/2701), [GSM8K data](https://github.com/openai/grade-school-math/tree/3101c7d5072418e28b9008a6636bde82a006892c)

For a given window and head, let \(r_T\), \(r_M\), and \(r_{TM}\) be its output NMSE under the table, mean search, and stack divided by the stock NMSE. A table win becomes a stack regression when \(r_T<1<r_{TM}\). A table regression becomes a win when \(r_{TM}<1<r_T\). The multiplicative interaction is \(r_{TM}/(r_T r_M)\), evaluated on matched samples before aggregation. A value below one means the stack reduced that sample's error more than the separate relative effects would predict. This measures the empirical interaction and imposes no assumption that the two encoder changes act independently.

Fresh long-context results, 36 matched head–length pairs across the three new corpora. Lower ratios are better.

| Variant | Median attention-output NMSE ratio | Output wins | Worst output ratio | Median attention KL ratio |
|---|---:|---:|---:|---:|
| Stock K3V3 | 1.000 | — | 1.000 | 1.000 |
| Rate-3 table only | 0.959 | 22/36 | 2.480 | 0.798 |
| Mean-scale search only | 1.030 | 12/36 | 1.553 | 1.014 |
| Both | 1.003 | 18/36 | 1.896 | 0.850 |

Mean search reversed four of the table's 22 output wins and rescued none of the 14 table-only regressions. The stack beat both single changes in 11 of 36 pairs. Its median output interaction factor was 1.006. By corpus, table-only median output ratios were 0.980 for prose, 0.903 for code, and 0.981 for math. Stacking yielded 0.991, 0.941, and 1.067 respectively. The rate-3 table reduced raw key reconstruction NMSE in all 36 pairs, by 11.3% at the median. The variation in attention output survived that consistent key-space improvement. The larger cohort did not reproduce the earlier 14.5% pooled long-context gain for the stack.

Fresh short-context results, 72 matched window–layer pairs across the same three corpora. The p90 is the inclusive empirical 90th percentile of the paired ratios.

| Variant | Median attention-output NMSE ratio | Output wins | p90 output ratio | Median attention KL ratio |
|---|---:|---:|---:|---:|
| Stock K3V3 | 1.000 | — | 1.000 | 1.000 |
| Rate-3 table only | 0.943 | 39/72 | 3.161 | 0.871 |
| Mean-scale search only | 0.967 | 40/72 | 1.698 | 0.989 |
| Both | 0.882 | 42/72 | 3.205 | 0.844 |

On short windows, stacking reversed eight table wins and rescued 11 table regressions. It beat both single changes in 30 of 72 pairs, with a median interaction factor of 0.949. The table and stack both reduced raw key NMSE in every short pair. The worst short output example used the same prose window and head for both table arms, with absolute output NMSE 0.0133 for stock, 0.343 for the table and 0.345 for the stack. The stack improves the short median and has a worse short p90 than the mean search alone. For long context, keep the table-only and mean-only arms separate in native and full-model testing rather than presuming a pooled advantage from supplying both.

Prepare the text files in an evaluation directory. The SHA-256 hashes of the input files for this run are below. The text files are local evaluation inputs.

| Corpus | Qwen3 tokens | SHA-256 |
|---|---:|---|
| Prose | 312,243 | `b5e88b71a1cda068e9ab1d94344c9d932338ba6da1a66def97a1aecd9cfcc87d` |
| Code | 1,725,567 | `b32e07500fa1c3058d56542c1dbf15d97d433642de795142b22c089f6e0e9996` |
| Math | 245,943 | `c5e89d076eca566f8b6fb598601405805b75c5aa00485dfe841b1febc79db463` |

```sh
mkdir -p research/k3v3-eval
curl -fLsS https://www.gutenberg.org/ebooks/2701.txt.utf-8 -o research/k3v3-eval/prose.txt
curl -fLsS https://raw.githubusercontent.com/openai/grade-school-math/3101c7d5072418e28b9008a6636bde82a006892c/grade_school_math/data/test.jsonl \
  -o research/k3v3-eval/gsm8k.jsonl
python - <<'PY'
import json
import subprocess
from pathlib import Path

root = Path('research/k3v3-eval')
with (root / 'gsm8k.jsonl').open() as source:
    rows = [json.loads(line) for line in source]
(root / 'math.txt').write_text('\n\n'.join(f"{row['question']}\n{row['answer']}" for row in rows))
ref = '99a82ba0018a91c5d33b58e6faf1699c48121835'
paths = subprocess.check_output([
    'git', 'ls-tree', '-r', '--name-only', ref, '--', 'gptqmodel/quantization', 'gptqmodel/utils',
], text=True).splitlines()
with (root / 'code.txt').open('w') as target:
    for path in sorted(path for path in paths if path.endswith('.py')):
        target.write(subprocess.check_output(['git', 'show', f'{ref}:{path}'], text=True))
        target.write('\n\n')
PY
python scripts/benchmark_sealkv_codec.py --revision c1899de289a04d12100db370d81485cdf75e47ca \
  --k3v3-factorial --encoder cpu-simd --threads 3 --windows-per-prompt 8 \
  --prompt research/k3v3-eval/prose.txt --prompt research/k3v3-eval/code.txt \
  --prompt research/k3v3-eval/math.txt > research/sealkv_k3v3_factorial_short.csv
for probe_corpus in prose code math; do
  for kv_probe_head in 0 2 4 7; do
    python scripts/benchmark_sealkv_long_context.py --revision c1899de289a04d12100db370d81485cdf75e47ca \
      --contexts 32768 65536 131072 --head "$kv_probe_head" --encoder cpu-simd --threads 7 \
      --k3v3-factorial --text-file "research/k3v3-eval/${probe_corpus}.txt" \
      > "research/sealkv_k3v3_factorial_long_${probe_corpus}_head${kv_probe_head}.csv"
  done
done
```

### K3V2 encoder choice

Stock CPTC, 1MAD, and the two shared rate-specific tables preserve the same 92.25-byte sealed footprint per token and KV head at head width 128, excluding shared tables, arena slack and protected regions. A shared rate-3 or rate-2 table preserves the one-table encode and decode schedule. Rate-3 keys with rate-2 values require two lookup tables in the native reader. Mean-scale search changes key centering at seal time. [Runtime configuration](../gptqmodel/utils/sealkv.py), [CPTC](https://arxiv.org/abs/2611.22019)

The paired test reuses the prose, code and math corpora above. The short sweep uses the first and last eligible 768-token windows per corpus and three sampled layers. The long sweep uses four KV heads at each of 32K, 64K and 128K per corpus. Attention-probability KL is identical between shared rate-3 and separate rate-3 key/rate-2 value on matched inputs, since both use exactly the same keys. Any difference in attention output between those variants is attributable to the value lookup. The comparisons are from fixed-activation replay.

Median ratios to stock CPTC K3V2 in the 36 long head–length pairs. The p90 is the inclusive empirical 90th percentile of the paired output ratios. Lower is better.

| K3V2 encoder | Output NMSE | p90 output NMSE | Output wins | Attention KL |
|---|---:|---:|---:|---:|
| Stock CPTC | 1.000 | 1.000 | — | 1.000 |
| Stock 1MAD | 1.003 | 1.393 | 18/36 | 0.975 |
| Stock CPTC plus key mean search | 1.024 | 1.279 | 12/36 | 1.014 |
| Shared rate-2 table | 0.948 | 1.411 | 20/36 | 0.921 |
| Shared rate-3 table | 0.960 | 1.200 | 21/36 | 0.798 |
| Rate-3 keys and rate-2 values | 0.950 | 1.200 | 22/36 | 0.798 |
| Shared rate-3 table plus key mean search | 1.011 | 1.353 | 16/36 | 0.850 |

Stock CPTC remains the runtime default. The shared rate-3 table is the first experimental native A/B because it has the best median attention KL and the lowest p90 output ratio among the experimental variants, with a single table. Its median output ratios at 32K, 64K and 128K are 1.000, 0.954 and 0.913. The same ratios for the shared rate-2 table are 0.999, 1.152 and 0.863. Separate tables lower median value NMSE from 1.035 to 0.983 of stock and median attention-output NMSE from 0.960 to 0.950, with identical median attention KL. This is a small measured output gain for a wider lookup working set. Mean search worsened the pooled long result with both the stock and rate-3 tables.

Across 18 short pairs, the shared rate-3 table also had the lowest median output ratio at 0.785, with improvements in 10 pairs and a worst ratio of 5.052. Its worst long output ratio was 2.429. The relative extremes warrant checking absolute error and generation outcomes on those cases. GPU prefill, decode and sealing performance also need measurement.

```sh
python scripts/benchmark_sealkv_codec.py --revision c1899de289a04d12100db370d81485cdf75e47ca \
  --k3v2 --encoder cpu-simd --threads 3 --windows-per-prompt 2 \
  --prompt research/k3v3-eval/prose.txt --prompt research/k3v3-eval/code.txt \
  --prompt research/k3v3-eval/math.txt > research/sealkv_k3v2_encoder_short_complete.csv
for probe_corpus in prose code math; do
  for kv_probe_head in 0 2 4 7; do
    python scripts/benchmark_sealkv_long_context.py --revision c1899de289a04d12100db370d81485cdf75e47ca \
      --contexts 32768 65536 131072 --head "$kv_probe_head" --encoder cpu-simd --threads 5 \
      --k3v2 --text-file "research/k3v3-eval/${probe_corpus}.txt" \
      > "research/sealkv_k3v2_encoder_long_${probe_corpus}_head${kv_probe_head}.csv"
  done
done
```

### Shared tables in the runtime

Use `SealKVConfig(2, 2, codebook="cptc-rate2")` for K2V2 and
`SealKVConfig(3, 2, codebook="cptc-rate3")` for K3V2. The runtime constructs the
selected Gaussian table during cache initialization. The CUDA encoder, replay
and fused attention take that table through their existing codebook argument.
Each table has 1,024 BF16-rounded entries stored as FP32 on device, or 4,096
bytes per shared width and device. At width 128 a sealed token and KV head
uses 76.25 bytes for K2V2 and 92.25 bytes for K3V2, before protected regions,
table storage and arena slack.

Run the GPU layer benchmarks at 32K, 64K and 128K. Compare the 2/2 rows
between stock and rate-2, and the 3/2 rows between stock and rate-3.

```sh
for book in cptc cptc-rate2 cptc-rate3; do
  for mode in prefill-seal decode-step; do
    python scripts/benchmark_sealkv_attention.py --codebook "$book" --"$mode" \
      --batch 1 8 --context 32768 65536 131072 --bits 2 3 --all-pairs \
      > "${book}-${mode}.csv"
  done
  python scripts/benchmark_sealkv_attention.py --codebook "$book" --seal-latency \
    --batch 1 8 --bits 2 3 --all-pairs > "${book}-seal-latency.csv"
done
```

### Apple Metal timing before kernel fusion

Median milliseconds for one layer on an Apple M6 Mac mini using MLX. The
benchmark uses BF16 at batch 1, with 8 KV heads, 32 query heads and head width
128. Encode includes rotation, centering, Viterbi encoding and packing.
Decode appends one token without sealing, reconstructs the full K/V cache,
and runs MLX SDPA. Both presets receive the same seeded activations for
encode and the same synthetic packed records for decode. The 64-token
measurement encodes a group of four 16-token blocks.

| Operation | Stock K2V2 | K2V2 rate-2 | Stock K3V2 | K3V2 rate-3 |
|---|---:|---:|---:|---:|
| Encode 16 tokens | 144.578 | 144.660 | 114.471 | 114.446 |
| Encode 64 tokens | 599.160 | 599.138 | 460.115 | 460.057 |
| Decode at 32K | 11.655 | 11.655 | 11.375 | 11.399 |
| Decode at 64K | 24.019 | 23.986 | 23.470 | 23.478 |
| Decode at 128K | 48.489 | 48.456 | 47.543 | 47.580 |

The median paired timing change stayed within 0.3% of stock in every case.
Each 16-token encode and decode measurement uses 21 pairs. The grouped
encode uses 7 pairs. A seeded draw determines the execution order after
warmup, and each timing waits for completion with `mx.eval`. CUDA fused
decode and full-model prefill timing remain open. Reproduce this baseline
at commit `c896f04`.

```sh
python scripts/benchmark_sealkv_mlx.py --output research/sealkv_mlx_preset_timing.csv
```

### Fused Metal encode and replay

Metal now runs both FP32 Viterbi passes and packs their result in one launch.
The temporary backtrace uses at most 16 KiB of threadgroup memory per row
for head widths up to 256. Replay reads a circular window from two bytes,
with a third byte for 3-bit windows at bit offset 7. The kernel uses SIMD
shuffles for the inner Hadamard stages, reads one copy of block metadata,
and writes the decoded tensor in the attention dtype.

The same Apple M6 benchmark shows the old and new medians in milliseconds
per layer. Both sides use the same rate-specific table.

| Operation | K2V2 rate-2 before → after | K3V2 rate-3 before → after |
|---|---:|---:|
| Encode 16 tokens | 144.660 → 0.718 | 114.446 → 0.337 |
| Encode 64 tokens | 599.138 → 0.722 | 460.057 → 0.609 |
| Decode at 32K | 11.655 → 4.825 | 11.399 → 5.018 |
| Decode at 64K | 23.986 → 9.474 | 23.478 → 9.870 |
| Decode at 128K | 48.456 → 19.512 | 47.580 → 20.175 |

Long cache construction on the fused path took 231.5, 462.1 and 931.6 ms
for K2V2 and 211.4, 421.1 and 846.1 ms for K3V2 at 32K, 64K and
128K. These are batch-1, single-layer medians over three runs and cover
cache encoding during prefill. The previous encoder was timed at 16 and
64 tokens. The long cache-build figures exclude model forward and attention.

Packed outputs matched the Torch encoder for all tested widths and tables.
The new replay matched the previous Metal replay exactly on the targeted
BF16 and FP16 rounding probes. CUDA and full-model generation speed were
outside this measurement.

```sh
python scripts/benchmark_sealkv_mlx.py --long-prefill-repeats 3 \
  --output research/sealkv_mlx_fused_final.csv
```

### Direct decode replay on Metal

The cache passes the protected sink, packed spans and dense tail into the
replay kernel. The kernel places them in the attention input tensors in
chronological order. Each SIMD group reconstructs one head row. The
Hadamard stages use lane shuffles and register butterflies. The existing MLX
attention call consumes those tensors.

Before the first decode after chunked prefill, the cache coalesces a history
with more than four packed spans. Subsequent decode steps reuse the coalesced
history. When a new seal creates a fifth span during decode, the cache joins
the smallest adjacent pair. The grouping changes the packed allocations
without changing the payload bytes or metadata.

Warm batch-1 medians in milliseconds per layer, over 21 samples per
configuration on the same Apple M6. The baseline is the fused encoder and
replay at commit `933c521`.

| History | Context | K2V2 rate-2 before → after | K3V2 rate-3 before → after |
|---|---:|---:|---:|
| Contiguous packed history | 32K | 4.813 → 2.274 | 4.976 → 2.347 |
| Contiguous packed history | 64K | 9.498 → 4.356 | 9.800 → 4.559 |
| Contiguous packed history | 128K | 19.388 → 9.129 | 20.056 → 9.350 |
| First decode with 512-token packed spans | 32K | 5.468 → 2.575 | 5.610 → 2.723 |
| First decode with 512-token packed spans | 64K | 10.671 → 5.049 | 10.977 → 5.343 |
| First decode with 512-token packed spans | 128K | 21.734 → 10.514 | 22.427 → 11.146 |

The fragmented-history timing includes the one-time packed-span coalescing.
Both benchmarks time the cache append, replay and one MLX attention call.
They use a non-sealing input token. Full-model throughput and CUDA timing
remain open.

```sh
python scripts/benchmark_sealkv_mlx.py --output research/sealkv_mlx_replay_simd_0.csv
python scripts/benchmark_sealkv_mlx.py --packed-span-blocks 32 \
  --output research/sealkv_mlx_replay_simd_32.csv
```

### Fused prefill preparation on Metal

The inverse rotation reads the input dtype directly and writes signed FP32
rows. A block-centering kernel writes the packed mean, BF16 mean step and
FP32 residual together. The Viterbi encoder loads the residual and applies
its row normalization in threadgroup memory. The trellis, codebook and
packed record format stay the same.

Median milliseconds per layer for batch-1 cache construction on Apple M6,
relative to merged commit `88360cc`. The long-context rows use three timed
runs per configuration. They time cache construction during prefill and
exclude the model forward and attention.

| Tokens encoded | K2V2 rate-2 before → after | K3V2 rate-3 before → after |
|---|---:|---:|
| 64 | 0.721 → 0.589 | 0.612 → 0.557 |
| 32K | 231.518 → 203.102 | 210.763 → 185.784 |
| 64K | 461.478 → 408.941 | 420.051 → 373.118 |
| 128K | 927.578 → 819.248 | 844.374 → 747.736 |

Single-token decode medians stayed within 2.4% of the baseline in this run.
CUDA and full-model prefill were outside this benchmark.
All packed fields matched the earlier path on a seeded 32K input for BF16
K2V2 and K3V2 and for the FP16 K4V4 control.

```sh
python scripts/benchmark_sealkv_mlx.py --decode-repeats 5 --long-prefill-repeats 3 \
  --output research/sealkv_mlx_prefill_fused_center.csv
```

### Packed Metal attention on Qwen3

Single-token Qwen3 MLX decode can read packed SealKV records directly from
4K tokens onward with head width 128, K2V2 or K3V2, and one, two or four
query heads per KV head. The initial implementation at `e4f52ce`
reconstructed each tile in the attention dtype and used a separate path for
the protected regions. Prefill and decode with explicit masks use the
existing attention path.

Median milliseconds per layer on Apple M6, batch 1 with BF16 cache input.
Each figure uses 21 runs. The packed kernel and the baseline see the same
synthetic records and append the same token.

| Context | K2V2 rate-2 replay → packed | K3V2 rate-3 replay → packed |
|---|---:|---:|
| 32K | 2.212 → 1.454 | 2.348 → 1.659 |
| 64K | 4.332 → 2.636 | 4.518 → 3.068 |
| 128K | 8.844 → 5.100 | 9.459 → 5.990 |
| 128K, first decode after 512-token spans | 10.300 → 6.540 | 10.991 → 7.633 |

The fragmented case includes the packed-span coalescing performed on the
first decode. The kernel changes floating-point reduction order. Tests
compare the attention result against MLX replay and SDPA, and exercise the
actual Qwen3 generation adapter. CUDA uses its existing implementation.

On the Qwen3-0.6B BF16 checkpoint at revision `c1899de`, full-model decode at 8K went
from 26.40 to 20.71 ms per token for K2V2 and 24.43 to 18.72 ms for K3V2.
The input combines repository documentation and uses 512-token prefill
steps. The variants share the prefilled cache and receive the same input
token at each step. Median timing excludes the first four of 20 steps.
Both presets matched the baseline greedy token on all 20 compared steps.

The updated kernel applies the signed Hadamard transform to the query,
attends to the packed coefficients in FP32, and applies the inverse
transform to the merged value. The transform is orthogonal, so this
preserves the real-arithmetic attention equations. It bypasses the
intermediate BF16 or FP16 rounding of each reconstructed key and value.
The protected regions run in the same tile launch. For fragmented histories
the reducer sums the weighted span outputs without concatenating the large
partial arrays. The stored codes, scales and means stay the same.

The next timings compare the initial and updated packed kernels on the
same seeded records, with four query heads per KV head. Each entry is the
median of 13 paired runs in milliseconds per layer on Apple M6, batch 1.

| Context | K2V2 initial → updated | K3V2 initial → updated |
|---|---:|---:|
| 32K | 1.423 → 1.187 | 1.645 → 1.401 |
| 64K | 2.612 → 2.111 | 3.049 → 2.494 |
| 128K | 5.052 → 4.110 | 5.915 → 4.862 |

With 512-token spans at 128K, the first decode including coalescing fell from
6.540 to 5.892 ms for K2V2 and from 7.633 to 6.560 ms for K3V2, using the same
21-run layout as the initial fragmented-history benchmark.

On the shared 8K Qwen3-0.6B input, the updated kernel reduced median
full-model decode from 17.35 to 14.76 ms per token for K2V2 and from
18.69 to 16.01 ms per token for K3V2. Both presets matched 20 of 20 next-token
choices. Tests compare the optimized attention with a dense FP32 reference
constructed directly from the packed cache before rounding to the model dtype.

```sh
python scripts/benchmark_sealkv_mlx.py --packed-attention \
  --output research/sealkv_mlx_packed_0.csv
python scripts/benchmark_sealkv_mlx.py --packed-attention --packed-span-blocks 32 \
  --output research/sealkv_mlx_packed_32.csv
```

### Metal matrix accumulation for long packed spans

For four query heads per KV head and at least 32,384 packed tokens in one
span, Metal uses FP32 SIMD-group matrix operations for the weighted value
sum. Reconstructed values are staged in their native 16-bit cache dtype,
then converted into FP32 matrix fragments before accumulation. This keeps
the arithmetic FP32 while allowing tiles larger than the former 48-token
float32 staging limit. Shorter spans and smaller head groups use the
48-token scalar path. A decode step can use both paths when a new seal
appends a short span.

The selected tile sizes are 112 tokens for K2V2 at 32K, 96 for K3V2 at
32K, and 112 for both encodings at 64K and above. Median milliseconds per
layer on Apple M6, batch 1, four query heads per KV head, and 25
randomized paired runs. Both sides use the same input query, protected
regions, and packed coefficients.

| Context | K2V2 scalar → matrix | Speedup | K3V2 scalar → matrix | Speedup |
|---|---:|---:|---:|---:|
| 32K | 1.216 → 1.039 | 17.0% | 1.418 → 1.242 | 14.1% |
| 64K | 2.202 → 1.822 | 20.8% | 2.604 → 2.218 | 17.4% |
| 128K | 4.189 → 3.405 | 23.0% | 4.990 → 4.195 | 19.0% |

Interleaving the four query-head warp reductions lowered the merged
matrix path by another 2.9–3.9%. On the same M6 setup, K2V2 moved from
1.022 to 0.992 ms at 32K, 1.825 to 1.756 ms at 64K, and 3.465 to
3.345 ms at 128K. K3V2 moved from 1.323 to 1.282 ms, 2.400 to 2.332 ms,
and 4.605 to 4.457 ms at the same lengths.

The kernel now specializes its shared-memory buffer to the selected tile
instead of reserving the largest tile for every launch. A 96-token tile
then reduced K2V2 by another 0.9–2.7% and K3V2 by 9.4–10.5% across the
same three lengths. Median K3V2 times fell from 1.277 to 1.167 ms at 32K,
2.330 to 2.123 ms at 64K, and 4.456 to 4.034 ms at 128K.

Folding the softmax scale into the query registers and retaining only the
four real score rows for K2V2 added a final 0.5–1.1% K2V2 improvement and
a smaller 0.2–0.4% reduction for K3V2. The K3V2 fragment retains all eight
score rows because that layout measured slightly faster for its 3-bit
decode path.

The 32K parity test compares the mixed matrix and scalar result with an
FP32 reconstruction of the packed cache and verifies the appended cache
against the replay path. These timings cover the layer kernel. Full-model
timing for the four-query geometry and CUDA timing remain open.

## What the source and papers show

| Failure mode | Evidence and diagnostic |
|---|---|
| Key errors perturb token selection | In the probe, K3V2 reduced median attention-output NMSE by 71%. K2V3 reduced it by 4%. SealKV Appendix E likewise reports WikiText-2 model KL of 0.0072 for K3V2 and 0.0156 for K2V3 at equal storage. Compare both asymmetric directions on the target workloads. [SealKV Appendix E](https://arxiv.org/html/2612.02036v1#A5.SS1) |
| Two-bit encoding optimizes the wrong error | The Torch, CUDA and MLX encoders minimize squared coordinate error after rotation. Query covariance is generally anisotropic in those coordinates, even when the rotated cache has a roughly Gaussian marginal. Raw K MSE can fall while attention error rises. Measure QK errors, attention KL and output error as separate quantities. [Torch codec](../gptqmodel/utils/sealkv.py#L39), [CUDA codec](../gptqmodel/utils/sealkv_cuda.py#L63), [OSCAR](https://arxiv.org/abs/2605.17757), [KVQuant](https://arxiv.org/abs/2401.18079) |
| The same normalization is used across rates | Every row gets population standard deviation and a Gaussian-targeted scale of `std / 2` chosen before Viterbi. The chosen path can have the wrong amplitude or project too strongly on query directions. Measure signed logit error, reconstructed residual norm and scale ratio by head, layer and token age. Simple MSE scale refit, RMS and fixed gains showed limited or inconsistent attention gains here. [Scale selection](../gptqmodel/utils/sealkv.py#L170), [KVarN](https://arxiv.org/abs/2606.03458), [TurboQuant](https://arxiv.org/abs/2504.19874) |
| The shared table and fixed boundary constrain rate-2 paths | CPTC uses the same 1,024-entry mapping for K2 through K4. The taps in SealKV are the rate-4 pair in the CPTC coefficient table. K2 has 256 predecessor states and four branches per state. The encoder uses a short unconstrained pass to pick a single tail-biting boundary. Test rate-2 taps first, then fit the table or try multiple boundaries offline to bound search loss. Both multiple-boundary search and increasing the 10-bit window would raise encoding cost. [CPTC coefficients](../gptqmodel/quantization/cptc.py#L16), [CPTC](https://arxiv.org/abs/2611.22019), [QTIP](https://arxiv.org/abs/2406.11235) |
| Outliers and shared offsets act differently | SealKV subtracts the stored INT4 block mean from both K and V. The mean is shared across 16 positions, so an uncompensated key mean error changes relative mass between blocks. The higher-precision mean ablation failed to improve output NMSE here. Query-weighted tail outliers, RoPE phase, and the first tokens and blocks beyond the protected regions remain worth profiling. KIVI identifies different K/V outlier structures, and RotateKV combines a structured rotation with sink protection. [SealKV Appendix E](https://arxiv.org/html/2612.02036v1#A5), [KIVI](https://arxiv.org/abs/2402.02750), [RotateKV](https://arxiv.org/abs/2501.16383) |
| The tested runtime path matters | The native CUDA path fuses unpack, reconstruction and attention. The MLX path materializes the active dense cache before existing attention. Torch and MLX seal a full 16-token block when the trailing span first exceeds 256. A CPU check at length 385 produced a 128-token sink, one packed block, and a 241-token tail. The paper’s quality protocol describes a 256–271-token BF16 window and its serving implementation has a separate staged schedule. Measure both schedules as explicit controls. In CUDA, extending the tail beyond 256 requires revisiting the six dense splits as well as the Python cache constants. [Cache staging](../gptqmodel/utils/sealkv.py#L270), [CUDA tile split](../gptqmodel/utils/sealkv_cuda.py#L488), [MLX cache](../gptqmodel/utils/sealkv_mlx_cache.py#L140), [SealKV protocol](https://arxiv.org/html/2612.02036v1#A3) |

Initial prefill returns the original dense K/V to attention while building the packed cache. GPU parity should compare the fused kernel with dense attention over the **same decoded records** before comparing those decoded records to BF16 K/V. Exercise all supported bit pairs, wraparound at the end of each row, GQA, masks, short versus long split schedules, and steps that seal a block. The native and paper codebooks and arithmetic deserve a controlled parity comparison. For example, the repository constructs a BF16-rounded table and feeds FP32 residuals to the encoder. SealKV Appendix H describes a compact table and FP16 encoder inputs for the paper backend. [Prefill and decode routing](../gptqmodel/utils/sealkv.py#L318), [SealKV Appendix H](https://arxiv.org/html/2612.02036v1#A8)

The K2–K4 gap is plausible even with correct kernels. An ideal unit-variance Gaussian source has squared-error distortion proportional to \(4^{-b}\), and finite trellises face additional constraints. In this probe, raw sealed-key NMSE at K3 and K4 was 30% and 7% of K2’s respectively. Task accuracy can nevertheless saturate once logit noise is small enough. Report the error in key logits and model outputs alongside discrete task scores. [QTIP](https://arxiv.org/abs/2406.11235), [CPTC](https://arxiv.org/abs/2611.22019)

## The key scale fit

Let \(r_i\) be the rotated key residual for token \(i\) after subtracting its **stored** block mean. Let \(c_i\) be the codebook values from the current 2-bit Viterbi path, and let \(s_i\) be its existing BF16 scale. A query \(q\) in the same basis incurs logit error \(q^\top(s_i c_i-r_i)/\sqrt D\). With \(C=\mathbb E[qq^\top]\), the scale that minimizes mean squared logit error for a fixed path is

\[
s_i^*=\frac{c_i^\top C r_i}{c_i^\top C c_i}.
\]

Estimate \(C\) offline over the query heads mapped to each KV head. Shrink the estimate toward the identity and represent it as \(C\approx\delta I+U\Lambda U^\top\) using a few leading directions. Then the numerator and denominator only need two ordinary dot products and low-rank projections of \(r_i\) and \(c_i\). At \(D=128\), four directions require 1,024 projection multiply-adds per sealed key. The current Viterbi pass evaluates 131,072 branches per key. These counts describe the arithmetic, and a seal-time GPU benchmark will capture launch, memory and scheduling costs. Evaluate with the actual BF16-rounded scale, constrain it to a valid range, and use the original scale on ill-conditioned rows. Start with a seal-time postpass, then measure whether to fuse the reduction into the CUDA encoder or schedule it earlier during the dense window. The packed bytes, K2 index extraction, and fused attention code can all be reused. A calibration file would add fixed model metadata, with no additional per-token cache bytes or attention reads. [Normalization and encoder](../gptqmodel/utils/sealkv_cuda.py#L193), [Fused unpack and dequantization](../gptqmodel/utils/sealkv_cuda.py#L376), [OSCAR](https://arxiv.org/abs/2605.17757)

For stronger calibration, account for softmax sensitivity. For dense attention probabilities \(p_i\), output \(o=\sum_i p_i v_i\), and first-order perturbations \(\Delta\),

\[
\Delta o\approx\sum_i p_i\Delta v_i+\sum_i p_i(v_i-o)\Delta s_i^{\text{logit}}.
\]

Softmax KL locally uses \(\tfrac12\Delta s^\top(\operatorname{diag}(p)-pp^\top)\Delta s\). This accounts for cancellation of a common logit shift. For a separable encoding proxy, estimate a static diagonal key metric from \(p_i(1-p_i)q_d^2/D\) for KL, or \(p_i^2\lVert v_i-o\rVert^2 q_d^2/D\) for output error. Apply such weights to each squared-error branch cost if the scale-only fit plateaus. A dense metric directly inside Viterbi couples channel errors and breaks the current additive recurrence. An offline basis change such as OSCAR or structured rotation as in RotateKV may help regain a diagonal approximation. Dense rotations or new per-token residual formats would require separate native performance evidence. [OSCAR](https://arxiv.org/abs/2605.17757), [RotateKV](https://arxiv.org/abs/2501.16383), [TurboQuant](https://arxiv.org/abs/2504.19874)

## CPU measurements

The probe used Qwen3-0.6B revision `c1899de289a04d12100db370d81485cdf75e47ca`, with BF16 model projections and post-RoPE Q/K. It sampled one KV head in each of layers 0, 13 and 27, and all query heads mapped to each sampled KV head. One repository document supplied calibration and three others supplied held-out activation captures. Each prompt used 768 tokens. The experiment reconstructed tokens 128 through 479 in contiguous 16-token blocks and measured the last 32 queries against the causal history in FP64. All modes saw identical source activations and protected tokens. This isolates attention distortion from autoregressive error accumulation and GPU arithmetic. It is a small set of technical documents, and neither the model size nor workloads were supplied by the user.

The table reports median paired ratios relative to K2V2 across nine prompt-layer samples. Lower is better. KL is over attention weights, and NMSE is squared attention-output error divided by reference output energy.

| Variant | QK logit MSE | Attention KL | Output NMSE |
|---|---:|---:|---:|
| Current K2V2 | 1.000 | 1.000 | 1.000 |
| K3V2 | 0.280 | 0.266 | 0.292 |
| K2V3 | 1.000 | 1.000 | 0.965 |
| K3V3 | 0.280 | 0.266 | 0.225 |
| K4V2 | 0.072 | 0.066 | 0.118 |
| K4V4 | 0.072 | 0.066 | 0.063 |
| Rate-2 CPTC table on K and V | 1.000 | 0.939 | 0.880 |
| Euclidean scale fit on K | 0.998 | 1.015 | 0.995 |
| Query-diagonal Viterbi and scale fit on K | 0.960 | 0.931 | 1.046 |
| One-direction query-covariance scale fit on K | 0.880 | 0.701 | 0.803 |
| Four-direction query-covariance scale fit on K | 0.856 | 0.650 | 0.780 |
| Eight-direction query-covariance scale fit on K | 0.840 | 0.620 | 0.805 |
| Full query-covariance scale fit on K | 0.686 | 0.567 | 0.587 |
| Rate-2 table on K/V with four-direction scale fit on K | 0.850 | 0.635 | 0.633 |

The four-direction fit lowered output NMSE in all nine samples. Combining it with the rate-2 table lowered median output NMSE further, with improvements in six of nine samples and a worst regression of 49%. The full covariance fit lowered QK MSE in all nine, attention KL in eight, and output NMSE in seven, even as raw key reconstruction NMSE rose 29% at the median. The rate-2 table alone lowered attention KL and output NMSE in six of nine. Refit of the 4-bit block mean after path selection changed output NMSE by under 1% at the median. A seed selected on the calibration prompt showed little transfer. The probe's baseline matched the source `SealKVLayer._seal` and `_read` bit-for-bit on a seeded FP32 block at widths 2, 3 and 4. A separate seeded FP32 fixture produced bit-identical replay from dense and factored versions of the same covariance fit.

## Native experiment order

1. **Calibrated K2V2.** Run the covariance scale fit with low-rank factors and keep K/V payload at 2/2. Test both covariance fit and a fixed rate-2 table individually before combining them. For the table-only trial, `0x41C0, 0x41C0` is the rate-2 pair with the current table construction, depth, and 1,024-entry footprint. Use a shared table in the K2V2 trial so the per-layer attention lookup working set stays the same. Keep the paper’s table as the baseline. [CPTC table source](../gptqmodel/quantization/cptc.py#L16)
2. **Key precision controls.** Sweep BF16, K2V2, K3V2, K2V3, K4V2, K2V4, K3V3 and K4V4 against matched model weights, prompts, sampling seeds and protection policies. For a slightly higher rate, rank layers by measured output or model KL sensitivity and try K3V2 in a small fraction of them. GPT-QModel currently uses one bit pair for the whole cache, so this needs a per-layer policy fixed at cache creation. A layer-level choice allows uniform kernels inside each layer and avoids tag branches within a packed tile. [Codec policy](../gptqmodel/utils/sealkv.py#L20), [Key-weighted mixed precision](https://arxiv.org/abs/2502.15075), [Kitty](https://arxiv.org/abs/2511.18643)
3. **Prove the speed constraint.** At head dimension 128, the current separate tensor records cost \(b+16/128+4/16+16/(16\cdot128)=b+0.3828125\) bits per sealed coordinate, before protected tokens, arena slack and shared tables. Promoting K in one eighth of layers to 3 bits adds 0.0625 bits per K/V coordinate, about 2.6% of sealed bytes for equally sized layers. Track actual memory alongside throughput. Supplement the existing quality benchmark with the asymmetric cases, long-context retrieval and sampled long reasoning. Use identical context and batch shapes for decoder throughput, including batch 1 and the production batch, and measure prefill and seal-step p95/p99 separately. The paper reports lookup-limited CUDA attention, so matching storage and instruction count is grounds for a benchmark, and hardware results determine whether the candidate preserves throughput. [Quality benchmark](../scripts/benchmark_sealkv_quality.py), [Attention and seal benchmark](../scripts/benchmark_sealkv_attention.py), [SealKV performance](https://arxiv.org/html/2612.02036v1#S4.SS7)

## Reproduction

Run from the checkout root with Torch and Transformers installed. The first run can fetch the public Qwen weights. Add `--local-only` to require a cached copy.

```sh
mkdir -p research
python scripts/benchmark_sealkv_codec.py --revision c1899de289a04d12100db370d81485cdf75e47ca > research/sealkv_k2v2_probe.csv
python scripts/benchmark_sealkv_codec.py --revision c1899de289a04d12100db370d81485cdf75e47ca --extra > research/sealkv_k2v2_extra.csv
python scripts/benchmark_sealkv_codec.py --revision c1899de289a04d12100db370d81485cdf75e47ca --scale-ranks > research/sealkv_k2v2_scale_ranks.csv
```

## Calibration-free encoder variants

These variants use the input being sealed and fixed analytic rules. No candidate estimates persistent query directions, fits a codebook to model activations, or uses a calibration prompt. Queries in the probe serve only to score the result. Each variant keeps the K2V2 payload and the existing scale and mean fields.

**Rate-2 table plus a locally optimized key mean scale** is the first stack to test in production. The table improves the choice of trellis values at 2 bits. The mean-scale choice improves the input to the trellis. For each 16-token key block, the probe tries the current mean quantization step and two smaller BF16 steps, `0.85 ×` and `0.70 ×`. Choose the step that minimizes the mean-vector reconstruction error after INT4 rounding and clipping. For block rows \(x_i\), true block mean \(\mu\), and decoded mean \(\hat\mu\), the pre-encoding residual energy is \(\sum_i\lVert x_i-\mu\rVert^2+B\lVert\hat\mu-\mu\rVert^2\). The choice can only reduce that objective. Its effect on attention depends on the resulting trellis path. The CUDA mean search can be implemented in the existing block-mean kernel, and the fused decoder can read the same records. [Block mean kernel](../gptqmodel/utils/sealkv_cuda.py#L332), [CPTC](https://arxiv.org/abs/2611.22019)

**Two-sided trellis boundary selection** adds a short cost pass over the other side of the circular seam before choosing the initial state. It retains the same final Viterbi pass and packed format. Six extra coordinate steps add roughly 4–5% to the branch evaluations for a 128-coordinate key. An independent FP64 oracle confirmed the selected boundary's optimal path on four seeded 16-coordinate rows. The probe improved raw key NMSE in every sample, but several attention regressions make it a lower priority. A further trial could use a second boundary only when a row's reconstruction error is unusually large. [Current tail-biting encoder](../gptqmodel/utils/sealkv.py#L39), [QTIP](https://arxiv.org/abs/2406.11235)

**Key scale corrections from the key itself** tried moving the BF16 scale toward either the residual-norm match or the scale that preserves its projection onto the original residual. The projection target is \(\lVert r\rVert^2/(r^\top c)\) for residual \(r\) and trellis reconstruction \(c\). The probe used a half step and capped the change at 15%. Both variants worsened median attention error, which argues against a blanket boost of key scales. KVarN uses a different method that normalizes block columns and rows and stores an additional factor. It is worth treating as a separate cache-format experiment if changing the fused decoder is acceptable. [KVarN](https://arxiv.org/abs/2606.03458)

**Scale the shared mean per token** reinterprets the existing fields. Decode as \(s_i(\mu+c_i)\), with the block mean learned from the current block after row normalization, so rows with different magnitudes can share an offset pattern. The storage and count of multiplies and additions match the current expression \(\mu+s_i c_i\). The new semantics need an explicit format choice and corresponding fused and fallback decoders. The experiment with the rate-2 table reduced median output error by 26% in the initial nine samples, with gains in six and a worst regression of 137%. Treat this as an experimental format. The rate-2 table and mean-scale search can both run through the current decoder.

The following ratios combine two CPU sweeps with six evaluation prompts and three sampled layer/head pairs per prompt. The second sweep added CUDA source code, repository instructions, and weight-loader documentation. Each ratio compares a variant to stock K2V2 on the same activation capture. The samples cover several technical text types on Qwen3-0.6B, with end-to-end workload validation still pending.

| Variant | Median QK MSE ratio | Median attention KL ratio | Median output NMSE ratio | Output improved |
|---|---:|---:|---:|---:|
| Rate-2 table on K only | 0.940 | 0.950 | 0.826 | 12/18 |
| Rate-2 table on V only | 1.000 | 1.000 | 0.983 | 12/18 |
| Rate-2 table on both | 0.940 | 0.950 | 0.853 | 12/18 |
| Local key mean scale search | 0.980 | 0.943 | 0.733 | 11/18 |
| Rate-2 table on both plus mean scale search on K | 0.948 | 0.964 | 0.762 | 14/18 |
| Two-sided key boundary | 0.938 | 0.963 | 0.846 | 11/18 |
| Rate-2 table on both plus two-sided key boundary | 0.936 | 0.874 | 0.844 | 15/18 |
| Half-step toward residual norm match on K | 1.034 | 1.056 | 1.076 | 2/18 |
| Half-step toward residual projection match on K | 1.074 | 1.120 | 1.214 | 1/18 |

The table and mean-scale stack lowered QK MSE in 17 of 18 samples. It lowered output NMSE in eight of the initial nine samples and six of the next nine, with a worst output NMSE increase of 66%. The median output improvement from mean-scale search alone was larger on the combined set, with wins in fewer samples. The table and two-sided boundary stack won more often but had a worst output NMSE increase of 104% and a larger seal-time cost to test. These tails matter more than a ranking by the median when deciding on defaults.

For a modest cache-rate increase, promote a strictly capped fraction of high-error key blocks to K3V2. Use an inference-time residual error score from the block and a fixed promotion budget. Keep promoted and ordinary blocks in separately packed tiles to avoid a format decision inside each tile. This preserves the training-free and calibration-free workflow. It is a mixed-rate cache and needs native throughput and quality evidence. [SealKV bit allocation](https://arxiv.org/html/2612.02036v1#A5.SS1)

```sh
python scripts/benchmark_sealkv_codec.py --revision c1899de289a04d12100db370d81485cdf75e47ca --calibration-free > research/sealkv_k2v2_calibration_free.csv
python scripts/benchmark_sealkv_codec.py --revision c1899de289a04d12100db370d81485cdf75e47ca --calibration-free --prompt gptqmodel/utils/sealkv_cuda.py --prompt AGENTS.md --prompt docs/weight-loader.md > research/sealkv_k2v2_additional_prompts.csv
python scripts/benchmark_sealkv_codec.py --revision c1899de289a04d12100db370d81485cdf75e47ca --scaled-mean > research/sealkv_k2v2_scaled_mean.csv
```

## Bounded key allocation without calibration

The probe uses one K3 block in each completed group of four or eight 16-token blocks, with V2 throughout. Each group is scored independently and a partial group stays K2. Compare the first block in each group, the largest pre-encode residual energy, and the largest ratio of residual energy to original key energy. These rules use only keys from the group. Two controls choose based on measured K2 error or measured K3 error reduction. The latter evaluates both widths on every block and is an expensive distortion control. It does not know which errors later queries will amplify.

The group fits in the dense window. A runtime implementation would need to choose the winning block before originals age out, then seal each block on schedule. For a pre-encode score, reduce the squared residuals during block centering and keep those scalars until the group is ready. Batch K2 and K3 rows for encoding and keep decode tiles width-homogeneous. Mixed-width tile layout, ordering, and masks need native validation. At full group utilization, one-in-eight K3 adds 0.0625 bits per combined K/V coordinate, or 2.6% of sealed bytes before layout overhead. One-in-four adds 0.125 bits, or 5.2%. The 768-token probe seals 22 blocks, so it promotes two or five complete blocks respectively.

The probe also tries two table-selection policies at strict K2V2. An expensive control encodes each key block under both CPTC tables and picks the lower squared error. A one-pass policy uses the rate-2 table for the highest residual-energy block in each group of eight. A block-level table selector can use the sign bit of the existing nonnegative BF16 key mean step, with sign-bit extraction and absolute-value recovery, including signed zero. This retains the payload and metadata size. It requires a decoder that understands the tagged mean field and may increase the lookup working set. A uniform rate-2 table is the lower-cost reference.

The sweep covered the same 18 samples as the calibration-free table and reproduced their stock K2V2 results on the newer base. Ratios are paired to stock K2V2. Lower is better.

| Key policy | Median attention KL ratio | Median output NMSE ratio | Output improved | Worst output NMSE ratio |
|---|---:|---:|---:|---:|
| K3V2 everywhere | 0.267 | 0.275 | 18/18 | 0.800 |
| One in four, first block | 0.844 | 0.809 | 14/18 | 1.184 |
| One in four, pre-encode relative residual energy | 0.790 | 0.836 | 16/18 | 1.041 |
| One in four, measured K2 error | 0.853 | 0.864 | 16/18 | 1.147 |
| One in eight, first block | 0.959 | 0.975 | 12/18 | 1.013 |
| One in eight, pre-encode relative residual energy | 0.942 | 0.946 | 17/18 | 1.001 |
| Rate-2 table on all K2 blocks | 0.950 | 0.826 | 12/18 | 1.586 |
| Adaptive table control, two K2 encodes | 0.929 | 0.816 | 11/18 | 1.590 |
| Rate-2 table on one high-energy block in eight | 0.992 | 0.990 | 13/18 | 1.316 |

Relative residual energy is the best candidate to carry forward if a higher cache rate is acceptable. At one in four, it reduced median attention KL by 21.0% and output NMSE by 16.5%. Its worst output regression was 4.1%. At one in eight the gains were about 6% and 5%, and the one measured output regression was under 0.1%. The deterministic first-block policy had stronger median output improvement at one in four and a worse tail. The extra encodes in the adaptive-table control improved median output NMSE by only about one percentage point relative to the uniform rate-2 key table, with fewer samples improved. That makes the adaptive table a poor candidate for the fast path.

```sh
python scripts/benchmark_sealkv_codec.py --revision c1899de289a04d12100db370d81485cdf75e47ca \
  --budgeted-keys --prompt README.md --prompt docs/cptc.md \
  --prompt docs/transformers5-model-ports.md --prompt gptqmodel/utils/sealkv_cuda.py \
  --prompt AGENTS.md --prompt docs/weight-loader.md > research/sealkv_k2v2_budgeted_keys.csv
```

## Prefill and decode cost

The CPU probe ranks quality candidates. It cannot establish native throughput. Use stock K2V2 as the same-device timing baseline. Keep K3V2 and K4V4 as quality and memory controls. Record batch 1 and a production-sized batch at 4K, 16K and 64K where supported, then repeat on the target GPU and workload.

| Candidate | Prefill and seal work | Decode considerations |
|---|---|---|
| Uniform rate-2 table on K and V | One trellis pass per row using the existing schedule | Same single lookup table shape and layout |
| Add a local key mean-scale search | Two additional mean quantization candidates per 16-token block in the centering kernel. One trellis pass per row | Existing mean and scale records and fused decoder |
| K3 quota chosen before encoding | One encode per key. Both widths have 1,024 branch candidates per coordinate at depth 10. Group scoring and separate width dispatch still cost time | More packed key bytes, mixed-width placement, and an extra dispatch or tile path to measure |
| K3 quota chosen after measuring K2 error | All K2 encodes plus a K3 encode for each promotion. At a one-in-eight quota this is up to 12.5% more key-row trellis passes, and the policy also decodes K2 to measure error | Same mixed-width considerations |
| Adaptive table from both K2 reconstructions | Two K2 encodes per key block in the control, plus error scoring | Table selection and potentially a larger lookup working set |

Measure end-to-end time to first token and prompt throughput with sealing enabled. Measure steady-state tokens per second and median, p95 and p99 inter-token latency with the normal serving entry point. Time sealing steps separately so a 16-step cadence cannot hide spikes in the median. The existing `--prefill-seal`, `--decode-step`, `--seal-latency` and `--cuda-graph` modes provide attribution. For a candidate whose kernel needs new layout or dispatch, retain it only after checking runtime performance and held-out generation quality on the same prompts. [Native benchmark driver](../scripts/benchmark_sealkv_attention.py), [SealKV kernel and serving protocol](https://arxiv.org/html/2612.02036v1#A3)

## Checkpoint-only balancing of RoPE pairs

**SealKV QK-Balanced Rate** is Qubitium’s checkpoint-only balancing variant.
Select it with `kv=SealKVConfig.qk_balanced_rate2()` on Qwen3 MLX with head
dimension 128. Layer 0 uses balanced Q/K normalization weights throughout
prefill and decode. All layers use the shared rate-2 table. The sibling presets
`SealKVConfig.qk_balanced_rate3()` and `SealKVConfig.qk_balanced_rate4()`
apply the same layer-0 transform to K3V3 and K4V4, using shared
`cptc-rate3` and stock `cptc` respectively. Both use the existing MLX
cache replay and dense attention path. The quality measurements below cover K2V2.

When citing this variant, credit Qubitium, *SealKV QK-Balanced Rate*,
GPT-QModel (2026), alongside the original SealKV paper.

For each Qwen3 rotary pair, take the RMS of its two query-normalization gains
and likewise its two key-normalization gains. Scale the key pair by the square
root of the query-to-key RMS ratio, divide all scales by their geometric mean,
and clamp to [0.5, 2]. Encode the scaled keys with shared rate-2. The probe
divides reconstructed keys by the same scales. A packed implementation could
apply the reciprocal on the query side. Values use ordinary shared rate-2.

The expanded Qwen3-0.6B screen used eight technical documents, two disjoint
768-token windows each, seven layers and all eight KV heads. It evaluated
the final 32 queries, sealing positions 128 through 479. For each matched
head/window, divide balanced attention-output NMSE by the smaller NMSE of
native K2V2 and plain shared rate-2. A document wins if its median of those
16 ratios is below one.

| Layer | Documents won | Head/windows won | Worst document median | Worst individual ratio |
|---|---:|---:|---:|---:|
| 0 | 8/8 | 128/128 | 0.038 | 0.29 |
| 4 | 8/8 | 104/128 | 0.80 | 3.48 |
| 9 | 8/8 | 96/128 | 0.95 | 2.46 |
| 13 | 4/8 | 66/128 | 1.15 | 2.13 |
| 18 | 0/8 | 39/128 | 1.23 | 3.47 |
| 23 | 2/8 | 60/128 | 1.11 | 3.58 |
| 27 | 0/8 | 31/128 | 1.62 | 15.84 |

First-layer long-context replay on one repository document stream gave the
following median paired output-error ratios across all eight KV heads.
Every tested head improved against both baselines at every length.

| Context | Balanced / native K2V2 | Balanced / shared rate-2 |
|---|---:|---:|
| 32K | 0.142 | 0.194 |
| 64K | 0.190 | 0.151 |
| 128K | 0.116 | 0.135 |

Layer 0 is the strongest candidate for end-to-end validation. Layers 4 and
9 merit individual trials. Layer selection is empirical even though computing
the scales requires only checkpoint weights. Independent workloads, other
checkpoints, generation accuracy and native prefill/decode speed remain open.

Run the screen with the pinned Qwen3-0.6B checkpoint cached locally. The
short-context documents used the working tree at dce130c. Long replay pins
its source corpus to that commit. Raw [expanded results](../research/sealkv_rope_pairs_expanded.csv)
include all three encoders. The long-context files use the head number as suffix.

```sh
python scripts/benchmark_sealkv_rope_pairs.py --expanded
for head in 0 1 2 3 4 5 6 7; do
    python scripts/benchmark_sealkv_rope_pairs.py --head "$head"
done
```

## Value-Contrast Rate-2

Select `kv=SealKVConfig.value_contrast_rate2()` for the experimental MLX
two-direction fit. A directly constructed MLX SealKV cache fits every
sealed block. On mlx-lm's Qwen3.5-MoE model class, which also loads
Qwen3.6-35B-A3B, generation fits full-attention layers 3 and 7, uses
plain shared rate-2 for other full-attention layers, and retains
the model's recurrent caches for linear attention. Other supported
dense MLX models fit every layer when this preset is selected.

Center the values of each 16-token block and take the top two eigenvectors
of their token Gram matrix as columns of U. For fixed trellis codes C and
initial key reconstruction error E, fit scale adjustments d by minimizing

    ||R||²_F + 4 ||UᵀR||²_F + ||diag(d) C||²_F,   R = E − diag(d) C.

The encoder clamps the resulting scales to nonnegative values and stores them
in the existing BF16 scale fields. Decoding uses the ordinary shared rate-2
format. On Metal, two SIMD kernels perform the eigenproblem and scale solve
on the GPU. The CPU backend uses MLX linear algebra.

When citing the extensions, credit Qubitium, *SealKV QK-Balanced Rate and
SealKV Value-Contrast Rate-2*, GPT-QModel (2026), alongside the
[original SealKV paper](https://arxiv.org/abs/2612.02036).

### Initial CPU-assisted fit against stock K2V2

Stock uses 2-bit keys and values with the default CPTC codebook. Shared uses
the rate-2 codebook alone. Fit adds the value-contrast scale solve. Quality
ratios below one improve on stock. Each ratio is a median over paired head
and document measurements at layers 3 and 7 of BF16 Qwen3.6-35B-A3B
(`345d467b`). The short screen covers ten documents and both KV heads.
The three long contexts are nested prefixes of one document stream, with
the final 32 causal queries scored at each length. Measurements use fixed
activations and the CPU-assisted implementation at b33bd43f8.

| Context | Encoder | Attention KL / stock | Output NMSE / stock | Output wins vs stock |
|---:|---|---:|---:|---:|
| 768 | stock | 1.000 | 1.000 | — |
| 768 | shared | 0.975 | 1.008 | 18/40 |
| 768 | fit | 0.884 | 0.869 | 31/40 |
| 32,768 | stock | 1.000 | 1.000 | — |
| 32,768 | shared | 0.992 | 1.013 | 0/4 |
| 32,768 | fit | 0.908 | 0.857 | 4/4 |
| 65,536 | stock | 1.000 | 1.000 | — |
| 65,536 | shared | 1.004 | 1.013 | 2/4 |
| 65,536 | fit | 0.910 | 0.819 | 4/4 |
| 131,072 | stock | 1.000 | 1.000 | — |
| 131,072 | shared | 1.039 | 1.097 | 1/4 |
| 131,072 | fit | 0.928 | 0.857 | 4/4 |

The Apple M5 Ultra timing measures one full-attention layer, batch 1,
two KV heads, 16 query heads and width 256. Each run constructs a cache
from identical BF16 inputs, then performs 512 synchronized one-token
cache updates and attention calls. Decode includes subsequent 16-token
seals. The first two timings are medians over six runs. The last column
uses median paired total time relative to stock. It excludes model
projections, recurrent layers, MoE execution and token sampling.

| Prompt | Encoder | Cache build (ms) | 512 decode steps (ms) | Total vs stock |
|---:|---|---:|---:|---:|
| 32,768 | stock | 15.7 | 190.0 | +0.0% |
| 32,768 | shared | 15.7 | 189.8 | -0.0% |
| 32,768 | value_contrast | 58.5 | 204.2 | +27.4% |
| 65,536 | stock | 31.3 | 292.0 | +0.0% |
| 65,536 | shared | 31.3 | 292.1 | -0.1% |
| 65,536 | value_contrast | 114.5 | 310.8 | +31.3% |
| 131,072 | stock | 62.5 | 474.1 | +0.0% |
| 131,072 | shared | 62.5 | 474.0 | +0.2% |
| 131,072 | value_contrast | 240.6 | 490.2 | +36.7% |

The initial solve cost is spread over generated tokens. Continuing to
generate also seals new blocks every 16 tokens. Both costs count toward
the observed total. The decoder uses the existing representation, so the
fit itself supplies no per-token computational saving to repay its encoder
work. Full-model serving latency remains unmeasured.

[Raw quality pairs](../research/sealkv_value_contrast_quality.csv) ·
[Raw timing pairs](../research/sealkv_value_contrast_amortization.csv) ·
[Timing benchmark](../scripts/benchmark_sealkv_value_contrast.py)

### Metal two-direction scale fit

The first custom kernel uses a 32-lane SIMD group for each 16-token block.
Sixteen lanes update the value Gram matrix and sixteen accumulate the
eigenvectors during Jacobi rotations. Register shuffles exchange columns
without an intermediate CPU read. The kernel writes only the two leading
directions. The second kernel uses SIMD shuffles to eliminate the damped
16-by-16 key-scale system and writes the adjusted BF16 scales. Gram
products and the right-hand side use MLX GPU operations.

On the Apple M5 Ultra, the following are median times in milliseconds for
a single 16-token seal (32 trials), or for a fresh cache build (six trials).
Methods were interleaved on identical inputs. The final column compares
the paired total of cache build plus 512 one-token decode steps with stock
K2V2, including new seals.

| Tokens | Stock K2V2 | Shared rate-2 | CPU-assisted fit | Metal fit | Fit speedup | Total overhead vs stock |
|---:|---:|---:|---:|---:|---:|---:|
| 16 | 0.286 | 0.286 | 0.806 | 0.524 | 1.50× | — |
| 32,768 | 15.636 | 15.640 | 57.276 | 17.835 | 3.21× | +3.6% |
| 65,536 | 31.155 | 31.147 | 113.349 | 36.132 | 3.14× | +3.3% |
| 131,072 | 62.104 | 62.136 | 239.373 | 72.071 | 3.32× | +3.1% |

On fixed Qwen3.6-35B-A3B activations, median output-error reductions
against stock K2V2 were 13.1% at 768 tokens and 14.3%, 18.1%, and 14.3%
at 32K, 64K and 128K. The Metal fit won 31/40 short and 12/12 long
comparisons. Both KL and output NMSE differed by less than 0.002%
relative to the CPU-assisted fit on every pair. These are per-layer
measurements. Full-model serving throughput remains unmeasured.

[Paired Metal timings](../research/sealkv_value_contrast_metal_timing.csv) ·
[Paired Metal quality](../research/sealkv_value_contrast_metal_quality.csv)

### Compiling the Metal fit and reusing the code Gram diagonal

Each diagonal element of the code Gram matrix is already the squared norm of
one code row. Reading that diagonal removes a second reduction over the head
dimension. MLX compiles the GPU fit so it can fuse the operations surrounding
the two SIMD solves.

Warm per-layer encode/cache-build medians in milliseconds on the M5 Ultra,
batch 1, two KV heads of width 256. The six paired long-context runs rotate
method order. The 16-token row uses 32 repetitions of a single seal.

| KV tokens | Stock K2V2 | Previous Metal fit | Compiled fit |
| ---: | ---: | ---: | ---: |
| 16 | 0.422 | 0.909 | 0.903 |
| 32K | 15.614 | 17.767 | 17.152 |
| 64K | 31.146 | 36.126 | 34.938 |
| 128K | 62.263 | 72.207 | 69.961 |

These measurements exclude cold compilation and decode. The small difference
on a single seal is within timing variability.
