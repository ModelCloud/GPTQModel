# FITQ trellis quantization

FITQ ("Fewest-Instruction Trellis Quantization",
[github.com/Morrowmake/fitq](https://github.com/Morrowmake/fitq), `FORMAT.md`
v1.0, Copyright 2026 Morrowmake, CC BY 4.0) stores every linear as 16 x 16
tiles of a tail-biting trellis code in a Hadamard-rotated basis, with one fp16
scale per output row. Each decode step turns a 32-bit window of the bit stream
into four unsigned 8-bit values with one or two 32-bit multiplies, masks and
adds: no lookup table, no shared memory, and the result is already an integer
that tensor cores or `dp4a`-class units can consume.

FITQ publishes its decoder only. Everything on the encode side here (the beam
search, the Hessian solve and the scale choice) is GPT-QModel's own, written
from the specification. The 19 normative vectors of `FORMAT.md` §6.8 are
checked in as `tests/fixtures/fitq_spec_vectors.json` and decoded bit for bit
by `tests/test_fitq_codec.py`.

## Usage

```python
from gptqmodel import CalibrationConfig, FITQConfig, GPTQModel

model = GPTQModel.load("ibm-granite/granite-3.1-1b-a400m-instruct", FITQConfig(bits=3))
model.quantize(CalibrationConfig(dataset=calibration, batch_size=4))
model.save("granite-fitq-t3")

model = GPTQModel.load("granite-fitq-t3")  # AUTO: native kernels on CUDA/ROCm
```

| `bits` | Code type | Family | Default beam (`keep`) |
| --- | --- | --- | --- |
| 2 | `t2` | SyAv (monolithic trellis) | 2048 |
| 2.5 | `t2p5` | SyAv | 512 |
| 3 | `t3` | SyAv | 128 |
| 3.5 | `t3p5` | split trellis Q2 + 2 fine bits | 1024 |
| 4 | `t4` | split trellis Q3 + 2 fine bits | 1024 |
| 5 | `t5` | split trellis Q3 + 3 fine bits | 1024 |
| 6 | `t6` | split trellis Q3 + 4 fine bits | 1024 |

`dynamic` may give a module its own `bits` (for example
`{r"+:.*down_proj.*": {"bits": 3.5}}`); every other FITQ option is global.
Matrix dimensions must be multiples of 16.

## Quantization flow

```mermaid
flowchart TD
    A[FITQProcessor: H = mean x^T x per module, shared-input dedup] --> B[Rotate: W~ = V W U^T, H~ = U H U^T]
    B --> C[s_row = RMS of each W~ row]
    C --> D[Damped inverse-Cholesky factor of H~]
    D --> E{16-column block loop}
    E --> F[Encode the block's tiles: tail-biting beam search, native kernel]
    F --> G[Feed the block error into the remaining columns]
    G --> E
    E --> H[Optional: closed-form row-scale refit for the chosen codes]
    H --> I[FITQLinear.pack]
```

* **Rotation** follows the format's converter rule (§7.2): `rot_in` is the
  largest power of two dividing K (capped at 4096) and `rot_out` is
  min(128, largest power of two dividing N). Input signs depend only on the
  seed and the width, so modules that read the same activation share one sign
  vector, as §7.3 requires. The output rotation does not change
  `tr(E H E^T)`.
* **Encoder.** Each ring is encoded twice. Pass 1 warms the beam up on the
  ring's last 16 steps, runs the whole ring and reads the final `L - kS`
  bits. Pass 2 starts from those bits and forces the last steps to write them
  again, so the stored stream is tail-biting-consistent. Survivors expand
  every branch; each keeps its best `4096 / keep` children and a bitonic sort
  selects the next `keep`. Split-trellis codes choose their fine bits per
  value in closed form. The native kernel matches the Torch reference
  (`encode_rings_reference`) to within 1-3% MSE (the per-parent child cap is
  the only approximation) and encodes 6,000-9,000 tiles/s on an RTX 4090 and
  2,000-3,000 tiles/s on a Radeon AI PRO R9700.
* **Row-scale refit.** With the codes fixed, a row's Hessian error depends
  only on its own scale, so `s* = (w H c^T) / (c H c^T)` is exact per row.
  `refit_scales=True` keeps the refit only when it lowers the error. It is
  off by default: on Granite-3.1-1B-A400M t3 it lowered the layer proxy error
  about 4% but left the model's KL to BF16 unchanged and scored lower on
  GSM8K Platinum (17.2% vs 20.7%).

## Inference

| Kernel | Backend | Tokens | Path |
| --- | --- | --- | --- |
| `FITQLinear` | `fitq_torch` | any | Decode W~ once (cached), rotate x, `F.linear`, unrotate. CPU, CUDA, ROCm, MPS. |
| `FITQCudaLinear` | `fitq_cuda` | 1-8 | GEMV: each warp decodes a tile row in registers; fp32 FMA with x~ staged in shared memory. |
| | | 9-64 | Fused tile decode into shared memory as exact bf16 integers, then `mma.sync.m16n8k16` (SM80+) or `v_wmma_f32_16x16x16_bf16` (gfx1200/gfx1201). |
| | | > 64 | Decode to a bf16 workspace, vendor GEMM. |

All `FITQCudaLinear` paths run as one `torch.ops.gptqmodel_fitq.forward` call:
input rotation (register/shuffle/shared-memory FWHT), the matmul, and one
epilogue that removes the centre through `sum(x~)`, applies `unit * s_row`,
the inverse output rotation and the bias. The integer GEMV/MMA paths keep
`q - floor(c)` in the inner loop and remove the fractional centre in the
epilogue, which is the integer form of `FORMAT.md` §9.3.

AUTO selects `FITQCudaLinear` on CUDA and ROCm and `FITQLinear` elsewhere;
`backend="fitq_torch"` forces the portable path. When the native extension
cannot be built, `FITQCudaLinear` falls back to the Torch path.

## Checkpoint layout

One FITQ `packed` record (§5.1) per module, stored as integer buffers so no
loader dtype cast can round them:

| Buffer | Shape | Content |
| --- | --- | --- |
| `fitq_streams` | `[(N/16)*(K/16), W]` int32 | Tile streams, row-major tile order (§5.1) |
| `fitq_s_row` | `[N]` int16 | fp16 bit patterns of the row scales |
| `fitq_sign_in`, `fitq_sign_out` | `[ceil(K/32)]`, `[ceil(N/32)]` int32 | Sign bits (§5.5) |
| `fitq_meta` | `[4]` int32 | Code index, `rot_in`, `rot_out`, fp32 bits of `unit` |

The buffers carry every field a `.fitq` `packed` record needs; a `.fitq`
container writer is not part of this change.

## Measured results

<!-- results:begin -->
Filled in by the evaluation below.
<!-- results:end -->

## Limitations

* `packedrow`, `plain8` and `int8row` storage kinds and the `.fitq`
  container itself are not implemented; embeddings and the output head stay
  unquantized.
* The A8 activation route (`FORMAT.md` §9.2) is not implemented; inference is
  A16 (fp32/bf16 activations).
