# CUDA and HIP linear algebra

GPT-QModel selects standalone kernels for measured input shapes on the NVIDIA
GeForce RTX 4090, NVIDIA GeForce RTX 5090, and AMD Radeon AI PRO R9700.
Measured operations include Cholesky factorization and inverse, symmetric
eigendecomposition, reduced QR and SVD, pseudoinverse, pivoted LU, vector
norms, and rank-2 and batched triangular solves.
Each backend compiles the same CUDA source at first use, with HIP translation for AMD.
The integrated and standalone wheels both include the source.

| Input | Previous route | Current route |
| --- | --- | --- |
| RTX 4090 or R9700 | PyTorch | `try_gpu` checks the operation's measured envelope |
| RTX 5090 measured operations | PyTorch | `try_gpu` checks the measured envelope and loads the `sm_120` extension |
| CPU or MPS with an eligible Metal operation | Metal dispatcher | Metal dispatcher |
| Other devices and shapes, autograd, and `torch.compile` | PyTorch | PyTorch |

```mermaid
flowchart TD
    Entry[_linalg_call or linalg_dispatch] --> Eligible{GPU and operator support}
    Eligible -- yes --> Load[load_kernel]
    Load -- loaded --> Kernel[Launch on the input device and current stream]
    Load -- build unavailable --> Torch[PyTorch operation]
    Eligible -- unsupported GPU input --> Torch
    Eligible -- CPU or MPS through _linalg_call --> Metal[Existing Metal dispatch]
    Metal -- unsupported --> Torch
```

The per-operation support predicates check the dtype, layout, dimensions and
options. The dispatcher keeps PyTorch's path for autograd, tensor subclasses,
and compilation. Build failures fall back to PyTorch. Errors reported by a
loaded kernel follow that operation's status and exception contract. A kernel
is enabled only for envelopes measured against the matching PyTorch operation
with accuracy and warmed performance checks on the target GPU.

## Symmetric Jacobi pivot cutoff

| Step | Previous | Current |
| --- | --- | --- |
| Candidate pivot | Compare to machine epsilon times the larger diagonal magnitude | Keep the same test |
| Pivot below the cutoff on an imbalanced pair | Skip the rotation | Estimate the smaller diagonal's correction as `(pivot / large_diagonal) * pivot` and rotate if it exceeds the smaller diagonal's rounding threshold |
| Finish | Return sorted diagonal entries and rotate the eigenvectors when a pivot is applied | Keep the same result layout and convergence status |

Dividing before multiplying keeps the correction estimate within range. For
`[[2**120, 2**65], [2**65, 256]]`, the relative pivot is `2**-55`, and a
rotation changes the smaller eigenvalue from the input diagonal of `256`
to `-768`.

```mermaid
flowchart TD
    Pair[symmetric_eigh reads one pivot and its two diagonals] --> Global{Pivot exceeds the larger diagonal cutoff}
    Global -- yes --> Rotate[Apply the Jacobi rotation]
    Global -- no --> Correction{Imbalanced pair with a significant smaller-diagonal correction}
    Correction -- yes --> Rotate
    Correction -- no --> Keep[Keep the current diagonal pair]
```

## Triangular solves for sliced factors

FitQ and Tetra take a small diagonal slice from a larger triangular factor
and solve against a transposed error matrix. On RTX 4090 and R9700, the
native left solve accepts measured FP32 and FP64 rank-2 systems with a
strided factor and either dense RHS layout. Each thread solves a complete
RHS column in registers. The CTA transposes a column-major RHS input tile
through shared memory for coalesced reads. It writes a row-major solution
so the quantizer's transpose gives the following GEMM its existing
column-major operand layout.

| Stage | Previous general solver | Direct view solver |
| --- | --- | --- |
| Input | Materialize contiguous operand copies when needed | Read the factor strides and the dense RHS layout |
| Substitution | Keep solved values in shared memory | Keep solved values in registers and reuse the diagonal reciprocal |
| Output | Write a row-major solution from shared memory | Store the row-major solution from the solved registers |

```mermaid
flowchart TD
    Quantizer[Quantizer solve_triangular] --> Eligible{try_gpu accepts dtype and layouts?}
    Eligible -- yes --> View[solve_matrix loads factor and RHS views]
    View --> Columns[solve_matrix_columns solves RHS tile]
    Columns --> Store[Write row-major solution]
    Store --> Result[Return solution]
    Eligible -- otherwise --> General[Try the general CUDA or HIP solver]
    General -- supported --> Result
    General -- otherwise --> Fallback[Metal or Torch]
```

The sweep covered orders 2–32, RHS widths 1–16384, both dense layouts,
both triangles, and unit and non-unit diagonals. The measured envelope
accounts for GPU, dtype, and RHS layout. On R9700 the direct solver
covers orders 2–24 and order 32. On RTX 4090 it covers FP32 orders 2–32
and FP64 orders 2–24, with row-major FP64 RHS coverage through order 28
and at order 32.

| Device | Timed cases | Minimum vs Torch | Median vs Torch | Median vs previous native |
| --- | ---: | ---: | ---: | ---: |
| RTX 4090 | 2,039 | 1.05× | 2.47× | 1.66× |
| Radeon AI PRO R9700 | 1,728 | 1.42× | 1.93× | 1.36× |

For the 16- and 24-row cases with transposed right-hand sides of width
384 or greater, median speedup over the previous native solver was 1.89×
on RTX 4090 and 1.60× on R9700. Solutions matched the previous solver
bitwise on the sweep inputs. Maximum normalized error against a
FP64 Torch solve was below `6.9e-8` for FP32 and `2.9e-16` for FP64.

A second sweep timed the FP32 solve followed by the feedback matrix
multiply. It covered 48 combinations per GPU, using RHS widths 384–8192
and trailing widths 128–4096. The minimum and median speedups were
1.02× and 1.37× on RTX 4090, and 1.03× and 1.12× on R9700. Feedback
matrices matched bitwise.

CPTC YAQA also has a fused feedback kernel for FP64 factors with 8- or
16-row diagonal tiles. It keeps each factor tile and the corresponding
transposed RHS tile in shared memory, clears diagonal feedback blocks while
writing the FP32 result, and avoids materializing the intermediate FP64
solution. The fused route now selects the extension for the input device on
RTX 5090 as well as RTX 4090 and R9700.

The feedback sweep covered FP64 factor widths 256–12,288, both 8- and
16-row tiles, and contiguous and transposed Cholesky layouts. Every case
was checked against an independent Torch FP64 solve after clearing the
diagonal blocks.

| Device | Minimum vs Torch | Median vs Torch | Maximum vs Torch | Median vs materialized native |
| --- | ---: | ---: | ---: | ---: |
| RTX 5090 | 3.52× | 16.85× | 32.22× | 2.95× |
| RTX 4090 | 4.02× | 16.59× | 27.79× | 3.46× |
| Radeon AI PRO R9700 | 3.32× | 5.61× | 9.80× | 3.46× |

The general batched solver now uses the same 256–12,288 width range for FP64
factors with 8 or 16 rows and `batch * rows == width`. Contiguous RHS views
launch column tiles fastest so consecutive CTAs stay within one system instead
of stepping by a power-of-two system stride; interleaved RHS views keep systems
fastest because adjacent systems are contiguous. On the R9700 this removed a
64 KiB stride conflict at width 8,192, where the 8-row contiguous solve moved
from 0.96× to 3.75×.

A warmed public-dispatch sweep crossed widths 256–12,288, both row counts, and
both RHS layouts:

| Device | Timed cases | Minimum vs Torch | Median vs Torch | Maximum vs Torch | Maximum relative error |
| --- | ---: | ---: | ---: | ---: | ---: |
| RTX 4090 | 56 | 3.12× | 11.91× | 16.38× | 1.29e-16 |
| RTX 5090 | 56 | 2.50× | 11.58× | 18.48× | 1.29e-16 |
| Radeon AI PRO R9700 | 56 | 2.14× | 3.17× | 11.92× | 0 |

```bash
PYTHONPATH=. python scripts/benchmark_gpu_triangular_solve.py --matrix-sweep --repetitions 15
PYTHONPATH=. python scripts/benchmark_gpu_triangular_solve.py --feedback-sweep --repetitions 15
PYTHONPATH=. python scripts/benchmark_gpu_triangular_solve.py --yaqa-output --repetitions 20
```

### Padded RHS views and intermediate orders

The direct rank-2 solver reads the actual leading stride of a row-major
or column-major RHS view. Each CTA determines once per factor row
whether it can multiply by its reciprocal. A dedicated 28-row capacity
also reduces substitution work around the 24- and 32-row boundaries.

| Input or stage | Before | Current |
| --- | --- | --- |
| RHS with padding along its leading dimension | General solver or PyTorch | Native loads through the RHS stride |
| Order 28 | Pad the substitution to a 32-row capacity | Dedicated 28-row capacity |
| Reciprocal validation | Each RHS repeats the finite/normal check | Factor load makes the decision once per row |

```mermaid
flowchart TD
    D[linalg_dispatch] --> G{solve_triangular_supported}
    G -- Rank-2 factor and eligible RHS stride --> S[solve_matrix]
    S --> L[Load factor and classify diagonal reciprocals]
    L --> R[Read RHS using its leading stride]
    R --> O[Write the row-major solution]
    G -- Qualified CPTC batch --> B[solve_triangular batched kernel]
    G -- Otherwise --> T[PyTorch fallback]
```

The public dispatch qualification swept 15 factor orders through 32,
RHS widths 1–16384, FP32 and FP64, both triangles, both diagonal modes,
and dense and padded row-major and column-major RHS views. On R9700, the
new FP64 order-29–31 path requires more than one RHS column. On RTX 4090,
FP64 orders 29–32 use the direct solver with row-major RHS views.

| GPU | Cases with padded RHS | Median / minimum vs Torch | Newly selected dense cases | Median / minimum vs Torch |
| --- | ---: | ---: | ---: | ---: |
| RTX 4090 | 2,480 | 2.33× / 1.04× | 304 | 1.38× / 1.03× |
| Radeon AI PRO R9700 | 2,616 | 2.00× / 1.06× | 1,208 | 1.97× / 1.15× |

The padded solutions matched the preceding dense native solver bitwise on
the same logical operands. Maximum normalized error against an FP64
Torch oracle was below `6.4e-8` for the newly enabled shapes.

```bash
PYTHONPATH=. python scripts/benchmark_gpu_triangular_solve.py --padded-rhs-sweep --repetitions 15
```

### Warp and thread tiles for rank-2 triangular solves

FitQ and Tetra pass a sliced triangular factor and a dense or padded RHS.
The rank-2 solver now selects the CUDA or HIP extension from the factor's
device. The RTX 5090 uses its own `sm_120` extension for qualified FP32 and
FP64 systems. Loaded modules are cached for repeated calls on each device.

| Stage | Prior kernel | Current kernel |
| --- | --- | --- |
| Larger factors with narrow RHS matrices | Each thread solves a complete RHS column | A 32-lane group shares a column and broadcasts the solved pivots |
| Wider row-major RHS | Process 64 columns per block | Use 128-column tiles for larger FP32 factors and larger FP64 factors on R9700 |
| Wider column-major RHS | Stage columns through shared memory | Read the columns directly in measured size ranges |
| FP64 factors of order 29–32 with a column-major RHS on CUDA | Use the fallback | Solve natively through 128 RHS columns |

For factor orders 20–32, the grouped kernel covers up to 768 FP32 RHS
columns, 256 FP64 columns on CUDA, and 128 FP64 columns on R9700. Each lane
accumulates one row, and the block computes the diagonal reciprocals once.
Exceptional reciprocals keep the direct divide. The upper solve visits
pivots in descending order, which changes FP32 and FP64 rounding at some
entries. The output remains row-major on every rank-2 native path.

```mermaid
flowchart TD
    A[linalg_dispatch] --> B{solve_triangular_supported?}
    B -- no --> T[torch.linalg.solve_triangular]
    B -- yes --> C[load_kernel selects the input device target]
    C -- build unavailable --> T
    C -- rank 2 --> M[solve_matrix]
    C -- qualified batch --> H[Existing batched solve]
    M --> V{Measured narrow RHS range?}
    V -- yes --> W[solve_rhs_warp broadcasts pivots]
    V -- no --> P[solve_matrix_columns reads the RHS tile]
    W --> O[Write the row-major solution]
    P --> O
```

The dispatch sweep crossed factor orders 2–32, 18 RHS widths from 1 through
16384, FP32 and FP64, and both dense and padded layouts. A repeat also measured
both diagonal modes with both triangles. Wide FP64 cases on RTX 5090 use a
smaller qualified envelope at orders above 24.

| Device | Repeat cases | Median vs PyTorch | Minimum vs PyTorch | Median vs previous native FP64 warp range |
| --- | ---: | ---: | ---: | ---: |
| RTX 4090 | 4,800 | 2.51× | 1.05× | 1.39× over 656 cases |
| RTX 5090 | 4,608 | 2.51× | 1.57× | Previously on PyTorch |
| Radeon AI PRO R9700 | 4,928 | 2.30× | 1.60× | 1.50× over 560 cases |

Across both sweeps, relative Frobenius error stayed below `9.3e-8` for
FP32 and `3.7e-16` for FP64 against an FP64 PyTorch reference. The grouped
path's move to descending upper-triangle order had a maximum relative drift
of `1.1e-7` against the previous native FP32 solve in the repeat.

The native rank-2 kernels, general fallback, and fused NFX solve use explicit
fused multiply-adds in descending column order for upper solves and ascending
order for lower solves. On their shared FP32 and FP64 domain, these kernels
use the same arithmetic for each RHS column. They multiply by a precomputed
reciprocal when it is finite and normal, and divide the residual by the
diagonal otherwise. In the general fallback, blocks whose reciprocals are
all finite and normal use a multiply-only substitution loop. NF12 solves in
FP32 and rounds the output to BF16.

```bash
PYTHONPATH=. python scripts/benchmark_gpu_triangular_solve.py --matrix-sweep --repetitions 15
PYTHONPATH=. python scripts/benchmark_gpu_triangular_solve.py --padded-rhs-sweep --repetitions 15
```

## Tall and blocked QR

The first tall QR qualification used the compact Householder kernel
through 256 rows and 96 columns. It checked dtype, row and column
bounds, and batch count for each GPU. The first blocked FP64 range on
R9700 included 64-aligned square orders from 256 through 2048.

| Stage | Previous | Current |
| --- | --- | --- |
| Compact factorization | Fuse QR outputs through 32 rows | Also fuse both outputs through 64 rows for up to 16 columns |
| Reflector scaling | Divide each entry by the pivot scale | Reuse a guarded reciprocal for HIP and CUDA FP64 |
| Blocked FP64 panel | Materialize triangular `T`, then multiply it by the stored reflectors `V` | Form `T` in shared memory and emit `W` from a single `wy_kernel` launch |

```mermaid
flowchart TD
    Dispatch[linalg_dispatch] --> Eligible{qr_supported}
    Eligible -- otherwise --> Torch[torch.linalg.qr]
    Eligible -- compact --> Factor[factor_kernel]
    Factor --> Narrow{Small or narrow matrix?}
    Narrow -- yes --> Result[Return Q and R]
    Narrow -- otherwise --> Form[form_q_kernel] --> Result
    Eligible -- blocked --> Panel[panel_kernel and Gram projection]
    Panel --> WY[wy_kernel forms T and W]
    WY --> Update[Apply reflector updates]
    Update --> Result
```

The warm dispatch sweep covered FP32 and FP64, batches 1, 2, 4, 8, and 32,
and tall shapes near the row and column boundaries as well as square
matrices. The blocked sweep covered all 29 orders from 256 through 2048
in steps of 64.

| Newly enabled cases | Shape and dtype combinations | Minimum vs Torch | Median vs Torch | Maximum vs Torch |
| --- | ---: | ---: | ---: | ---: |
| RTX 4090 compact | 668 | 1.13× | 5.44× | 31.80× |
| Radeon AI PRO R9700 compact | 904 | 1.66× | 15.18× | 84.29× |
| Radeon AI PRO R9700 blocked FP64 | 23 | 1.27× | 1.83× | 2.90× |

Across the six previously dispatched blocked FP64 orders, median speedup
over the previous native path was 1.06×. The reconstructed input and
orthogonality errors, normalized by the input and identity norms
respectively, stayed below `4.8e-7` for FP32 and `1.8e-15` for FP64.

```bash
PYTHONPATH=. python scripts/bench_gpu_qr.py --sweep-tall
PYTHONPATH=. python scripts/bench_gpu_qr.py --blocked
```

### Taller reduced QR and wider FP64 panels

The compact solver now covers measured inputs from 257 through 512 rows
with up to 64 columns. The Q formation kernel reserves extra per-lane
workspace only for the taller inputs. The blocked solver uses 16-column
panels on RTX 4090 and through order 512 on R9700. Larger R9700 matrices
use eight-column panels. A projection grid can span multiple column
tiles when building or applying the wider panels.

| Case | Before | Current |
| --- | --- | --- |
| Thin or tall reduced QR at 257–512 rows | PyTorch | Compact native QR with measured batch and column limits |
| Unbatched FP64 square QR on RTX 4090 | PyTorch | Blocked QR at 32-aligned orders 192–1280 |
| Unbatched FP64 square QR on R9700 | Eight-column panels at 64-aligned orders 256–2048 | Two panel widths and qualified orders from 192 through 2560 |

```mermaid
flowchart TD
    D[linalg_dispatch] --> G{qr_supported}
    G -- Outside measured range --> T[torch.linalg.qr]
    G -- Compact shape --> F[factor_kernel]
    F -- Tall shape --> Q[form_q_kernel with tall workspace]
    F -- Fused small shape --> R[Return reduced Q and R]
    Q --> R
    G -- Blocked FP64 square --> P[qr_blocked chooses panel width]
    P --> W[panel_kernel, projection and WY update]
    W --> R
```

The tall sweep used 12 row orders, short dimensions 1–64, and unbatched
inputs plus batches from 1 through 32. The square sweep tested every
newly qualified alignment, including 35 orders on RTX 4090 and 14 new
orders on R9700.

| New native cases | GPU | Timed cases | Median vs PyTorch | Minimum vs PyTorch |
| --- | --- | ---: | ---: | ---: |
| Tall FP32 | RTX 4090 | 1,152 | 6.08× | 1.09× |
| Tall FP64 | RTX 4090 | 1,440 | 7.36× | 1.18× |
| Tall FP32 | Radeon AI PRO R9700 | 1,584 | 10.24× | 1.92× |
| Tall FP64 | Radeon AI PRO R9700 | 1,584 | 7.61× | 1.24× |
| Blocked FP64 square | RTX 4090 | 35 | 1.33× | 1.08× |
| Additional FP64 square orders | Radeon AI PRO R9700 | 14 | 1.21× | 1.09× |

On five already selected R9700 square shapes through order 512, QR
ran 1.08× faster at the median than the preceding native path. The
QR and sign normalization used for an orthogonal rotation ran 1.41×
on RTX 4090 and 1.18× on R9700 at the median versus the preceding
dispatch on newly selected square orders in the rotation sweep.

Relative reconstruction and orthogonality errors were below `3.2e-7`
for FP32 and `2.0e-15` for FP64. Sign-normalized FP64 rotation factors
differed from the preceding implementation by at most `1.2e-14`
relative to the factor norm.

```bash
PYTHONPATH=. python scripts/bench_gpu_qr.py --sweep-long-tall --iterations 3 --samples 5
PYTHONPATH=. python scripts/bench_gpu_qr.py --blocked --iterations 1 --samples 5
```

### Register Q formation and fused FP64 panel updates

The compact Householder solver sizes its per-lane Q registers to the input
height and uses more warps for independent column updates on wider matrices.
Each lane applies the same reflectors in descending pivot order. Small
inputs can still write both factors in the factorization block.

Blocked QR uses eight-column panels. As a warp factors a column in
`panel_kernel`, other warps compute its dot products with earlier reflectors and
update the remaining panel columns. The upper Gram entries go directly
to `wy_kernel`. `apply_wy_kernel` projects and updates each row inside one block,
with a barrier between the projection reads and the writes. Both the
forward factorization and reverse Q formation use that fused update.

| Stage | Previous | Current |
| --- | --- | --- |
| Compact Q | Iterate over a per-lane array with runtime indexing | Use height-specific register slots |
| Wider compact factors | Eight warps update independent columns | Sixteen warps for matrices of at least 48 columns |
| Panel Gram | Project the finished reflector panel in a separate launch | Compute the upper Gram entries in `panel_kernel` |
| Apply a blocked panel | Allocate a projection and apply it with a matrix multiplication | Project and update the row inside `apply_wy_kernel` |
| RTX 5090 | Torch | Measured compact and blocked reduced QR use the `sm_120` extension |
| Explicit output buffers | Native predicate could reject the keyword | Torch writes the destination tensors |
| Blocked panel storage | Materialize a `V` and `W` tensor for every panel | Read `V` from the lower triangle of `work` and retain only `W` |
| Blocked factor output | Copy the transposed factor through `triu()` into a second full-size tensor | Convert `work` to the contiguous upper factor in place |

```mermaid
flowchart TD
    D[linalg_dispatch] --> S{qr_supported}
    S -- Outside measured range or with out --> T[torch.linalg.qr]
    S -- Eligible --> L[load_kernel on input ordinal]
    L -- Build unavailable --> T
    L -- Compact --> C[factor_kernel]
    C --> Q[form_q with height-specific registers]
    Q --> O[Return Q and R]
    L -- Blocked --> P[panel_kernel writes reflectors into work and upper Gram]
    P --> W[wy_kernel stores W panel strip]
    W --> A[apply_wy_kernel reads work V and W]
    A -- More panels --> P
    A -- All panels --> R[Replay panels in reverse from work V and W]
    R --> T[transpose_triu_kernel converts work into R]
    T --> O
```

The compact path accepts measured FP32 and FP64 reduced shapes through
512 rows, including tall and batched inputs. The blocked path accepts
unbatched square FP64 inputs with the alignment and order limits in
`_blocked_supported`.

Blocked QR keeps the reflectors in the lower triangle of its transposed
working matrix. Only the per-panel `W` strips and the small Gram and `tau`
tables survive between factorization and Q replay. On an RTX 4090, peak
allocated bytes for 2048×2048 FP64 QR fell from 134.35 MB to 84.10 MB
(37.4% lower), while the interleaved timing stayed within the 3% noise
floor across 160 through 2048 rows.

```bash
PYTHONPATH=. python scripts/bench_gpu_qr.py --sweep-tall --iterations 3 --samples 7
PYTHONPATH=. python scripts/bench_gpu_qr.py --sweep-long-tall --iterations 3 --samples 7
PYTHONPATH=. python scripts/bench_gpu_qr.py --blocked --iterations 1 --samples 7
```

### Wide batches and complete Q

Compact QR forms `min(rows, columns)` Householder reflectors. For a
complete tall QR, the additional columns of Q start as basis vectors and
apply all available reflectors. R has one row for every Q column and the
rows below the triangular factor are zero.

| Case on RTX 4090, RTX 5090, and R9700 | Previous dispatch | Current dispatch |
| --- | --- | --- |
| Contiguous wide FP32 or FP64 with 2–64 rows, 32–128 columns, and batch 8–32 | Torch for both modes | Compact Householder for reduced and complete |
| Contiguous complete tall FP32 or FP64 with 8–128 rows, up to 64 columns, and batch 8–32 | Torch | Compact Householder with a square Q |
| Unbatched blocked FP64 encountering a large WY projection | Threads checked the shared projection before recalculating it | The block votes on the retry as it publishes the projection |

```mermaid
flowchart TD
    D[linalg_dispatch] --> S{qr_supported checks layout, shape and mode}
    S -- Outside measured envelope --> T[torch.linalg.qr]
    S -- Eligible --> L[load_kernel on input ordinal]
    L -- Unavailable --> T
    L -- Compact --> C[factor_kernel writes R and computes reflectors]
    C --> Q[form_q applies reflectors to the requested basis columns]
    L -- Blocked FP64 --> W[apply_wy_kernel publishes projections and votes]
    W -- Retry --> R[Recompute projections using scaled values]
    W -- Normal --> F[Apply panel update]
    R --> F
```

The compact kernel accepts nonzero contiguous storage offsets. Strided
inputs, empty dimensions, and explicit output buffers use PyTorch.
The WY retry vote completes before any thread can replace a projection
in shared memory.

The warmed sweep included 1,024 wide and 448 complete tall cases per GPU,
plus 78 numerical stress cases. Times compare public dispatch with native
Torch on resident operands at batch sizes 8, 13, 24, and 32.

| GPU | Wide median and minimum | Complete tall median and minimum |
| --- | ---: | ---: |
| RTX 5090 | 6.59×, 1.32× | 7.79×, 1.18× |
| RTX 4090 | 10.51×, 4.32× | 12.86×, 5.27× |
| Radeon AI PRO R9700 | 37.95×, 13.19× | 35.88×, 9.43× |

```bash
PYTHONPATH=. python scripts/bench_gpu_qr.py --sweep-rectangular --iterations 3 --samples 7
```

### Compact QR scratch

The compact Householder factorization no longer allocates a full
`batch x rows x columns` workspace beside Q and R. Square, wide and complete
tall shapes write the packed reflectors into the R output storage, form Q into
its own buffer, clear the lower triangle in place and return R as a
transposed column-major view. Square and tall reduced shapes can instead write
the packed reflectors into the Q buffer and overwrite them with the in-place Q
formation kernel once every block has read the reflectors. Tall reduced shapes
use that in-place path when the eliminated workspace is at least 1 MiB and the
cooperative grid fits the device; smaller grids, tall reduced batches above 16,
grids above 256 blocks and HIP tall reduced shapes retain the workspace. The
layout and dtype of Q and R are unchanged, and both remain deterministic.

On RTX 4090 and RTX 5090 the 98-cell and 95-cell dispatch sweeps showed no cell
slower than the pre-change kernel beyond noise. Peak allocation fell by one
full packed matrix: FP32 `(8, 512, 64)` reduced dropped from 2.13 MiB to
1.13 MiB and ran 1.11x/1.15x faster on the 4090/5090; FP64
`(8, 256, 256)` reduced dropped from 12.02 MiB to 8.02 MiB. Details and
diagrams are in
[compact QR reflector workspace](kernel-scratch-lifecycle.md#compact-qr-reflector-workspace).

## Vector norm row coverage

The vector norm dispatcher selects supported row shapes separately for
the RTX 4090 and R9700 and for FP32 versus FP16/BF16. Qualification swept
11 batch row counts from 32 through 4096 and nine projection widths from
2048 through 14336. It also covered the row counts produced by 1 Mi-element
and 2 Mi-element calibration chunks for those widths. Each shape was tested
in FP32, FP16 and BF16, using both L2 and maximum absolute reductions.

| Device | Newly enabled shape, dtype and order combinations | Minimum | Median | Maximum |
| --- | ---: | ---: | ---: | ---: |
| RTX 4090 | 72 | 1.12× | 1.25× | 1.45× |
| Radeon AI PRO R9700 | 242 | 1.12× | 1.46× | 2.60× |

The confirmation sweep measured warmed public dispatch against PyTorch on
resident operands, with nine alternating wall-time samples per combination.
Newly admitted results were checked against a FP64 reference. The
low-precision L2 cases produce FP32, and the low-precision maximum cases retain
their input dtype with autocast disabled.

```bash
PYTHONPATH=. python scripts/bench_gpu_vector_norm.py --sweep-rows --iterations 30
```

### Low-precision projection rows

The FP16 and BF16 row tables now cover the projection widths that GPTQ,
GPTAQ, and FOEM actually meet, from 2048 through 16384. Rows were measured
from 16 through 3072 on every device; each entry won on both low-precision
dtypes before it was admitted. The Blackwell table also drops a stale
rejection at 1536 rows for width 6144, which now wins 2.3×, and lowers the
minimum row count for the widest projections.

| Device | Widths covered | Measured cases | Minimum | Median | Maximum |
| --- | --- | ---: | ---: | ---: | ---: |
| RTX 4090 | 2048–16384 | 382 | 1.11× | 1.51× | 5.16× |
| RTX 5090 | 2048–16384 | 374 | 1.13× | 2.07× | 5.74× |
| Radeon AI PRO R9700 | 2048–16384 | 286 | 1.06× | 1.89× | 3.26× |

The RTX 5090 maximum-absolute sweep covers the same 374 FP16/BF16 cases
with a 1.13× minimum and a 2.14× median. R9700 row counts stay an explicit
list because its reductions lose to Torch near 512, 1024, 1536, and 2048
rows at the narrow widths.

```bash
PYTHONPATH=. python scripts/bench_gpu_vector_norm.py --sweep-rows --iterations 30
```

### Whole-tensor L2 norms

CPTC scales a tensor by its RMS, which is a whole-tensor L2 norm. The
dispatch previously accepted exactly 16 Mi FP32 elements or 32 Mi
low-precision elements on NVIDIA, and three fixed counts on ROCm. It now
accepts measured element-count ranges.

| Device | FP32 | FP16 and BF16 | Minimum speedup |
| --- | --- | --- | ---: |
| RTX 4090 | 1–16 Mi | 1–64 Mi | 1.10× |
| RTX 5090 | 1–16 Mi | 1–64 Mi | 1.15× |
| Radeon AI PRO R9700 | 1–128 Mi | 1–2, 8–12, and 32–128 Mi | 1.14× |

The R9700 low-precision ranges leave 3–7 Mi and 13–31 Mi on Torch: those
sizes fell below parity in the sweep. NVIDIA caps at the point where the
reduction stops fitting the cache and the gain drops below 1.10×.

```bash
PYTHONPATH=. python scripts/bench_gpu_vector_norm.py --sweep-rows --iterations 30
```

## Feature-axis norms for FP16 and BF16 calibration

GPTAQ and FOEM can reduce the feature axis of a `[features, tokens]`
calibration matrix. FP16 and BF16 requests with FP32 output now use a
column-major native kernel. Adjacent lanes load adjacent tokens, which avoids
the strided access pattern of a per-token reduction over the feature axis.
Wide matrices use a split first pass and a second pass that combines column
tiles and writes the final FP32 norm.

The dispatch envelope is a per-target table of row intervals, selected
separately for each GPU. It covers projection widths from 256 through 16,384
and row counts from 8 through 4,096, with intervals chosen from measured
non-regressing regions; narrower matrices stop paying off sooner because the
reduction becomes memory bound. Padded column strides are supported. Empty
matrices, unsupported dtypes, gradient inputs, and shapes outside the
measured envelope continue to use Torch.

The sweep includes the natural row counts from 1 Mi-element and 2 Mi-element
calibration chunks, both low-precision dtypes, and keeps inputs resident.

| Device | Qualified cases | Minimum | Median | Maximum | Maximum relative error vs FP64 |
| --- | ---: | ---: | ---: | ---: | ---: |
| RTX 5090 | 430 | 1.13× | 2.08× | 5.55× | 8.97e-8 |
| RTX 4090 | 408 | 1.10× | 1.85× | 5.11× | 9.47e-8 |
| Radeon AI PRO R9700 | 280 | 1.11× | 1.75× | 3.21× | 8.44e-8 |

The sweep crossed 17 widths from 256 through 16,384 with 16 row counts from 8
through 4,096 for both low-precision dtypes. Measurements use warmed public
`linalg_dispatch`, resident inputs, CUDA-graph timing, and the median of five
samples. Cases that did not stay above 1.10× across repeated sweeps remain on
Torch.

```bash
PYTHONPATH=. python scripts/bench_gpu_vector_norm.py --sweep-feature-axis
```

## Range-safe norms of transposed calibration rows

GPTAQ and FOEM can pass a feature-major capture to the sink-row cap. The
norm helper sees a column-major view, including when each chunk has a
padded column stride. The measured CUDA/HIP path lets adjacent lanes read
adjacent rows and then combines their column partitions.

| Stage | Previous column-major path | Current measured path |
| --- | --- | --- |
| Loads | One CTA per row, with lanes separated by the column stride | Four or eight adjacent rows per CTA, with lanes reading adjacent elements |
| Range check | Retry when the FP32 sum overflows or is below the smallest normal FP32 value | Use the row width to bound the aggregate error of subnormal squares |
| Exceptional rows | Reaccumulate the row in FP64 | Reaccumulate only the flagged rows in FP64 |

```mermaid
flowchart TD
    Input[range_safe_vector_norm_rows] --> Layout{Measured column-major view?}
    Layout -- yes --> Across[Load adjacent rows and reduce column partitions]
    Layout -- otherwise --> Row[Reduce one row per block]
    Across --> Check{FP32 sum in range?}
    Row --> Check
    Check -- yes --> Result[Return FP64-stored norms]
    Check -- otherwise --> Wide[Reaccumulate affected rows in FP64]
    Wide --> Result
```

The sweep varied row count, width, dtype, storage offset and column
padding. It included 1,048 cases routed to the coalesced kernel, plus
boundary cases using the one-row kernel.

| Device | Coalesced cases | Median vs previous range-safe kernel | Median vs FP64 Torch norm |
| --- | ---: | ---: | ---: |
| RTX 4090 | 656 | 2.58× | 2.53× |
| Radeon AI PRO R9700 | 392 | 2.26× | 4.23× |

Maximum per-row relative error was below `6.7e-7` against FP64 Torch.
A row with one `2**-63` value and 2,050 `2**-75` values previously lost
about `6.1e-5` relative to the FP64 reference. The new range check retains
that energy in FP32 and BF16 inputs by reaccumulating the row in FP64.

```bash
PYTHONPATH=. python scripts/bench_gpu_vector_norm.py --sweep-transposed --iterations 10
```

### Column tiles for wide calibration rows

Long feature-major rows can leave too few blocks active when each block
owns every column of a few rows. For measured shapes, `split_column_major_norm`
assigns a separate block to each column tile and produces one FP32 sum
per row and tile. The final block combines those sums and applies the
range check to the full row. A row whose total overflows or risks losing
subnormal square energy is recomputed from the input in FP64. Padded
column-major views and tail tiles follow the same rule. The calibration
caller uses the result directly when a batch contains one chunk. For
multiple chunks, it concatenates their results once.

| Stage | Previous | Current |
| --- | --- | --- |
| Wide feature-major calibration rows | Each block visits all columns of its rows | Blocks visit separate column tiles and the final kernel combines their sums |
| Short feature-major rows and larger row groups | Fixed block geometry within the coalesced region | Choose direct block width and rows per block from the measured shape and device family |
| Calibration chunk results | Copy each chunk into a preallocated row vector | Return the single chunk or concatenate the chunk outputs once |
| RTX 5090 | Torch norms | Measured row and global norms and range-safe calibration norms use the `sm_120` extension |
| Explicit `out` for `vector_norm` | Native predicate could reject the keyword | Torch writes the destination tensor |

```mermaid
flowchart TD
    D["Vector norm or range_safe_vector_norm_rows"] --> T{Eligible device and input}
    T -- Torch path --> O[torch.linalg.vector_norm]
    T -- Eligible --> L[load_kernel on input ordinal]
    L -- Build unavailable --> O
    L -- Ready --> P{Range-safe column tiles}
    P -- Wide qualified shapes --> S[split_column_major_norm]
    S --> F[Combine float sums in range_safe_column_major_norm]
    P -- Other range-safe inputs --> F2[Reduce in one block per row group]
    P -- Ordinary norm --> N[Row or global reduction]
    F --> Q{Full row sum in range}
    F2 --> Q
    Q -- Yes --> V[Return FP64-stored row norm]
    Q -- Exceptional --> R[Recompute affected row in FP64]
    R --> V
    V --> C[Use a single calibration chunk or concatenate the chunks]
```

RTX 5090 row dispatch covers aligned contiguous FP32, FP16, and BF16
projections from width 6,144 through 14,336 within the shape limits in
`_blackwell_rows_supported`. The global L2 route covers 16 Mi-element FP32
and 32 Mi-element FP16 or BF16 inputs. The range-safe helper also supports
strided layouts. The benchmarks sweep padded and aligned column-major views
across small chunk sizes and wider batches.

```bash
PYTHONPATH=. python scripts/bench_gpu_vector_norm.py --sweep-transposed --iterations 10
PYTHONPATH=. python scripts/bench_gpu_vector_norm.py --sweep-rows --iterations 30
```

## Cholesky inverse at small aligned widths

For measured aligned widths from 256 through 1024, the Cholesky inverse
kernel merges pairs of 32-row diagonal tiles in shared memory. It then
combines the per-tile singularity status during the final symmetric Gram
launch. The RTX 4090 uses the separate merger at widths 320 and 384,
where the previous path benchmarked faster.

| Stage | Separate path | Fused small-width path |
| --- | --- | --- |
| Pivot status | Initialize a scalar, then update it atomically while inverting diagonal tiles | Each tile writes its status and the Gram launch selects the first nonzero pivot |
| First merge | Two tile-product launches stage an intermediate in global memory | One launch stages the intermediate in shared memory |

```mermaid
flowchart TD
    A["cholesky_inverse validates factor and output"] --> B{"Measured aligned small width?"}
    B -- yes --> C["Invert diagonal tiles and write per-tile status"]
    C --> D["merge_diagonal_pair"]
    B -- no --> E["Invert diagonal tiles with scalar status"]
    D --> F["Complete remaining inverse levels"]
    E --> F
    F --> G["Form Gram and reduce status on the fused path"]
```

The A/B sweep covered 24 aligned widths from 256 through 8192, each with
upper and lower factors and a preallocated output. Across the fused cases,
the median improvement over the previous native implementation was 1.02×
on RTX 4090 and 1.03× on R9700. Maximum normalized error across the sweep
was below `3.5e-7` against a FP64 PyTorch reference.

```bash
PYTHONPATH=. python scripts/bench_gpu_cholesky_inverse.py --out --row-major
PYTHONPATH=. python scripts/bench_gpu_cholesky_inverse.py --out --row-major --upper
```

## Packed Cholesky inverse workspace and aligned Hessians

The first packed CUDA/HIP Cholesky inverse added FP32 multiples of 32 from
256 through 8192. Intervening orders have a shorter trailing block in
one or more merge levels. At each level the right product writes only
the rectangles consumed by the left product. The packed path reuses
one allocation sized for the largest level.

| Stage | Original kernel | First packed kernel |
| --- | --- | --- |
| Merge workspace | Reserve a square matrix and write each product into its original lower-left coordinates | Pack products by block pair and reuse the largest level's buffer |
| Product depth on R9700 | Load 16 elements at each depth step | Load 32 at measured orders 1536–3072 and distribute shared reads across banks |
| Dispatch | Multiples of 64 | Multiples of 32 with both input layouts and output modes |

```mermaid
flowchart TD
    Dispatch[linalg_dispatch] --> Eligible{Measured aligned FP32 factor?}
    Eligible -- otherwise --> Torch[torch.cholesky_inverse]
    Eligible -- yes --> Diagonal[Invert diagonal tiles]
    Diagonal --> Layout{Measured R9700 dense workspace band?}
    Layout -- yes --> Dense[Use dense workspace at orders 3584 through 6143]
    Layout -- otherwise --> Packed[Reserve the largest packed level]
    Dense --> Merge[Write right product and apply left product]
    Packed --> Merge
    Merge --> Gram[Compute symmetric Gram and return pivot status]
```

At order 8192 with preallocated output, the RTX 4090 probe measured
192 MiB less peak temporary allocation. The right-product buffer dropped
from 256 MiB to 64 MiB.

The timed sweep varied width, selected triangle, row-major and column-major
factor layouts, and allocated or preallocated outputs. The newly enabled
cases measured the following warmed speedups against PyTorch.

| Device | Newly enabled orders sampled | Timed cases | Minimum vs Torch | Median vs Torch |
| --- | ---: | ---: | ---: | ---: |
| RTX 4090 | 39 | 156 | 1.29× | 2.38× |
| Radeon AI PRO R9700 | 43 | 172 | 2.12× | 2.90× |

Previously enabled orders improved 1.01× at the median on RTX 4090. The
deeper product range on R9700 improved 1.03× at the median. Normalized
inverse error against the FP64 Torch reference stayed below `4.2e-7`.
In the Hessian factorization sequence, the six newly enabled sampled
orders improved 1.29× at the median on RTX 4090 and 1.17× on R9700. The
resulting upper factors differed from the previous dispatch by at most
`7.5e-7` in relative norm.

```bash
PYTHONPATH=. python scripts/bench_gpu_cholesky_inverse.py --out --sizes $(seq 288 64 8192)
```

## Narrow update tiles and vectorized Cholesky inverse

On RTX 4090 and R9700, the native FP32 inverse covers multiples of 16 from
128 through 1536 and multiples of 32 through 8192. The merge products and
symmetric Gram use 32×32 output tiles through order 1280 on RTX 4090 and
1152 on R9700, giving each GPU more independent blocks at these orders.
Larger aligned outputs use vector loads and stores in the 64×64 Gram
kernel. An unaligned output uses scalar accesses. All merge levels use
packed workspace. At order 5632, peak temporary allocation with a
preallocated output fell from 244 MiB to 146 MiB on R9700.

This revision also introduced a single-tile diagonal kernel for FP64 orders
1–32 on RTX 4090 and 17–32 on R9700, as well as FP32 orders 1–32 on RTX 4090.

```mermaid
flowchart TD
    A[linalg_dispatch] --> B{cholesky_inverse_supported?}
    B -- no --> T[torch.cholesky_inverse]
    B -- yes --> C{Order at most 32?}
    C -- yes --> D[invert_diagonal_tiles writes the inverse and pivot status]
    C -- no --> E[Invert diagonal tiles and merge eligible pairs]
    E --> F{Within the GPU's 32-tile range?}
    F -- yes --> G[multiply_tiles uses 32 by 32 tiles]
    F -- no --> H[multiply_tiles uses 64 by 64 tiles and vectorizes aligned Gram outputs]
    G --> I[Merge blocks in packed workspace and form the symmetric Gram]
    H --> I
    D --> J[Return the inverse or report the first zero pivot]
    I --> J
```

The sweep covered both triangles, row-major and column-major factors, and
allocated and preallocated outputs. Each row reports the warmed median.

| Orders and dtype | Reference | Cases per GPU | RTX 4090 | R9700 |
| --- | --- | ---: | ---: | ---: |
| Previously native FP32, 256–1152 | Previous native | 232 | 1.21× | 1.37× |
| Newly native FP32, 128–1536 | PyTorch | 384 | 2.41× | 3.86× |
| Sampled FP32, 3840–8192 | Previous native | 24 | 1.04× | 1.09× |
| Small FP64, RTX 4090 1–32 and R9700 17–32 | PyTorch | 256 / 128 | 1.75× | 1.46× |

Previously native FP32 cases in the medium and large sweeps were bitwise
equal to the previous kernel. FP32 relative Frobenius error stayed below
`2.7e-7` against the FP64 PyTorch oracle. Small FP64 error stayed below
`3.7e-16` against PyTorch.

The full GPT-QModel Hessian recovery sequence improved 1.05× at the median on
both GPUs for 22 previously native FP32 cases from orders 256 through 1152.
The recovered upper factor changed by at most `4.8e-7` in relative norm
across the full sweep, and previously native cases were bitwise equal.

```bash
PYTHONPATH=. python scripts/bench_gpu_cholesky_inverse.py --out --sizes $(seq 128 16 1536)
PYTHONPATH=. python scripts/bench_gpu_cholesky_inverse.py --dtype float64 --sizes $(seq 17 32)
```

### Vectorized loads in large triangular merges

At orders 2048 and above, each merge level's left product reads the
row-major inverse along its reduction axis. Adjacent lanes now read
neighboring four-element spans of one row instead of separate rows, and
the packed right product uses aligned four-element loads. Tiles that
cross the triangular boundary still load only initialized entries, and
the FP32 accumulation order and symmetric Gram store are unchanged.
Smaller orders keep the scalar merge because the extra wide loads did not
win there.

| GPU | Median vs previous native | Minimum vs previous native | Median vs Torch |
| --- | ---: | ---: | ---: |
| RTX 5090 | 1.15× | 1.12× | 3.22× |
| RTX 4090 | 1.09× | 1.04× | 3.14× |
| Radeon AI PRO R9700 | 1.08× | 1.04× | 2.57× |

The warmed sweep covered 22 orders from 512 through 8192, including 15 at
or above the 2048 threshold, with both factor layouts and triangles and a
preallocated output. Every order at or above 2048 was bitwise equal to
the previous kernel, orders below 2048 keep the scalar merge, and the
FP64-solve reference stayed within `1e-6` relative norm.

```bash
PYTHONPATH=. python scripts/bench_gpu_cholesky_inverse.py --merge-sweep --out
PYTHONPATH=. python scripts/bench_gpu_cholesky_inverse.py --merge-sweep --row-major --upper
```

### Column-major aliased factors

Torch returns a lower Cholesky factor in column-major storage. When a caller
passes that factor as both `factor` and `out`, the blocked inverse previously
allocated a separate `n × n` workspace because its in-place merge path expects
a row-major lower triangle. At orders 2048 and above, the native kernel now
moves the lower triangle from the upper half of the row-major address space
into the free lower half before merging. The read and write addresses are
disjoint, the strides switch to row-major lower, and the existing in-place
Gram and mirror path writes the symmetric inverse back into the caller's
buffer. The returned tensor keeps its original column-major strides; symmetry
makes its logical values identical to the separate-workspace result.

```mermaid
flowchart TD
    A[cholesky_inverse factor out=factor] --> B{aliases lower column-major factor<br/>and order at least 2048?}
    B -- no --> F[Existing separate-workspace or row-major alias path]
    B -- yes --> C[cutlass_transpose_lower_inplace copies lower triangle<br/>upper memory half to lower half]
    C --> D[Read factor as row-major lower and reuse output as workspace]
    D --> E[In-place merge, Gram and cutlass_mirror_gram]
    F --> E
```

| Order (FP32) | Separate-workspace peak | Aliased column-major peak | Parity |
| ---: | ---: | ---: | --- |
| 2048 | 16 MiB | 0.02 MiB | Bitwise equal to separate workspace |
| 4096 | 64 MiB | 0.02 MiB | Bitwise equal to separate workspace |
| 8192 | 256 MiB | 0.03 MiB | Bitwise equal to separate workspace |

The pre-step runs only for an aliased lower column-major factor at orders 2048
and above; allocated outputs, row-major factors and upper factors keep their
existing paths. The kernel change and its GPTQ Hessian usage are documented in
[kernel scratch lifecycle](kernel-scratch-lifecycle.md#cholesky-inverse-in-place-output-workspace)
and [GPTQ Hessian solve and finalization scratch](kernel-scratch-lifecycle.md#gptq-hessian-solve-and-finalization-scratch).

## Cholesky inverse on RTX 5090 and factors through order 64

Cholesky inverse selects a JIT extension from the input tensor's GPU. The
extension cache distinguishes `sm_89`, `sm_120`, and `gfx1201`. One CUDA
process can call the RTX 4090 and RTX 5090 extensions with either GPU current.

| Stage | Previous | Current |
| --- | --- | --- |
| RTX 5090 Cholesky inverse | PyTorch | Measured FP32 and FP64 cases use the `sm_120` extension |
| Small FP32 factors | Single-tile kernel through 32 on RTX 4090 | Orders 1–63 on RTX 4090 and RTX 5090, and 47–64 on R9700 |
| Small FP64 factors | Orders 1–32 on RTX 4090 and 17–32 on R9700 | Orders 1–64 on RTX 4090 and RTX 5090, and 17–64 on R9700 |
| First FP32 merge | Fuse only complete diagonal pairs | Fuse a trailing pair with a shorter second tile when present |

The small kernel stages the selected triangle in shared memory. The grouped
path broadcasts each solved pivot to later rows and keeps their residuals in
registers. Each path writes the transposed inverse into the unused half of the
shared tile, then forms the symmetric Gram output after all readers finish.
The input is fully staged before any output is written, including with in-place
`out=`. CUDA FP64 uses a thread per inverse column at orders 33–64, where it
benchmarked faster than the grouped path.

```mermaid
flowchart TD
    A[linalg_dispatch] --> B{cholesky_inverse_supported on input GPU?}
    B -- no --> T[torch.cholesky_inverse]
    B -- yes --> C[load_kernel selects extension by input GPU target]
    C -- build unavailable --> T
    C -- loaded --> D{Order at most 64?}
    D -- yes --> E[Invert the factor and form the Gram output in one block]
    D -- no --> F[Invert diagonal tiles and fuse eligible pairs including partial tails]
    F --> G[Merge remaining levels and form the symmetric Gram]
    E --> H[Return result or report the first zero pivot]
    G --> H
```

Both triangles, both dense factor layouts, and allocated and preallocated
outputs were measured. The small sweep covered every eligible order. The FP32
medium sweep used 16-order increments from 128 through 1536 and additional
orders through 3072. Large samples covered 3072 through 8192.

| Shape family | Reference | RTX 4090 | RTX 5090 | R9700 |
| --- | --- | ---: | ---: | ---: |
| FP32 orders 33–63 on CUDA and 47–64 on R9700 | PyTorch | 1.35× | 1.31× | 1.17× |
| FP64 orders 33–64 | PyTorch | 1.72× | 1.66× | 1.57× |
| 112 medium FP32 cases with a partial diagonal pair | Previous native kernel | 1.03× | Previously on PyTorch | 1.02× |
| 800 medium FP32 cases | PyTorch | 2.44× | 2.58× | 3.69× |
| 38 large FP32 cases | PyTorch | 3.05× | 3.05× | 5.78× |

Values are warmed medians. On RTX 5090, the slowest medium case measured
1.11× versus PyTorch and the slowest large case measured 2.59×. Previously
native FP32 cases in the medium and large sweeps stayed bitwise equal to the
previous kernel. Relative Frobenius error was below `2.7e-7` for FP32
against an FP64 PyTorch reference and below `5.9e-16` for small FP64 factors.

```bash
PYTHONPATH=. python scripts/bench_gpu_cholesky_inverse.py --out --sizes $(seq 17 64)
PYTHONPATH=. python scripts/bench_gpu_cholesky_inverse.py --dtype float64 --sizes $(seq 17 64)
PYTHONPATH=. python scripts/bench_gpu_cholesky_inverse.py --out --sizes $(seq 128 16 1536)
```

## Blocked FP64 Cholesky inverse

The native Cholesky inverse covers unbatched FP64 factors at orders 65–2048
and multiples of 64 from 2112 through 4096 on the RTX 4090, RTX 5090, and
Radeon AI PRO R9700. It accepts both dense layouts and both triangles,
including a separate output buffer or the factor itself as `out=`.

| Stage | Previous | Current |
| --- | --- | --- |
| FP64 orders above 64 | Torch | `cholesky_inverse_supported` admits measured orders |
| Blocked products | FP32 workspace and arithmetic | FP32 or FP64 as supplied by the factor |
| FP64 products through order 2048 | Torch | 32-by-32 output tiles |
| In-place output | Torch for FP64 orders above 64 | Write the symmetric result after the final read of the factor |

```mermaid
flowchart TD
    D[linalg_dispatch] --> S{cholesky_inverse_supported}
    S -- Outside measured envelope --> T[torch.cholesky_inverse]
    S -- Eligible --> K[load_kernel on the input GPU]
    K -- Build unavailable --> T
    K -- Ready --> N{Order above 64}
    N -- No --> A[Small triangular inverse and Gram]
    N -- Yes --> B[invert_blocked_factor]
    B --> I[Invert 32-wide diagonal tiles]
    I --> M[Merge diagonal blocks with products in the factor dtype]
    M --> G[Write the symmetric Gram to the destination]
    A --> C{First zero pivot}
    G --> C
    C -- Zero pivot reported --> E[Raise LinAlgError]
    C -- Success --> O[Return the inverse]
```

Every stage uses the input GPU's current stream. The right-product scratch
buffer is sized for the largest active level and reused across levels. The
final Gram writes to the destination after the earlier launches finish
reading the factor. Each triangular load checks its local tile bounds,
including the shorter tile at the end of a partial pair. The symmetric Gram
reads initialized lower-triangular elements of the workspace.

The public dispatch sweep covered 111 matrix orders through 4096, both
layouts and triangles, and allocated, separate, and in-place outputs.
Times are warmed wall-clock medians. Orders with a low initial margin were
repeated in an isolated GPU timing window. The previous public dispatch
used Torch for these orders.

| GPU | Cases | Median vs Torch | Minimum vs Torch | Median vs previous dispatch | Minimum vs previous dispatch |
| --- | ---: | ---: | ---: | ---: | ---: |
| RTX 4090 | 1332 | 3.04× | 1.284× | 3.04× | 1.276× |
| RTX 5090 | 1332 | 2.99× | 1.215× | 3.00× | 1.407× |
| Radeon AI PRO R9700 | 1332 | 3.21× | 1.216× | 3.21× | 1.285× |

The maximum normalized inverse application error against independent
FP64 Torch triangular solves was `3.47e-15`. All 684 FP32 control results
matched the previous kernels bit for bit. The VPTQ Hessian recovery
sequence improved 1.76× at the median over 30 RTX 4090 cases with orders
512–4096. Its final factor differed by at most `1.10e-15` in relative norm.

```bash
PYTHONPATH=. python scripts/bench_gpu_cholesky_inverse.py --dtype float64 --sizes 65 97 129 320 513 1025 2048 2112 3072 4096
PYTHONPATH=. python scripts/bench_gpu_cholesky_inverse.py --dtype float64 --upper --row-major --out --sizes 129 320 1025 2048 3072 4096
```

## Cholesky batches and blocked FP64 factors

On RTX 4090, measured FP32 orders 25–32 use native `cholesky_ex`, and checked
`cholesky` also covers orders 17–22. Validation covered both selected triangles,
an unbatched column-major layout, and batch counts 1, 3, 7, 16, 32, 64, and 128.

For FP64 orders from 384 through 1024 on R9700, every `update_trailing`
launch also factors its leading diagonal tile. Each level reads its predecessor's pivot status and publishes
its own. A kernel boundary orders the next `solve_panel` launch. This reduces
the blocked sequence to two launches per additional tile, including when a
failed pivot must be propagated to the end of the factorization.

| Stage | Separate launches | R9700 fused sequence |
| --- | --- | --- |
| Panel | Factor the diagonal and solve the panel | Factor the first diagonal, then solve each panel |
| Trailing update | Update the lower trailing triangle and launch the next diagonal factorization separately | The leading CTA updates and factors the next diagonal tile |
| Failure reporting | Reuse one scalar status | Read the preceding level and carry its first failing pivot forward |

```mermaid
flowchart TD
    A["factor copies the selected input triangle"] --> B["factor_diagonal factors the first tile"]
    B --> C["solve_panel reads current level status"]
    C --> D["update_trailing updates the trailing triangle"]
    D --> E["Leading CTA factors next diagonal or carries failure"]
    E -->|more panels| C
    E -->|last tile| F["Return factor and final pivot status"]
```

| Target and case | Timed calls | Minimum speedup | Median speedup |
| --- | ---: | ---: | ---: |
| RTX 4090 FP32 `cholesky_ex` orders 25–32 versus Torch | 112 | 1.34× | 2.59× |
| RTX 4090 FP32 checked `cholesky` orders 17–22 versus Torch | 84 | 1.27× | 1.38× |
| R9700 FP64 orders 384, 512, 768, 1024 versus previous native | 16 | 1.04× | 1.06× |
| R9700 newly enabled FP64 orders 448, 640, 896 versus Torch | 12 | 1.06× | 1.33× |

The warmed wall-time sweep alternated calls on resident tensors. The factors
and pivot status matched the previous CUDA/HIP implementation exactly in all
timed cases. The largest normalized reconstruction residuals were below
`6.5e-8` in FP32 and `7.0e-16` in FP64.

```bash
PYTHONPATH=. python scripts/benchmark_gpu_cholesky.py --dispatch --batch 32 --sizes 17 20 22 25 28 32
PYTHONPATH=. python scripts/benchmark_gpu_cholesky.py --dispatch --upper --column-major --sizes 384 448 512 640 768 896 1024
```

## Cholesky batches through order 64 and additional blocked Hessians

The native Cholesky dispatcher now admits measured medium matrix orders
for both checked and unchecked calls. The selected input triangle and
first failing pivot determine the same factor and status contracts as
the existing paths.

| Stage | Before | Current |
| --- | --- | --- |
| R9700 at orders up to 8 | One block and shared diagonal tile per matrix | One eight-lane subgroup holds each matrix in registers |
| Qualified orders 33–64 | PyTorch factorization | One block per matrix, with a 48- or 64-wide shared tile |
| Unbatched FP64 Hessians | 64-aligned orders and a narrower range | Additional 32-aligned orders and qualified upper and lower ranges on each GPU |

```mermaid
flowchart TD
    D[linalg_dispatch] --> G{Cholesky dtype, order, batch and triangle supported?}
    G -- Outside measured range --> T[PyTorch]
    G -- R9700 order 1 through 8 --> S[factor_subgroup]
    G -- Other small or medium order --> M[factor_diagonal per matrix]
    G -- Large unbatched FP64 --> B[copy_triangle, factor_diagonal, solve_panel, update_trailing]
    S --> I[Factor and first failing pivot]
    M --> I
    B --> I
    I -- Checked call --> C[torch._linalg_check_errors]
```

In that revision, RTX 4090 used the medium path through order 44 for FP64 and through 48
for FP32 batches of at least three matrices. R9700 used it through order
64 for FP64. For FP32 on R9700, it covered orders through 40 and extended
through 48 for batches of at least 64 matrices. The R9700 blocked solver
also used its fused trailing update for a wider range, with PyTorch selected
for upper factors above order 1088 at the time.

The sweeps crossed consecutive medium orders, both selected triangles,
unbatched row-major and column-major layouts, and batch counts up to 128.
The public dispatch timings alternated with the matching PyTorch operation.

| GPU | Newly enabled path | Cases per API | Median checked / unchecked vs Torch |
| --- | --- | ---: | ---: |
| RTX 4090 | Medium FP32 and FP64 | 488 | 1.24× / 1.41× |
| Radeon AI PRO R9700 | Medium FP32 and FP64 | 912 | 1.41× / 1.69× |
| RTX 4090 | Blocked FP64 | 32 | 1.54× / 1.58× |
| Radeon AI PRO R9700 | Blocked FP64 | 50 | 1.74× / 1.76× |

Previously unsupported FP64 shapes that now use the blocked path improved
the full GPTQ Hessian recovery sequence by 1.34× on RTX 4090 and 1.13× on
R9700 at the median versus the preceding dispatch. This sequence includes
factorization, inversion and the final upper factor. Its maximum relative
error against the independently damped FP64 inverse was below `1e-6`.
The direct Cholesky sweeps had maximum factor reconstruction residuals of
`1.31e-7` in FP32 and `8.87e-16` in FP64.

```bash
PYTHONPATH=. python scripts/benchmark_gpu_cholesky.py --dispatch --batch 64 --sizes $(seq 33 64)
PYTHONPATH=. python scripts/benchmark_gpu_cholesky.py --dispatch --upper --column-major --sizes $(seq 192 32 512)
```

### Measured unbatched order bands

The blocked solver is competitive well outside the 32- and 64-aligned
orders it was originally gated on. The dispatcher now uses per-GPU,
per-dtype and per-triangle order bands measured through the public call,
including the status read that `cholesky` performs. Orders outside a band
stay on PyTorch: the 48- and 64-row diagonal tiles and the 64-row panel
tile leave ragged tails that Torch handles faster.

| Target | FP64 lower | FP64 upper | FP32 upper |
| --- | --- | --- | --- |
| RTX 4090 (`sm_89`) | 33–2048 | 33–55, 65–2048 | 33–47, 65–79, 544–2048 |
| RTX 5090 (`sm_120`) | 33–48, 65–2048 | 33–48, 65–127, 160–512, 544–2048 | 65–2048 |
| Radeon AI PRO R9700 (`gfx1201`) | 33–64, 136–2048 | 33–64, 136–2048 | 33–48, 544–2048 |

FP32 lower factorization stays on Torch: the native path is slower at every
measured order. On Ada, the checked FP32 upper path ends its first band at
order 43 because the extra host status read erases the 44–47 wins that
`cholesky_ex` keeps. On Blackwell the checked FP64 upper path keeps its
existing order-512 cutoff.

Each band edge was timed through `linalg_dispatch` against PyTorch on the
same resident matrix, alternating the two calls. The table reports the
minimum speedup across every band edge and midpoint.

| GPU | FP64 lower | FP64 upper | FP32 upper |
| --- | ---: | ---: | ---: |
| RTX 4090 | 1.60× | 1.04× | 1.04× |
| RTX 5090 | 1.25× | 1.05× | 1.27× |
| Radeon AI PRO R9700 | 1.40× | 1.22× | 1.01× |

The checked `cholesky` entry also reads the factor status on the host, so its
small-order timings move with CPU load; the table reports device time measured
on an idle host.

Large orders keep the gain: order 2048 runs at 1.61× on the RTX 4090 and
2.38× on the R9700, both of which the old envelope already admitted. The new
bands add the ragged orders around them: order 70 reaches 2.84× on the RTX
4090 and order 136 reaches 1.71× on the R9700.
Maximum factor reconstruction residual against the FP64 oracle was
`1.3e-7` in FP32 and `8.9e-16` in FP64.

```bash
PYTHONPATH=. python scripts/benchmark_gpu_cholesky.py --sweep
```

## FP32 diagonal factorization and aligned FP64 Cholesky

For small FP32 orders 12–32, each diagonal tile accumulates the trailing
update in the original pivot order. An update thread scales the two pivot
entries in registers. The factor store scales the below-diagonal entries
after the final update, including the completed columns of a failed factor.

| Stage | Previous | Current FP32 tile |
| --- | --- | --- |
| Normalize a pivot column | Update the shared column, then synchronize the block | Multiply the two operands of the trailing update in registers |
| Factor storage | Store the already scaled column | Scale the completed columns while writing the result |
| Pivot failure | Publish the first failing pivot and keep the partial factor | Publish the same status and scale only previously completed columns |

```mermaid
flowchart TD
    Dispatch[linalg_dispatch] --> Eligible{Measured dtype, shape and options?}
    Eligible -- otherwise --> Torch[torch.linalg.cholesky or cholesky_ex]
    Eligible -- small FP32 tile --> Pivot[factor_tile publishes pivot reciprocal]
    Pivot --> Update[Update using scaled operands in registers]
    Update --> Decision{More pivots and positive pivot?}
    Decision -- yes --> Pivot
    Decision -- otherwise --> Store[Store completed columns and status]
    Eligible -- aligned FP64 order --> Blocked[Blocked native factorization]
```

On RTX 4090, the FP64 envelope adds the 64-aligned orders between the
previously enabled multiples of 128 starting at order 576. On R9700,
it includes every multiple of 64 from 320 to 1472. Each newly enabled order
was swept with both selected triangles and both checked and unchecked calls.

| Device and path | Timed cases | Minimum vs Torch | Median vs Torch | Median vs previous native |
| --- | ---: | ---: | ---: | ---: |
| RTX 4090 small FP32 `cholesky_ex` | 252 | 1.33× | 2.49× | 1.02× |
| Radeon AI PRO R9700 small FP32 `cholesky_ex` | 252 | 1.54× | 2.29× | 1.02× |
| RTX 4090 newly enabled FP64 | 48 | 1.42× | 1.79× | — |
| Radeon AI PRO R9700 newly enabled FP64 | 48 | 1.10× | 1.35× | — |

The small sweep covered unbatched matrices and batches of 1, 3, 7, 32,
and 128. Resident input calls were interleaved with the previous native
dispatch and PyTorch. The optimized and previous native factors and status
matched exactly across the successful sweep inputs. Maximum reconstruction
residuals against the original inputs were `7.5e-8` for FP32 and `9.3e-16`
for FP64.

```bash
PYTHONPATH=. python scripts/benchmark_gpu_cholesky.py --dispatch --batch 32 --sizes $(seq 12 32)
PYTHONPATH=. python scripts/benchmark_gpu_cholesky.py --dispatch --sizes $(seq 256 64 2048)
```

## Fused diagonal tiles and RTX 5090 Cholesky factorization

Blocked Cholesky factors the first diagonal tile while the other blocks copy
the selected input triangle. Each later panel solve is followed by a trailing
update that also factors the next diagonal tile. CUDA uses a 32-lane group
with one row per lane for that factorization. On R9700, the leading update
block reuses its shared tile for the diagonal factorization and writes the
result to global memory once.

| Stage | Previous | Current |
| --- | --- | --- |
| First blocked diagonal tile | Copy the input, then launch a diagonal factorization | The first copy block factors the diagonal directly from the input |
| Following diagonal tiles on CUDA | Launch the diagonal factorization separately | The leading trailing-update block factors the diagonal with a 32-lane group |
| Following diagonal tiles on R9700 | Write the update to global memory and reload it inside the same block | Factor the updated tile in shared memory |
| Small FP32 matrices on RTX 5090 | PyTorch | Use register subgroups through order 32 |
| Pivot status | Publish success or the first failing pivot | Each blocked level reads the previous pivot status and publishes its own |

```mermaid
flowchart TD
    A[linalg_dispatch] --> B{Measured Cholesky shape on the input GPU?}
    B -- no --> T[PyTorch Cholesky]
    B -- yes --> L[Load the GPU-specific Cholesky extension]
    L -- build unavailable --> T
    L -- loaded --> C{Blocked factorization?}
    C -- no --> D[factor_subgroup or factor_diagonal]
    C -- yes --> E[copy_and_factor forms the first diagonal tile]
    E --> F[solve_panel reads pivot status and solves the panel]
    F --> G[update_trailing updates the matrix and factors the next diagonal tile]
    G -- more panels --> F
    G -- final tile --> H[Return factor and first failing pivot]
    D --> H
    H -- checked call --> I[torch._linalg_check_errors]
```

The FP64 blocked path covers measured aligned orders through 2048 on all
three GPUs. CUDA also qualifies measured FP32 upper factors. Checked and
unchecked calls have separate eligibility limits where the cost of the status
read changes the result of the performance comparison. Calls with preallocated
`out=` buffers use the PyTorch implementation.

The blocked sweep ran from orders 96 through 2048 and crossed both selected
triangles, row-major and column-major inputs, and `cholesky`, `cholesky_ex`,
and `cholesky_ex(check_errors=True)`. Speeds are warmed wall-time medians.

| Blocked FP64 | Cases | Median vs PyTorch | Median vs prior native on overlapping cases |
| --- | ---: | ---: | ---: |
| RTX 4090 | 456 | 1.97× | 1.09× |
| RTX 5090 | 400 | 1.76× | Previously on PyTorch |
| Radeon AI PRO R9700 | 528 | 2.65× | 1.54× |

For FP32, 48 blocked upper cases on RTX 4090 and 120 on RTX 5090 measured
median speedups of 1.16× and 1.19× over PyTorch. A separate RTX 5090 sweep
of 756 FP32 calls at sampled orders through 32 measured 1.78× at the median.
Previously native blocked factors and statuses matched bitwise. Maximum
normalized reconstruction errors for the blocked sweep were `1.03e-7` in
FP32 and `1.11e-15` in FP64.

The full GPT-QModel FP64 Hessian recovery sequence improved 1.04× on RTX 4090,
1.29× on RTX 5090, and 1.36× on R9700 at the median over the sampled orders
96 through 2048, relative to the previous dispatch. The resulting factors
changed by at most `1.4e-15` in relative Frobenius norm.

```bash
PYTHONPATH=. python scripts/benchmark_gpu_cholesky.py --dispatch --sizes $(seq 160 32 512)
PYTHONPATH=. python scripts/benchmark_gpu_cholesky.py --dispatch --upper --column-major --sizes $(seq 576 64 2048)
```

## Native Jacobi SVD and pseudoinverse on three GPU families

The FP32 SVD and pseudoinverse share FP64 one-sided Jacobi rotations.
The RTX 5090 uses the input device's `sm_120` build. The R9700 also
qualifies additional matrices with up to 32 rows and columns through
128 batch entries. Long rectangles have batch floors by GPU and shape.
On CUDA, square orders 49–64 need a batch of at least 12 to amortize
the Jacobi work on inputs with a wide singular spectrum.
Explicit Torch driver and output options follow the Torch path.

| Stage | Before | After |
| --- | --- | --- |
| RTX 5090 | PyTorch | Native on measured shapes |
| Per-matrix workspace | Both Jacobi matrices in shared memory or both in global memory | Prefer shared memory, with a split workspace that can keep the right vectors in shared memory |
| Jacobi round schedule | Recompute the pair endpoints with remainder operations each round | Advance and wrap the two endpoints |
| Checked status through batch 128 | PyTorch device status reduction | Copy the flags on the current stream and call the original Torch error check for any failed entry |

```mermaid
flowchart TD
    D[linalg_dispatch] --> G{svd_supported or pinv_supported}
    G -- Eligible --> L[Load the input device extension]
    G -- Other inputs or options --> T[PyTorch]
    L --> J[run_jacobi launches on the current stream]
    J --> C{Batch through 128}
    C -- Yes --> F[Copy the status flags]
    C -- No --> E[Check status through Torch]
    F -- All succeeded --> R[Return factors or inverse]
    F -- Failed entry --> E
    E -- All succeeded --> R
    E -- Jacobi declines input --> T
```

Warmed public dispatch was timed across FP32 square and rectangular
matrices with dimensions 1–256, both orientations, unbatched calls, and
leading batch dimensions with up to 128 entries. The table covers the
qualified random-input sweep.

| GPU | Timed calls | Minimum vs Torch | Median vs Torch | Median vs previous native for orders through 16 |
| --- | ---: | ---: | ---: | ---: |
| RTX 4090 | 2,016 | 1.16× | 6.52× | 1.06× |
| RTX 5090 | 1,986 | 1.19× | 6.19× | — |
| Radeon AI PRO R9700 | 2,770 | 1.49× | 9.45× | 1.18× |

The 740 newly covered small R9700 calls had a median speedup of
5.96×. On overlapping shapes the RTX 4090 and R9700 matched the
previous native outputs bit for bit. The maximum normalized SVD
reconstruction error in FP64 was `6.93e-8`. The pseudoinverse tests
also check the FP64 Torch oracle and the rank cutoff fallback.

```bash
PYTHONPATH=. python scripts/bench_gpu_linalg_svd.py --op svd --sweep-compact --iterations 2
PYTHONPATH=. python scripts/bench_gpu_linalg_svd.py --op pinv --sweep-compact --iterations 2
```

### FP64 inputs

The Jacobi kernel is templated on the input and output scalar type while the
rotations stay in FP64. FP64 matrices use the same measured shape envelope as
FP32, and the pseudoinverse default cutoff follows the input dtype's epsilon
instead of always using FP32 epsilon. A full envelope sweep measured every
qualified shape:

| GPU | Qualified shapes | Minimum vs Torch | Maximum reconstruction error | Maximum orthogonality error |
| --- | ---: | ---: | ---: | ---: |
| RTX 4090 | 387 | 4.16× | 8.1e-15 | 6.5e-13 |
| RTX 5090 | 383 | 5.68× | 8.1e-15 | 6.5e-13 |
| Radeon AI PRO R9700 | 438 | 1.36× | 8.1e-15 | 6.5e-13 |

The FP64 pseudoinverse matched the Torch FP64 oracle to `7.5e-13` and was
7–76× faster on the sampled full-rank shapes. Near the rank cutoff it keeps
the Torch fallback.

```bash
PYTHONPATH=. python scripts/bench_gpu_linalg_svd.py --op svd --dtype float64 --sweep-compact --iterations 2
```

## SVD and pseudoinverse with a long dimension up to 256

The reduced FP32 SVD and pseudoinverse use FP64 Jacobi arithmetic for
long dimensions 129–256 and short dimensions up to 32. RTX 4090 uses
a batch floor by short dimension. R9700 qualified single matrices
throughout this range. Both orientations use the same solver.

| Case | Before | After |
| --- | --- | --- |
| Long dimension 129–256 | PyTorch | Native for the qualified reduced shapes |
| Rank-deficient SVD scratch | Fixed shared allocation | Tail of the per-matrix workspace |
| Pseudoinverse product | Compute the weight in each output dot product | Scale each work value once in FP64 |

```mermaid
flowchart TD
    D[linalg_dispatch] --> G{svd_supported or pinv_supported}
    G -- Outside supported range --> T[PyTorch]
    G -- Eligible --> K[jacobi_svd_kernel]
    K -- SVD --> F[Reduced factors]
    K -- pinv --> P[Scale work columns and form inverse]
    K -- Nonconvergence or ambiguous rank cutoff --> T
```

The shape sweep crossed 12 long dimensions, 11 short dimensions, both
orientations, and eight batch forms through 32 matrices.

| GPU | Cases per API | Median SVD / pinv vs Torch | Minimum SVD / pinv vs Torch |
| --- | ---: | ---: | ---: |
| RTX 4090 | 1,568 | 7.83× / 7.35× | 1.06× / 1.12× |
| Radeon AI PRO R9700 | 2,112 | 6.21× / 6.90× | 1.11× / 1.10× |

The maximum relative SVD reconstruction error was `7.37e-8`.
The maximum relative pseudoinverse error against the FP64 oracle
was `3.18e-8`. Tests also exercise rank-deficient inputs and the
full-factor fallback.

```bash
PYTHONPATH=. python scripts/bench_gpu_linalg_svd.py --op svd --sweep-long-rectangular --iterations 2
PYTHONPATH=. python scripts/bench_gpu_linalg_svd.py --op pinv --sweep-long-rectangular --iterations 2
```

## Smaller rectangular SVD and pseudoinverse batches

The existing FP64 Jacobi kernel now handles more low-batch FP32 input
shapes. The sweep crossed long dimensions 48, 49, 56, 64, 72, 80, 96,
112, and 128 with short dimensions 16, 24, and 32. It tested both
orientations, batch counts 1–7, and unbatched inputs.

| Device | Minimum batch by short dimension 16 / 24 / 32 | Newly measured batched cases | Median batched speedup | Median unbatched speedup |
| --- | --- | ---: | ---: | ---: |
| RTX 4090 | 1 / 2 / 4 | 612 | 4.33× | 1.82× |
| Radeon AI PRO R9700 | 1 / 1 / 1 | 756 | 9.15× | 2.98× |

Speedups compare warmed public dispatch with the matching PyTorch operation.
The confirmation also measured 36 unbatched cases on RTX 4090 and 108 on
R9700. The floor was 1.48× on RTX 4090 and 1.86× on R9700 across eligible
batched and unbatched measurements. The maximum normalized reconstruction
or pseudoinverse error against the FP64 reference was below `5.2e-8`.

```bash
PYTHONPATH=. python scripts/bench_gpu_linalg_svd.py --op svd --sweep-small-batches --iterations 5
PYTHONPATH=. python scripts/bench_gpu_linalg_svd.py --op pinv --sweep-small-batches --iterations 5
```

### Narrow rectangles with a long dimension of 33–128

Both orientations of contiguous FP32 input can use the native reduced SVD
and pseudoinverse from a single matrix through larger batches. The expanded
envelope covers a short dimension of 1–16 on CUDA and 1–32 on ROCm.

| Input | Previous eligibility | Expanded eligibility |
| --- | --- | --- |
| CUDA, long dimension 33–128 and short dimension 1–16 | Batch 8 or larger, with single-matrix support for selected width-16 shapes | Any nonempty batch and unbatched input |
| ROCm, long dimension 33–128 and short dimension 1–32 | Batch 8 or larger, with single-matrix support for selected widths 16, 24, and 32 | Any nonempty batch and unbatched input |

```mermaid
flowchart TD
    D[linalg_dispatch] --> G{"svd_supported or pinv_supported"}
    G -- Eligible --> J[FP64 Jacobi on the input device and current stream]
    J -- Converged and cutoff resolved --> R[Return FP32 factors or inverse]
    J -- Nonconvergence or ambiguous cutoff --> T[PyTorch]
    G -- Other options or shapes --> T
```

```bash
PYTHONPATH=. python scripts/bench_gpu_linalg_svd.py --op svd --sweep-narrow-rectangular --iterations 2
PYTHONPATH=. python scripts/bench_gpu_linalg_svd.py --op pinv --sweep-narrow-rectangular --iterations 2
```

## Inverse of strided EXL3 blocks

EXL3 supplies diagonal Cholesky blocks as a strided batch. For each
block, the kernel tests whether it is finite, lower triangular, and
would keep every diagonal pivot. It forms the LU multipliers in
parallel and applies forward substitution in pivot order to the
identity. Per-block pivot status and the column-major output are
available to the same checked and unchecked callers.

| Case | Before | After |
| --- | --- | --- |
| Eligible strided lower blocks | Pivot scan and dense elimination | Form multipliers and apply forward substitution |
| Block that requires pivoting | Pivoted LU | Pivoted LU |
| Qualified FP64 inverse | PyTorch | Native up to order 24 on RTX 4090 or 32 on R9700, with measured batch caps |

```mermaid
flowchart TD
    D[linalg_dispatch] --> G{inv_ex_supported}
    G -- Outside supported range --> T[PyTorch]
    G -- Eligible --> K[lu_solve_kernel]
    K --> L{Strided lower block with stable pivots?}
    L -- Yes --> F[Form multipliers and forward substitute]
    L -- Dense, singular, or requires a swap --> P[Pivoted LU]
    F --> C[Column-major inverse and pivot status]
    P --> C
    C -- Checked call --> E[torch._linalg_check_errors]
```

The FP64 sweep crossed dense, lower-triangular and upper-triangular
matrices, unbatched inputs and batches up to 512. Ratios compare warmed
public dispatch with the matching PyTorch call.

| GPU | New FP64 cases per API | Median inv / inv_ex | Minimum inv / inv_ex | EXL3 inverse plus BMM median vs Torch |
| --- | ---: | ---: | ---: | ---: |
| RTX 4090 | 180 | 2.03× / 3.06× | 1.27× / 1.26× | 1.66× |
| Radeon AI PRO R9700 | 92 | 1.54× / 3.10× | 1.17× / 1.83× | 1.42× |

For the 17 EXL3 inverse plus BMM cases per GPU, spanning block widths
6–32 and batches 32–512, the median speedup over the preceding native
implementation was 1.18× on RTX 4090 and 1.08× on R9700. The resulting
products matched the previous implementation, with maximum relative
error `1.09e-7` against the FP64 oracle.

```bash
PYTHONPATH=. python scripts/bench_gpu_lu.py --inverse
```

### FP64 inverse orders 17–32 on R9700

The R9700 FP64 inverse was previously capped at order 16 and batch 128.
Warmed public dispatch now shows that orders 17–32 stay ahead of Torch
through batch 256, and that orders through 16 keep winning through batch
32,768. The widest winning batch shrinks as the order grows, so the
envelope is a band rather than a rectangle:

| Order | Winning batch range | Minimum speedup in band |
| --- | --- | ---: |
| 1–16 | 1–32,768 | 2.81× |
| 17–24 | 1–256 | 1.18× |
| 25–32 | 1–256 | 1.07× |

Beyond these batches the kernel loses to Torch — 0.70–0.94× at batch 512 for
orders 17–32 — so those calls stay on the Torch path. The measured band
edges are asserted by `test_inverse_batch_bands_match_measured_edges`; the
earlier order-16 and batch-1024 caps fail that test. The NVIDIA bands are
listed in [Wider LU batch coverage](#wider-lu-batch-coverage).

## Single-RHS LU solve coverage

On R9700, the single-RHS LU kernel packs two order-9–16 systems into a
wave and four order-6–8 FP64 systems into a wave at batches of 256 or more.
Each subgroup keeps the previous pivot and arithmetic order. Its shuffle
mask accounts for partial groups at the end of a batch. RTX 4090 uses
full-warp systems for these orders.

The single-RHS dispatcher also qualifies orders 33, 36, 40, 44, 48, 52,
56, 60 and 64. Those orders previously required a batch that was a multiple
of 64, which excluded most real batches even though the kernel itself has no
such constraint. A sweep of 16 batch sizes (1, 2, 3, 5, 7, 17, 33, 47, 63,
65, 97, 127, 129, 191, 200 and 256) for every order and dtype now admits:

| GPU | Dispatched wide shapes | Minimum versus Torch |
| --- | ---: | ---: |
| RTX 4090 | 279 of 288 | 1.04× |
| RTX 5090 | 283 of 288 | 1.03× |
| Radeon AI PRO R9700 | 251 of 288 | 1.05× |

Every remaining shape falls back to Torch because it measured at or near
parity. The unbatched crossover depends on target and dtype: FP32 stays
native through order 56 on the RTX 4090 and 64 on the other two, while FP64
stops at 36 on the RTX 4090, 44 on the RTX 5090 and 64 on the R9700.

The R9700 narrows faster with batch than the NVIDIA parts. Orders 33–44 and
52 stay ahead only through batch 224 in FP32 and 96 in FP64, whereas 48–64
keep winning to 448–512. Order 64 in FP64 also returns to parity around
batch 200, so its qualifying range resumes at 256. For wide orders, the FP32
batch cap is 1024 on the RTX 4090 and 8192 on the RTX 5090; the FP64 cap is
256 on both NVIDIA parts.

```bash
PYTHONPATH=. python scripts/bench_gpu_lu.py --small
PYTHONPATH=. python scripts/bench_gpu_lu.py
```

### Matrix right-hand sides

TWLA's Cayley transform supplies a square RHS. The same dispatcher
also covers dense RHS widths 2 through 64. The qualified order limit is
32 for FP32 and 16 for FP64. On R9700, the limits above order 16 in FP32
and above order 2 in FP64 also depend on batch size. The packed
single-RHS kernels keep their original launch and coverage.

| Input | Previous native coverage | Current native coverage |
| --- | --- | --- |
| FP32 multiple RHS | Order ≤16, width ≤8 | Order ≤32, width ≤64 |
| FP64 multiple RHS | Order ≤8, width ≤8 | Order ≤24 on NVIDIA, ≤16 on R9700, width ≤64 |
| R9700 shared LU at orders 20–32 | Serial pivot scan | Subgroup reduction with the same pivot tie order |

```mermaid
flowchart TD
    D[linalg_dispatch] --> G{solve_ex_supported}
    G -- Outside supported range --> T[PyTorch]
    G -- Single RHS --> V[lu_vector_kernel or lu_vector_large_kernel]
    G -- Multiple RHS --> M[lu_solve_kernel]
    M --> P[Pivoted LU and substitution per RHS column]
    V --> C[Solution and pivot status]
    P --> C
    C -- Checked call --> E[torch._linalg_check_errors]
```

The sweep covered dense pivoted systems and Cayley transforms, orders
2–32, RHS widths 2–64, and batches up to 512. Each ratio compares warmed
public dispatch with the matching PyTorch call.

| GPU | Newly qualified cases per API | Median solve / solve_ex | Minimum solve / solve_ex |
| --- | ---: | ---: | ---: |
| RTX 4090 | 1,488 | 1.78× / 2.75× | 1.05× / 1.08× |
| Radeon AI PRO R9700 | 1,220 | 1.41× / 2.37× | 1.03× / 1.10× |

The maximum relative solution error across these cases was `3.01e-7`
against the FP64 oracle. The checked TWLA Cayley sequence, including the
formation of its operands, had a median 1.56× speedup on RTX 4090 and
1.53× on R9700.

```bash
PYTHONPATH=. python scripts/bench_gpu_lu.py --multi-rhs
```

The dense-RHS bands were re-measured at widths 8, 16, 32 and 64 and batches
1–256. FP64 extends to order 24 on both NVIDIA parts: orders through 20 win
at every batch, and orders 21–24 win from batch two. The R9700 keeps FP64 at
order 16 because its narrow widths lose from order 17, and its FP32 band now
reaches batch 256 instead of 128. The RTX 5090 also admits FP32 orders 17–24
at every batch.

| Target | FP32 multi-RHS | FP64 multi-RHS |
| --- | --- | --- |
| RTX 4090 | Order ≤32, any batch | Order ≤20 any batch; 21–24 from batch 2 |
| RTX 5090 | Order ≤24 any batch; 25–32 from batch 128 | Order ≤20 any batch; 21–24 from batch 2 |
| R9700 | Order ≤16 any batch; 17–32 through batch 256 | Order ≤16 |

A sweep of 192 NVIDIA and 120 R9700 dispatched combinations gave minimum
speedups of 1.15× and 1.19×; the only sub-parity cell is the pre-existing
RTX 5090 order-32 width-8 batch-256 case at 0.99×.

### Register LU for solves and inverses

For qualified matrix sizes, the register path of `lu_solve_kernel` assigns one physical row
to each lane and tracks the pivot order in registers. Ties choose the first
logical row. A block publishes the factors and permutation once, then
its threads reuse the same substitution routine for all RHS columns.
Strided EXL3 blocks retain the lower-triangular check where it was
already selected. On R9700, a wave can also solve four small FP32
single-RHS systems using independent eight-lane groups.

| Stage | Previous | Current |
| --- | --- | --- |
| General factorization for selected matrix RHS and inverse shapes | Shared LU updates and physical row swaps | Warp-local registers and logical row swaps |
| R9700 single-RHS FP32 systems through order 8 | One system per wave | Four independent systems per wave |
| Qualified RTX 5090 LU | PyTorch | Native `sm_120` extension selected on the input device |

On the non-register shared-LU path, each RHS substitution now stages its
running solution in the output column instead of a per-thread local array.
That removes the 64–256 byte local-memory stack from the shared-LU kernels
(the register path keeps its array to avoid FP32 regressions) and is bitwise
identical to the previous substitution.  On the RTX 4090 at batch 32,768 it
removes about 0.5 ms from the FP32 order-24 inverse and about 0.2 ms from the
FP64 order-24 inverse; see
[native LU and vector-norm scratch](kernel-scratch-lifecycle.md#native-lu-and-vector-norm-scratch).

```mermaid
flowchart TD
    D[linalg_dispatch] --> G{Measured device and operands}
    G -- Outside measured range --> T[torch.linalg]
    G -- Eligible --> L[load_kernel on input ordinal]
    L -- Build unavailable --> T
    L -- Single right-hand side --> V[lu_vector_kernel or lu_vector_large_kernel]
    L -- Measured matrix right-hand sides or inverse --> W[lu_solve_kernel with register factorization]
    L -- Other eligible matrix right-hand sides or inverse --> S[lu_solve_kernel]
    W --> P[Publish LU and permutation to shared memory]
    P --> U[Forward and backward substitution]
    S --> U
    S -- Qualified lower-triangular inverse --> R[Return result and pivot status]
    V --> R
    U --> R
    R -- Checked call --> I[torch._linalg_check_errors]
```

Single-RHS solve and inverse bands through order 32 are listed in
[Wider LU batch coverage](#wider-lu-batch-coverage). Multi-RHS remains capped
at batch 512. Wide single-RHS FP32 systems reach batch 1024 on the RTX 4090
and 8192 on the RTX 5090; wide FP64 systems stay capped at 256.

The benchmark selects shapes through the production dispatcher and compares
checked and unchecked calls with the corresponding PyTorch operation.

```bash
PYTHONPATH=. python scripts/bench_gpu_lu.py --small
PYTHONPATH=. python scripts/bench_gpu_lu.py --multi-rhs
PYTHONPATH=. python scripts/bench_gpu_lu.py --inverse
```

## Wider LU batch coverage

The LU extension now accepts up to 32,768 matrices in one launch, up from
1,024. Warmed public-dispatch sweeps over every order 1–32 and batches
through 32,768 produced per-target, per-dtype bands. Bands that lost to
Torch above a measured batch threshold fall back instead of running the
slower native path. Multi-RHS calls retain the earlier batch cap of 512.

Single-RHS solve bands (`order: batch`):

| Target | FP32 solve | FP64 solve |
| --- | --- | --- |
| RTX 4090 | 1–32: 1–32,768 | 1: 1–8,192; 2: 1–4,096; 3–7: 1–2,048; 8–16: 1–1,024; 17–19: 1–512; 20–32: 1–32,768 |
| RTX 5090 | 1–8: 1–32,768; 9–10: 1–16,384; 11–16: 1–32,768; 17–20: 1–1,024; 21–22: 1–2,048; 23: 1–4,096; 24–27: 1–1,024; 28–32: 1–32,768 | 1: 1–4,096; 2: 1–2,048; 3–5: 1–1,024; 6–16: 1–512; 17–19: 1 or 32–512; 20–24: 1 or 32–32,768; 25–32: 1–32,768 |
| Radeon AI PRO R9700 | 1–16: 1–32,768; 17–21: 1–4,096; 22–32: 1–32,768 | 1–16: 1–32,768; 17–22: 256–1,024; 23: 256–32,768; 24: 256–1,024 and 4,096–32,768; 25–27: 256–32,768; 28–32: 256–1,024 and 4,096–32,768 |

Single-RHS inverse bands (`order: batch`):

| Target | FP32 inverse | FP64 inverse |
| --- | --- | --- |
| RTX 4090 | 1–2: 1–32,768; 3–5: 1–16,384; 6–8: 1–8,192; 9–32: 1–32,768 | 1: 1–16,384; 2: 1–8,192; 3–4: 1–4,096; 5–6: 1–2,048; 7–8: 1–1,024; 9: 1–32,768; 10: 1–4,096; 11–16: 1–1,024; 17–32: 1–32,768 |
| RTX 5090 | 1–11: 1–32,768; 12–13: 1–16,384; 14: 1–8,192; 15: 1–2,048; 16: 1–8,192; 17–24: 1–32,768; 25–27: 1–2,048; 28: 1–512; 29–32: 1–1,024 | 1–6: 1–32,768; 7: 1–4,096; 8: 1–1,024; 9–11: 1–32,768; 12: 1–1,024 and 4,096–16,384; 13–15: 1–32,768; 16: 1–512; 17–31: 1–32,768; 32: 256–32,768 |
| Radeon AI PRO R9700 | 1–16: 1–32,768; 17–19: 1–2,048; 20–22: 1–1,024; 23: 1–2,048; 24–26: 1–1,024; 27: 1–2,048; 28–29: 1–1,024; 30: 1–2,048; 31: 1–32,768; 32: 1–512 | 1–16: 1–32,768; 17–32: 1–256 |

The warmed sweeps covered every order 1–32 at batches 1, 256, 512, 1,024,
2,048, 4,096, 8,192, 16,384, and 32,768, then re-measured every band edge and
a geometric interior batch with nine alternating samples. Every case was
checked against an FP64 Torch oracle; the maximum relative error was below
`3.2e-7` in FP32 and `2.4e-16` in FP64.

| GPU | Timed cases | Minimum vs Torch | Median vs Torch | Maximum vs Torch | Max FP32 error | Max FP64 error |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| RTX 4090 | 129 | 1.074× | 1.803× | 3.938× | 2.13e-7 | 2.33e-16 |
| RTX 5090 | 212 | 1.054× | 1.575× | 2.694× | 3.15e-7 | 2.32e-16 |
| Radeon AI PRO R9700 | 144 | 1.034× | 1.454× | 112.62× | 2.49e-7 | 2.18e-16 |

```bash
PYTHONPATH=. python scripts/bench_gpu_lu.py --batch-sweep
```

## Small batched symmetric eigensolve

`linalg_dispatch("eigh", matrix, UPLO=...)` uses the native Jacobi solver
for square FP32 and FP64 matrices and one-dimensional batches of up to 64.
The order limits depend on dtype, GPU, and batch size. R9700 uses Torch
for batches containing multiple order-1 matrices.

| Stage | Previous | Current |
| --- | --- | --- |
| Batch routing | Torch handles rank-3 input | A native block solves each matrix in the measured envelope |
| Solver status | Read the scalar status | Reduce per-matrix status for a batch, then read once |
| Input layout | One strided matrix | Independent batch, row, and column strides, including a zero batch stride |

```mermaid
flowchart TD
    Dispatch[linalg_dispatch] --> Eligible{eigh_supported}
    Eligible -- yes --> Solve[Launch symmetric_eigh per matrix]
    Eligible -- otherwise --> Torch[torch.linalg.eigh]
    Solve --> Status{Any solver failure?}
    Status -- yes --> Torch
    Status -- no --> Result[Return ascending values and eigenvectors]
```

The qualification sweep timed warm public dispatch over consecutive matrix
orders and batch counts 1, 2, 5, 17, 33, and 64, with unbatched cases as
well. It used symmetric and covariance inputs and both triangle selections.

| Newly enabled cases | Shape and dtype combinations | Minimum vs Torch | Median vs Torch | Maximum vs Torch |
| --- | ---: | ---: | ---: | ---: |
| RTX 4090 | 148 | 1.22× | 1.71× | 3.22× |
| Radeon AI PRO R9700 | 486 | 1.17× | 2.19× | 4.28× |

The FP64 envelope follows the measured kernel-template crossover rather than
a single maximum order. On the RTX 5090, orders 1–30 and 33–38 stay native;
the newly admitted 23–30 and 33–38 ranges run at 1.07–1.78×. The RTX 4090
covers 1–28 and 33–36, with the new 23–28 and 33–36 ranges at 1.04–1.97×.
Orders 29–32 fall to Torch because the 32-row template loses there, while the
48-row template wins again from order 33. The R9700 runs FP32 and FP64 through
the full 1–48 range at every batch size; the newly admitted FP32 orders 41–48
run at 1.27–1.94×.

The maximum normalized reconstruction error was below `1e-7` for FP32
and `1.1e-14` for FP64. The sweep also checked orthogonality and eigenvalues
against a CPU FP64 reference.

```bash
PYTHONPATH=. python scripts/bench_gpu_eigh.py --sweep-batches
```

### Fewer operations per Jacobi round

The kernel assigns each pair of rotations directly to a distinct
upper 2×2 tile and precomputes its pair indices. A round with no active
rotation skips the matrix and eigenvector updates. The rotation order,
pivot cutoff, FP64 arithmetic, and status check continue to apply.
On R9700 at orders 9–20, a square pair traversal with a triangular
predicate is faster. The same kernel specializes the traversal and
barrier sequence for those orders.

| Stage | Previous | Current |
| --- | --- | --- |
| Pair traversal | Visit square pair coordinates and filter one triangle | Precompute the coordinates of distinct rotation pairs |
| Inactive round | Visit matrix and basis updates and synchronize again | Skip both updates after the block-wide activity check |
| Largest native FP32 orders | 4 on RTX 4090 and 36 on R9700 | 6 on RTX 4090 and 44 on R9700 with at least eight matrices |
| Largest native FP64 orders | 20 on RTX 4090 and 44 on R9700 | 22 on RTX 4090, 24 with at least 32 matrices, and 48 on R9700 |

```mermaid
flowchart TD
    D[linalg_dispatch] --> E{eigh_supported}
    E -- Outside measured range --> T[torch.linalg.eigh]
    E -- Eligible --> K[symmetric_eigh]
    K --> H{R9700 order 9 through 20?}
    H -- Yes --> R[Update distinct matrix tiles and basis]
    H -- No --> A{Any active rotation in this round?}
    A -- Yes --> R[Update distinct matrix tiles and basis]
    R --> S[Finish round]
    A -- No --> S
    S -- More rounds --> H
    S -- Converged --> F[Sort and return eigenpairs]
    S -- Failure status --> T
```

The expanded range was swept with dense symmetric, clustered, and
diagonal spectra, both selected triangles, and unbatched inputs and
batches of 1, 2, 3, 7, 8, 9, 16, 17, 32 and 64.

| Device | Dtype | Newly enabled cases | Median vs Torch | Minimum vs Torch |
| --- | --- | ---: | ---: | ---: |
| RTX 4090 | FP32 | 132 | 1.24× | 1.06× |
| RTX 4090 | FP64 | 156 | 1.69× | 1.15× |
| Radeon AI PRO R9700 | FP32 | 288 | 1.63× | 1.04× |
| Radeon AI PRO R9700 | FP64 | 264 | 1.98× | 1.35× |

Existing dense FP64 orders 9–20 on RTX 4090 ran 1.09× faster than the prior
native dispatch at the median. On R9700, existing dense FP32 and FP64
orders 22–44 ran 1.17× faster at the median. The new solver matched the
previous kernel's eigenvalues and eigenvectors exactly in the sweeps.
Maximum normalized reconstruction error was `9.52e-8` and maximum
orthogonality residual was `5.96e-8`. An additional R9700 sweep covered
every order 9–20, both dtypes, and unbatched and batched systems through
64 matrices. The tuned traversal was 1.05× faster at the median than the
initial compact traversal in both dtypes, with identical eigenpairs.

```bash
PYTHONPATH=. python scripts/bench_gpu_eigh.py --sweep-batches --triangle L
PYTHONPATH=. python scripts/bench_gpu_eigh.py --sweep-batches --triangle U
```


### Consecutive eigenvector storage and sweep completion

`symmetric_eigh` stores each eigenvector contiguously in shared memory so
adjacent lanes work on adjacent coefficients. It precomputes lane coordinates
before the rotation loop and uses wider blocks for larger matrices. The R9700
keeps a smaller block at orders 9–12.

Diagonal inputs go straight to sorting. For orders above eight, a block-wide
scan checks every remaining pivot against the same `needs_rotation` predicate
as the solver. When the next sweep would contain no active rotations, the
solver can sort immediately. The scan retains the correction for small
eigenvalues in ill-scaled systems. The final sweep and nonfinite checks apply
the original fallback policy. A single solver flag uses a scalar read. For
batched inputs the solver copies the flags on the input stream and checks
them in a bounded host buffer.

| Stage | Previous | Current |
| --- | --- | --- |
| RTX 5090 | Torch | Measured shapes use the `sm_120` extension |
| Shared eigenvector updates | Strided coefficients and per-round indexing | Contiguous coefficients and precomputed lane coordinates |
| Convergence | Full inactive sweep | One block-wide pivot scan for orders above eight |
| Batched status | Device reduction followed by a scalar read | Copy status flags and check them on the host |
| Explicit `out` buffers | Dispatch could reject the keyword | Torch writes the destination tensors |

```mermaid
flowchart TD
    E[linalg_dispatch] --> S{eigh_supported}
    S -- Eligible --> J[load_kernel on input ordinal]
    S -- Outside envelope or out buffers --> T[torch.linalg.eigh]
    J -- Build unavailable --> T
    J -- Launched --> V{symmetric_eigh input}
    V -- Nonfinite --> F[Failure flag]
    V -- Diagonal --> B[Sort eigenpairs]
    V -- Other --> R[Jacobi sweep]
    R --> C{Inactive pivots or sweep limit}
    C -- All inactive --> B
    C -- Active and budget remains --> R
    C -- Failure --> F
    B --> H[Copy status flags on the input stream]
    F --> H
    H -- Any failed system --> T
    H -- Success --> O[Return sorted eigenpairs]
```


| Device | FP32 maximum order | FP64 maximum order |
| --- | --- | --- |
| RTX 4090 | 6 | 22, or 24 with at least 32 systems |
| RTX 5090 | 6 for a single system, or 2 otherwise | 22 |
| Radeon AI PRO R9700 | 40 through seven systems, 44 through 15, or 48 with at least 16 | 48 |

A single batch dimension can hold up to 64 native systems. Larger orders use Torch.
The benchmark sweeps dimensions and batches with several spectra and both
memory layouts. It alternates the timing order to reduce clock and
temperature effects.

```bash
PYTHONPATH=. python scripts/bench_gpu_eigh.py --sweep-batches --triangle L
PYTHONPATH=. python scripts/bench_gpu_eigh.py --sweep-batches --triangle U --strided
```

### Two batch dimensions for LeapQuant

LeapQuant fits its low-rank compensator from a covariance tensor shaped
`[sequences, heads, order, order]`. The default rank of four and four
oversampling columns produce order-eight covariance matrices.
The native solver accepts these FP32 inputs through order 32 with measured
per-target order and batch bands. Each kernel block derives its sequence and
head offsets from their independent input strides, including broadcast
strides.

| Stage | Previous | Current |
| --- | --- | --- |
| Rank-four FP32 eligibility | PyTorch eigensolve | Measured per-GPU ranges use `eigh_supported` |
| Batch addressing | One native batch dimension | Two independent input batch strides and column-major eigenvector matrices |
| Status collection | Up to 64 native flags | One caller-local read of the batch flags on the input stream |
| Wide rank-four batches | 256 systems below order 13, 64 above | Measured per-order bands through 32,768 systems |

The rank-four bands are inclusive in order and batch:

| Target | FP32 rank-four order: batch |
| --- | --- |
| RTX 4090 | 2: 1–32,768; 3: 1–1,024; 4: 1–1,280; 5–6: 1–512 |
| RTX 5090 | 2: 1–896 and 1,408–32,768 |
| Radeon AI PRO R9700 | 2: 1–32,768; 3: 1–3,072; 4: 1–16,384; 5: 1–2,048; 6: 1–4,096; 7: 1–2,048; 8: 1–32,768; 9–12: 1–512; 13: 1–128; 14: 1–256; 15: 1–128; 16: 1–256; 17: 1–2,048 and 16,384–32,768; 18: 1–32,768; 19: 1–2,048 and 16,384–32,768; 20: 1–32,768; 21: 1–2,048 and 16,384–32,768; 22: 1–32,768; 23: 1–2,048 and 24,576–32,768; 24: 1–32,768; 25: 1–2,048 and 24,576–32,768; 26: 1–2,048 and 8,192–32,768; 27–28: 1–2,048 and 16,384–32,768; 29: 1–512 and 24,576–32,768; 30: 1–2,048 and 16,384–32,768; 31: 1–512 and 16,384–32,768; 32: 1–32,768 |

The qualification sweep timed warmed public `linalg_dispatch("eigh", ...)`
against `torch.linalg.eigh` on resident operands, alternating call order and
taking medians, over every band edge and midpoint plus small batches. Every
case was checked against an FP64 reconstruction and eigenvalue oracle.

| GPU | Qualified cases | Minimum vs Torch | Median vs Torch | Maximum vs Torch | Max FP32 values error | Max FP32 reconstruction error |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| RTX 4090 | 23 | 1.042× | 1.530× | 2.540× | 1.43e-6 | 2.28e-7 |
| RTX 5090 | 8 | 1.061× | 1.280× | 2.927× | 4.77e-7 | 1.47e-7 |
| Radeon AI PRO R9700 | 140 | 1.046× | 1.221× | 3.393× | 7.63e-6 | 4.10e-7 |

```mermaid
flowchart TD
    L[LeapQuant covariance] --> D[linalg_dispatch]
    D --> S{eigh_supported}
    S -- Eligible --> E[symmetric_eigh uses both batch strides]
    S -- Outside measured range --> T[torch.linalg.eigh]
    E --> F{Any system failed?}
    F -- Yes --> T
    F -- No --> O[Return eigenpairs with both batch dimensions]
```

The benchmark crosses matrix orders, sequence counts, and head counts with
dense symmetric, rank-deficient, and clustered spectra. It also tests
covariance and diagonal inputs.

```bash
PYTHONPATH=. python scripts/bench_gpu_eigh.py --sweep-rank-four --triangle L
PYTHONPATH=. python scripts/bench_gpu_eigh.py --sweep-rank-four --triangle U --strided
```

### Wide batches above 64 systems

The native Jacobi solver now accepts 3-D batches above 64 systems through
32,768 matrices. The C++ status read uses a thread-local host buffer sized to
the batch instead of a fixed 256-entry stack array, so a wide batch shares one
stream-ordered copy and one host check. Rank-four batches share the same
32,768-system ceiling with the measured per-order bands above.

Unbatched FP64 coverage also extends past the 32-row template gap: Ada accepts
orders 1–30 and 32–44, Blackwell orders 1–45, and the R9700 orders 1–48.
Batches of two through 64 keep the original per-target bands.

Wide-batch bands are inclusive in order and batch:

| Target | FP32 order: batch | FP64 order: batch |
| --- | --- | --- |
| RTX 4090 | 1: 65–256; 2: 65–32,768; 3–4: 65–1,024; 6: 65–512 | 1: 65–256; 2–48: 65–32,768 |
| RTX 5090 | 1: 65–32,768; 2: 65–768 and 1,536–8,192 | 1–46: 65–32,768; 47–48: 128–32,768 |
| Radeon AI PRO R9700 | 2: 65–16,384; 3: 65–512; 4: 65–16,384; 5: 65–512; 6: 65–4,096; 7: 65–512; 8: 65–16,384; 9–12: 65–256; 13–16: 65–128; 17–22: 65–32,768; 23–32: 65–512 and 16,384–32,768; 33–44: 65–16,384; 45–46: 65–512 and 16,384–32,768; 47–48: 65–128 | 2–48: 65–32,768 |

The R9700 keeps order 1 for a single matrix only, as before.

The qualification sweep timed warmed public `linalg_dispatch("eigh", ...)`
against `torch.linalg.eigh` on resident operands, alternating call order and
taking medians, over band edges and midpoints plus unbatched and small-batch
controls. Every case was checked against an FP64 reconstruction oracle.
Earlier dense sweeps covered every order 1–48 at batches 128–16,384.

| GPU | Qualified cases | Minimum vs Torch | Median vs Torch | Maximum vs Torch | Max FP32 reconstruction error | Max FP64 reconstruction error |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| RTX 4090 | 35 | 1.093× | 2.063× | 6.263× | 7.99e-8 | 4.23e-15 |
| RTX 5090 | 33 | 1.088× | 1.583× | 8.070× | 7.99e-8 | 4.07e-15 |
| Radeon AI PRO R9700 | 108 | 1.044× | 1.844× | 4.773× | 1.18e-7 | 1.49e-14 |

```bash
PYTHONPATH=. python scripts/bench_gpu_eigh.py --sweep-wide-batches --matrix symmetric --calls 5 --samples 3
```

## Batched Cholesky inverse

The native Cholesky inverse accepts batched factors up to order 64, with any
leading batch dimensions up to a total batch of 32,768 on the RTX 4090 and RTX
5090 and 16,384 on the Radeon AI PRO R9700, subject to the measured per-order
bands below. One block inverts each matrix in shared memory and writes the
symmetric Gram directly into Torch's column-major output layout. Inputs may be
contiguous or transposed matrices, 3-D padded batch strides, or 4-D contiguous
batches. `out=` accepts a separate dense or padded buffer, or the factor
itself.

Batched CUDA launches size each block to the matrix for orders through 16:
one warp for orders 1–5, two warps for 6–8, four warps for 9–11, and eight
warps for 12–16. Orders 17–32 select between `invert_diagonal_tiles` and the
warp-column `invert_small_factor<32>` kernel by target, dtype, and batch; the
R9700 keeps the warp-column path for FP64 through order 32 and switches FP32
to diagonal tiles above batch 128. Orders 33–64 use
`invert_small_factor<64>`.

A single device status scalar collects the lowest failing `(batch, pivot)` with
an atomic minimum and is copied once to a pinned host integer. A singular batch
raises the same first-failure `LinAlgError` message as Torch without one host
synchronization per matrix.

| Stage | Previous | Current |
| --- | --- | --- |
| Batched input | Torch | One native block per matrix for measured orders and batches |
| Status read | Per-factor `Tensor.item` on 2-D inputs | One pinned host copy of an encoded batch/pivot status |
| Output layout | Torch | `empty(sizes).transpose(-1, -2)` matching Torch strides |
| Singular batch | Torch | Lowest batch and pivot encoded into one scalar |

```mermaid
flowchart TD
    D[linalg_dispatch] --> S{cholesky_inverse_supported}
    S -- Outside measured bands --> T[torch.cholesky_inverse]
    S -- Eligible --> K[load_kernel on the factor GPU]
    K --> B{Order <= 32}
    B -- Yes --> A[invert_diagonal_tiles or invert_small_factor<32>]
    B -- No --> C[invert_small_factor<64>]
    A --> M[Atomic-min batch and pivot status]
    C --> M
    M --> H[Pinned host copy of status]
    H -- Zero pivot --> E[Raise LinAlgError]
    H -- Success --> O[Return inverse]
```

The measured batched bands are inclusive in order and batch:

| Target | FP32 order: batch | FP64 order: batch |
| --- | --- | --- |
| RTX 4090 | 1–3: 1–32,768; 4–5: 1–16,384; 6–8: 1–8,192; 9–47: 1–32,768; 48–64: 2–32,768 | 1: 1–8,192; 2–5: 1–4,096; 6–7: 1–2,048; 8–64: 1–32,768 |
| RTX 5090 | 1–2: 1–32,768; 3–5: 1–16,384; 6–7: 1–8,192; 8: 1–4,096; 9–64: 1–32,768 | 1: 1–16,384; 2–39: 1–32,768; 40–63: 1 or 4–32,768; 64: 1–32,768 |
| Radeon AI PRO R9700 | 25–64: 2–16,384 | 17: 1–256; 18–64: 1–16,384 |

The final warmed public-dispatch sweeps covered every order 1–64 at batch 4,
band-boundary orders at batches 64, 1,024, 8,192, and 32,768 (16,384 on the
R9700), and transposed, row-padded, and column-padded layouts at batches 16,
256, and 2,048. Both dtypes are covered by the sweep; the unit tests cover
both triangles and separate and in-place outputs. Each result was checked
against an FP64 Torch reference. A few host-contention outliers were
re-measured and replaced with their nine-sample medians.

| GPU | Qualified cases | Median vs Torch | Minimum vs Torch | Maximum vs Torch | Max FP32 error | Max FP64 error |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| RTX 4090 | 392 | 2.064× | 1.136× | 9.691× | 2.10e-7 | 4.18e-16 |
| RTX 5090 | 402 | 1.984× | 1.075× | 8.601× | 2.10e-7 | 4.18e-16 |
| Radeon AI PRO R9700 | 263 | 2.667× | 1.039× | 25.483× | 2.12e-7 | 3.79e-16 |

```bash
PYTHONPATH=. python scripts/bench_gpu_cholesky_inverse.py --batch-sweep
PYTHONPATH=. python scripts/bench_gpu_cholesky_inverse.py --batch-sweep --dtype float64
```

## Wide batched Cholesky and compact tile updates

The native Cholesky factorization now covers orders 33–2,048 for every target
and dtype on the measured unbatched envelope, and batched inputs up to order
64 with a batch ceiling of 65,536 matrices. Diagonal tiles of 24, 40, and 56
rows join the existing 16, 32, 48, and 64 row tiles, so ragged orders above 32
no longer fall back to a larger tile. Each diagonal block builds a compact
triangular `(row, col)` pair table in shared memory once; the trailing update
walks only the lower-triangle pairs instead of scanning the full square tile.

Checked calls (`torch.linalg.cholesky` and `cholesky_ex(check_errors=True)`)
now copy the status through the C++ entry point. `factor_checked` returns the
factor, status tensor, and a boolean failure flag from one pinned host copy
inside the existing device guard; `torch._linalg_check_errors` runs only when a
pivot failed. Unchecked calls keep the status on device.

The unbatched bands are inclusive in order:

| Target | FP64 lower | FP64 upper | FP32 lower | FP32 upper |
| --- | --- | --- | --- | --- |
| RTX 4090 (`sm_89`) | 33–2,048 | 33–2,048 | 33–55 | 33–2,048, skipping multiples of 8 in 72–512 |
| RTX 5090 (`sm_120`) | 33–2,048 | 33–2,048 | 33–43, 65–87 | 33–2,048 |
| Radeon AI PRO R9700 (`gfx1201`) | 33–2,048 | 33–2,048 | 33–64, 257–2,048 | 33–64, 257–2,048 |

Batched orders 1–32 are accepted for every target and dtype up to batch 65,536.
Orders 33–64 use the measured bands below; FP32 drops the smallest batches at
the upper orders on Ada and Blackwell.

| Target | FP32 orders 33–64 | FP64 orders 33–64 |
| --- | --- | --- |
| RTX 4090 | 33–55: batch 1–65,536; 56–64: batch 2–65,536 | batch 1–65,536 |
| RTX 5090 | 33–46: batch 1–65,536; 47–64: batch 2–65,536 | batch 1–65,536 |
| Radeon AI PRO R9700 | batch 1–65,536 | batch 1–65,536 |

The final warmed public-dispatch sweeps walked every band edge and midpoint for
orders 1–2,048, plus all batched orders 1–64 at batches 1 through 65,536,
transposed and column-major unbatched layouts, and both dtypes. Each case was
checked against an FP64 Torch reference; ratios below 1.05× were re-measured.

| GPU | Unbatched cases | Unbatched min / median | Batched cases | Batched min / median | Max FP32 error | Max FP64 error |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| RTX 4090 | 978 | 1.003× / 1.678× | 1,260 | 1.077× / 2.026× | 4.06e-7 | 1.92e-15 |
| RTX 5090 | 1,038 | 1.034× / 1.490× | 1,252 | 1.060× / 1.939× | 3.96e-7 | 1.90e-15 |
| Radeon AI PRO R9700 | 920 | 1.093× / 1.651× | 1,272 | 1.132× / 2.658× | 4.02e-7 | 1.17e-15 |

```bash
PYTHONPATH=. python scripts/benchmark_gpu_cholesky.py --sweep
PYTHONPATH=. python scripts/benchmark_gpu_cholesky.py --batch-sweep
```

## Bounded Cholesky inverse and Jacobi SVD scratch

The blocked Cholesky inverse no longer allocates a separate right-product
buffer for its merge levels. Each pair's right product is staged in the
still-unused upper triangle of the inverse working matrix; the paired left
product reads that slot and writes the lower-left block, and the final
symmetric Gram launch overwrites the whole output. A partial trailing pair
shifts its staging rectangle left to `n - half` so the rectangle remains
inside the matrix.

The Jacobi SVD and pseudoinverse cap their global workspace at one resident
wave. `run_jacobi` queries `cudaOccupancyMaxActiveBlocksPerMultiprocessor`
for the selected kernel template, allocates
`min(count, resident_blocks) * workspace` doubles, and launches a persistent
grid when the batch exceeds one resident wave. Each resident block pulls the
next matrix from a one-element atomic counter and reuses its workspace slot;
batches that fit in one wave keep the original one-block-per-matrix launch.
Previously the global workspace grew as `count * workspace`: a 2048-entry
batch of 128×128 FP32 matrices allocated 539 MiB of workspace.

| Mechanism | Before | After |
| --- | --- | --- |
| Cholesky inverse merge scratch | Separate `temporary` of `n² / 4` elements at the largest level | Staged in the inverse's upper triangle and overwritten by the final Gram |
| Jacobi SVD global workspace | `count * workspace` doubles | `min(count, resident_blocks) * workspace` doubles |
| Jacobi scheduling above one wave | One block per matrix | Atomic work queue over resident blocks; each block reuses its slot |

```mermaid
flowchart LR
    subgraph OLD["Before: separate merge scratch"]
        O1["multiply_right"] --> O2["temporary allocation<br/>n² / 4 elements"]
        O2 --> O3["multiply_left"]
        O3 --> O4["symmetric Gram"]
    end
    subgraph NEW["After: inverse upper triangle is the scratch"]
        N1["multiply_right"] --> N2["inverse upper block<br/>overwritten by final Gram"]
        N2 --> N3["multiply_left"]
        N3 --> N4["symmetric Gram"]
    end
```

```mermaid
flowchart TD
    R["run_jacobi"] --> W{"Per-matrix workspace fits shared memory?"}
    W -- yes --> H["Launch count blocks<br/>shared workspace"]
    W -- no --> O["cudaOccupancyMaxActiveBlocksPerMultiprocessor"]
    O --> C["global_work = min(count, resident_blocks) x workspace"]
    C --> Q{"count > resident_blocks?"}
    Q -- no --> B["Launch count blocks<br/>counter = nullptr"]
    Q -- yes --> P["Zero one-element counter<br/>Launch resident_blocks blocks"]
    P --> L["cutlass_jacobi_svd_kernel atomic queue<br/>each block reuses its slot"]
    L --> K["jacobi_svd_system per matrix"]
    K --> S["info[system] status; continue queue"]
    K -. Nonfinite or nonconvergent .-> E["info[system] != 0; continue queue"]
    B --> K
    H --> S2["One system per block"]
    classDef failure fill:#fee2e2,stroke:#b91c1c,color:#7f1d1d
    class E failure
```

Measured on RTX 4090 and RTX 5090 (torch 2.15.0+cu132) with
`torch.cuda.max_memory_allocated` deltas and `scripts/bench_gpu_linalg_memory.py`.
The before column is the same script run at base commit `3f5200c1c`.

| Workload (FP32) | GPU | Peak before | Peak after | Change |
| --- | --- | ---: | ---: | ---: |
| `cholesky_inverse` order 4096 | RTX 4090 / RTX 5090 | 144.00 MiB | 128.00 MiB | −16.00 MiB |
| `cholesky_inverse` order 8192 | RTX 4090 / RTX 5090 | 576.00 MiB | 512.00 MiB | −64.00 MiB |
| `svd` 1024×128×128 | RTX 4090 | 394.50 MiB | 161.63 MiB | −232.87 MiB |
| `svd` 1024×128×128 | RTX 5090 | 394.50 MiB | 216.49 MiB | −178.01 MiB |
| `svd` 2048×128×128 | RTX 4090 | 787.01 MiB | 290.13 MiB | −496.88 MiB |
| `svd` 2048×128×128 | RTX 5090 | 787.01 MiB | 345.00 MiB | −442.01 MiB |
| `svd` 2048×128×64 | RTX 4090 | 232.51 MiB | 105.01 MiB | −127.50 MiB |
| `svd` 2048×128×64 | RTX 5090 | 232.51 MiB | 119.09 MiB | −113.42 MiB |
| `svd` 2048×96×96 | RTX 4090 | 446.26 MiB | 163.60 MiB | −282.66 MiB |
| `svd` 2048×96×96 | RTX 5090 | 446.26 MiB | 194.81 MiB | −251.45 MiB |

Interleaved A/B timing with the `scripts/bench_ab.py` alternating-round
protocol over the old and new JIT extension builds (its self-check reported a
3.0% noise floor) found no regression beyond that floor:

| Workload | GPU | Before | After | Speedup | Noise | Verdict |
| --- | --- | ---: | ---: | ---: | ---: | --- |
| `cholesky_inverse` 4096 | RTX 4090 | 1921.7 µs | 1895.1 µs | 1.01× | 3.0% | within noise |
| `cholesky_inverse` 8192 | RTX 4090 | 13245.5 µs | 13341.7 µs | 0.99× | 3.0% | within noise |
| `cholesky_inverse` 4096 | RTX 5090 | 1687.5 µs | 1688.1 µs | 1.00× | 3.0% | within noise |
| `cholesky_inverse` 8192 | RTX 5090 | 10238.3 µs | 10264.6 µs | 1.00× | 3.0% | within noise |
| `svd` 1024×128×128 | RTX 4090 | 291.6 ms | 278.9 ms | 1.05× | 3.0% | effect |
| `svd` 2048×128×128 | RTX 4090 | 575.1 ms | 547.2 ms | 1.05× | 3.0% | effect |
| `svd` 2048×128×64 | RTX 4090 | 91.9 ms | 92.4 ms | 0.99× | 3.0% | within noise |
| `svd` 2048×96×96 | RTX 4090 | 204.5 ms | 203.5 ms | 1.01× | 3.0% | within noise |
| `svd` 1024×128×128 | RTX 5090 | 299.5 ms | 301.5 ms | 0.99× | 3.0% | within noise |
| `svd` 2048×128×128 | RTX 5090 | 618.0 ms | 591.3 ms | 1.05× | 3.0% | effect |
| `svd` 2048×128×64 | RTX 5090 | 79.8 ms | 80.4 ms | 0.99× | 3.0% | within noise |
| `svd` 2048×96×96 | RTX 5090 | 249.2 ms | 165.2 ms | 1.51× | 3.0% | effect |

Output hashes matched the base kernel bit for bit on all sampled shapes,
including the persistent SVD batches. Against an independent FP64 Torch
oracle, `cholesky_inverse` normalized error was at most `2.69e-7` for FP32
orders 2048 and 4096 and `5.75e-16` for FP64 order 1025; SVD reconstruction
error was at most `4.5e-8` and orthogonality error `1.5e-7` on the first 16
matrices of each batch shape. The Radeon AI PRO R9700 and HIP builds were not
available for this run.

```bash
PYTHONPATH=. python scripts/bench_gpu_linalg_memory.py --reps 5
```

### Jacobi SVD shared-column placement

The CUDA Jacobi SVD and pseudoinverse now fill opt-in dynamic shared memory
with the work buffer first, then as many whole right-vector columns as fit.
The remaining columns and the leverage vector stay in the resident-wave global
workspace. The kernel arithmetic and accumulation order are unchanged, so
outputs remain bitwise identical to the previous placement.

| Field | State |
| --- | --- |
| Operation | Thin SVD (`U S Vh`) and Moore-Penrose pseudoinverse from one-sided Jacobi rotations |
| Regimes | Small batches from 1 matrix through the wide-batch queue; 128x128 batches use shared work columns and bounded global slots |
| Dispatch domain | `_gpu_svd.svd_supported` and `pinv_supported`; unchanged shapes, dtypes, batch floors and GPU families. Placement chooses opt-in shared memory when the kernel is CUDA; HIP keeps the previous placement |
| Layouts | Contiguous strided FP32/FP64 input; U, S and Vh outputs unchanged. Work buffer in shared memory when it fits; right-vector columns split as a shared prefix followed by a global suffix; leverage vector follows the right vectors |
| Numerics | Same FP64 work buffers, rotation order and accumulation as the base kernel; sampled outputs bitwise identical, Torch FP64 oracle parity covered by `tests/test_gpu_linalg_svd.py` |
| Determinism | Same schedule, tie order and atomic work queue; identical outputs run to run |
| Arch coverage | RTX 4090 (`sm_89`) and RTX 5090 (`sm_120`) run; Radeon AI PRO R9700 (`gfx1201`) not run on this host and keeps the previous HIP placement |
| Resources | Up to the device opt-in dynamic shared memory limit; remaining global workspace is capped at one resident wave. No scratch survives the call |
| Runtime contract | All allocations and launches use the caller's stream; no host sync added. The bounded status copy is unchanged |
| Selectability | No public switch: compare against the same source with the `run_jacobi` placement reverted, as done for the measured A/B below |

Measured on RTX 4090 and RTX 5090 with the alternating `scripts/bench_ab.py`
protocol; see
[Jacobi SVD shared-column workspace](kernel-scratch-lifecycle.md#jacobi-svd-shared-column-workspace)
for the full peak-memory and latency table and noise floors.

## In-place Cholesky inverse workspace

`invert_blocked_factor` in `cholesky_inverse.cu` no longer allocates a full
`n × n` inverse workspace for FP32/FP64 orders of 2048 and above when the
output can hold it.  The merge levels still keep the evolving inverse in the
lower triangle and stage each right product in the upper triangle, but the
working matrix is now the caller's output buffer.  The final Gram launch writes
its symmetric result into the upper triangle and an `n`-element diagonal
vector so it never overwrites the lower-triangular inverse it is still reading;
`cutlass_mirror_gram` then mirrors each 32×32 upper tile into the lower triangle
through shared memory and fills the diagonal.  Orders below 2048 keep the
separate workspace, and an aliased factor whose valid triangle is not stored
in a row-major lower layout (for example a contiguous row-major upper factor)
keeps the workspace with the direct two-sided Gram write.

| Field | State |
| --- | --- |
| Operation | Inverse of a lower or upper Cholesky factor: `(L Lᵀ)⁻¹` or `(UᵀU)⁻¹`, plus the first zero-pivot index |
| Regimes | Unbatched FP32 orders 128–8192 and FP64 orders 1–4096 within the measured bands; batched orders through 64 unchanged. In-place workspace for orders of 2048 and above; smaller blocked orders keep the separate workspace |
| Dispatch domain | `_gpu_cholesky_inverse.cholesky_inverse_supported`; blocked path `n > 64`; in-place when `n >= 2048` and either `out` does not alias the factor or the aliased factor has `row_stride == n` and `col_stride == 1`; other aliased layouts and orders below 2048 allocate the workspace; Torch outside the envelope |
| Layouts | Dense factor and output, row-major or transposed-contiguous; blocked path is unbatched; batched orders through 64 keep dense per-matrix storage. The output buffer is read as row-major and the result is symmetric, so a transposed output view observes the same values |
| Numerics | Same FP32/FP64 FMA accumulation order, merge order and Gram reduction as the base kernel; output is bitwise identical to the fallback path and base for the sampled orders; pivot status unchanged |
| Determinism | Fixed tile and merge order; no change; pivot status is unchanged |
| Arch coverage | RTX 4090 (`sm_89`) and RTX 5090 (`sm_120`) run; Radeon AI PRO R9700 (`gfx1201`) not run on this host |
| Resources | Removes the `n²` inverse workspace for eligible orders; remaining scratch is an `n`-element diagonal vector (`32 KiB` at FP32 order 8192). `cutlass_mirror_gram` uses 32×33 `T` shared memory (`4.2 KiB` FP32, `8.4 KiB` FP64) per block; no retained scratch |
| Runtime contract | All allocations and launches use the caller's stream; no new host sync. The existing pivot-status copy synchronizes, so graph capture remains unsupported as before |
| Selectability | Pass `out=` to choose allocated, preallocated or aliased output. A contiguous row-major upper factor aliased with its output forces the workspace fallback; a lower row-major alias or distinct output selects the in-place path. Compare against base commit `bc8670abd53ea266835a7cf32e932b9b6f573fdd` |

The old/new flow diagrams, peak-memory and interleaved latency tables, and
reproduction command are in
[kernel scratch lifecycle](kernel-scratch-lifecycle.md#cholesky-inverse-in-place-output-workspace).

```bash
PYTHONPATH=. python scripts/bench_gpu_linalg_memory.py --op cholesky_inverse \
  --orders 512 1024 2048 4096 8192 --out-mode prealloc --reps 5
PYTHONPATH=. python scripts/bench_gpu_linalg_memory.py --op cholesky_inverse \
  --orders 2048 4096 8192 --out-mode alias --reps 5
```

## Bounded norm fallbacks and blocked QR scratch

### Feature-axis norm fallback and CPU exceptional rows

`torch.linalg.vector_norm` on CUDA widens the entire low-precision input when
the reduced axis is not the last one.  For a `4096 x 8192` FP16 or BF16 matrix
that adds a 128 MiB FP32 plane, and 512 MiB for an FP64 result.
`linalg_dispatch("vector_norm", ...)` keeps the measured `try_gpu` envelope
first; when it returns `None`, `_gpu_vector_norm.vector_norm_fallback` handles
large feature-axis inputs without that full widening:

| Input | Before | After |
| --- | --- | --- |
| Large low-precision feature-axis, `dtype=None` or `float32` (any valid order) | Torch widens the full input to FP32 | Native `feature_norm` reads FP16/BF16 directly and writes one FP32 value per column; `dtype=None` casts back to the input dtype |
| Large low-precision, `dtype=torch.float64` | Torch widens the full input to FP64 | Native `feature_norm` accumulates in FP64 (rows above 8192 split into partials); base 1 Mi-element column tiles only when the native kernel is unavailable |
| Small inputs, explicit `out`, autograd, autocast, compiled or functorch calls | Torch | Torch (unchanged) |

The fallback starts at 8 MiB of FP32-equivalent input and keeps the full FP64
cast bounded through native FP64 accumulation or the 1 Mi-element column-tile
fallback.  It leaves `vector_norm_supported` and the measured speed envelope
unchanged.
The same native path covers non-L2 feature-axis orders (`0`, `1`, `3`, `±inf`
and finite `p`) for `dtype=None` or `float32`: on `4096x8192` it removes the
96–128 MiB FP32 widening for about 0.03 ms of extra latency, the same
memory-first trade-off as the L2 fallback.  See
[native LU and vector-norm scratch](kernel-scratch-lifecycle.md#native-lu-and-vector-norm-scratch).

```mermaid
flowchart LR
    subgraph OLD["Before: Torch feature-axis norm"]
        A["linalg_dispatch vector_norm"] --> B["Torch vector_norm"]
        B --> C["Widen whole input<br/>FP32 128 MiB at 4096x8192<br/>FP64 512 MiB"]
        C --> D["Reduce widened plane"]
        D --> E["Column norms"]
    end
```

```mermaid
flowchart LR
    subgraph NEW["After: bounded feature-axis fallback"]
        A["linalg_dispatch vector_norm"] --> B{"try_gpu result?"}
        B -- yes --> C["Native envelope kernel"]
        B -- no --> D["vector_norm_fallback"]
        D --> E{"Large feature-axis<br/>low-precision (any order)?"}
        E -- yes --> F["feature_norm reads FP16/BF16<br/>writes one FP32 value per column"]
        E -- no --> G{"dtype=float64 and large?"}
        G -- yes --> H["Native FP64 feature_norm<br/>or 1 Mi-element column tiles if unavailable"]
        G -- no --> I["Original Torch call"]
        D -. Unsupported layout or call contract .-> I
    end
```

On CPU, `range_safe_vector_norm_rows` computes native FP32 row norms and
recomputes only out-of-range rows in FP64.  It previously copied every
exceptional row at once; it now chunks them at
`_CPU_EXCEPTIONAL_ROW_ELEMENTS` (1 Mi-element), keeping the same per-row FP64
reduction.

| Scratch | Before | After |
| --- | --- | --- |
| CPU exceptional rows | One `index_select` copy of all flagged rows | Bounded 1 Mi-element chunks |
| CUDA feature-axis widening (any order) | Full FP32 or FP64 input plane | Native direct read or tiled Torch calls |

Measured on RTX 4090 and RTX 5090 (torch 2.15.0+cu132); peak is the
`torch.cuda.max_memory_allocated` delta for one call and latency is the median
of ten calls.  CPU values use one thread and an all-exceptional `2**-70`
input.

| Workload | Before | After | Change |
| --- | ---: | ---: | ---: |
| RTX 4090, `vector_norm` 4096x8192 BF16 `dim=0`, `dtype=None` | 96.02 MiB / 0.028 ms | 0.05 MiB / 0.056 ms | −96 MiB, +0.028 ms |
| RTX 4090, same shape, `dtype=float32` | 96.03 MiB / 0.028 ms | 0.03 MiB / 0.054 ms | −96 MiB, +0.026 ms |
| RTX 4090, same shape, `dtype=float64` | 448.06 MiB / 0.66 ms | 24.06 MiB / 0.58 ms | −424 MiB, −0.08 ms |
| RTX 5090, same shape, `dtype=None` | 128.02 MiB / 0.021 ms | 0.05 MiB / 0.047 ms | −128 MiB, +0.026 ms |
| RTX 5090, same shape, `dtype=float32` | 128.03 MiB / 0.021 ms | 0.03 MiB / 0.045 ms | −128 MiB, +0.024 ms |
| RTX 5090, same shape, `dtype=float64` | 512.06 MiB / 0.39 ms | 24.06 MiB / 0.66 ms | −488 MiB, +0.27 ms |
| CPU 4096x8192 all-exceptional, BF16 | 64.09 MiB / 153.54 ms | 4.06 MiB / 62.28 ms | −60 MiB, −91 ms |
| CPU 4096x8192 all-exceptional, FP32 | 128.09 MiB / 153.95 ms | 8.06 MiB / 23.63 ms | −120 MiB, −130 ms |

The fallback is memory-first: on the RTX 4090 shape above it takes about
0.028 ms longer than Torch's widened path while removing a 96–512 MiB plane.
Regression tests assert the CUDA peak, the tiled FP64 output, the CPU chunk
peak, and unchanged Torch semantics for `out`, autograd and other axes in
[`tests/test_gpu_vector_norm.py`](../tests/test_gpu_vector_norm.py).

```bash
PYTHONPATH=. python scripts/bench_torch_linalg_scratch.py cpu_range
PYTHONPATH=. python scripts/bench_torch_linalg_scratch.py cuda_vnorm
```

#### General vector-norm fallback and FP64 output

The vector-norm fallback extends bounded memory to FP64-output cells measured
at least as fast as the base commit and to low-precision feature-axis cells of
every order, where the native kernel trades a small fixed latency increase for
removing a full-plane widening.  The measured `try_gpu` envelope and
`vector_norm_supported` predicate are unchanged.

- Feature axis (2D `dim=0`/`-2`): the existing FP16/BF16 L2 path for
  `dtype=None` or `float32` now covers every valid order, routing large
  low-precision inputs to the native `feature_norm` kernel.  For
  `dtype=torch.float64`, FP16/BF16/FP32 inputs use the native `feature_norm`
  kernel for every order (`0`, `1`, `2`, `±inf`, finite `p`), accumulating in
  FP64 and splitting rows above 8192 into a bounded partial buffer.  If the
  native kernel is unavailable on a low-precision input, the base 1 Mi-element
  column tile remains; FP32 or FP64 inputs and N-D feature axes fall back to
  Torch.
- Last axis (last dimension of a contiguous operand, at least 3×4 Mi elements):
  `ord=2`/`+inf` use the native FP64 accumulator when aligned, otherwise row
  tiles at 4 Mi elements; `ord=0`, `1`, `-inf` row-tile at 4 Mi elements.  Other
  orders, including `3`, `4`, negative orders and generic `p`, stay on Torch.
- Global (`dim=None`, including 1D and N-D contiguous inputs, at least 3×4 Mi
  elements): `ord=2`/`+inf` use the native FP64 kernel; `ord=0`, `1`, `3` chunk
  the accumulation at 4 Mi elements.  `ord=0` reduces each chunk in INT32
  (20 MiB peak instead of 36 MiB); `ord=1` and `3` release each FP64 plane
  before allocating the next (32 MiB instead of 64 MiB).  Negative orders,
  `-inf`, `4` and generic `p` stay on Torch, as do non-contiguous global
  reductions.
- Small inputs, middle axes, `out`, autograd, autocast, compiled calls and
  functorch transforms keep Torch's path.  A cheap shape rejection keeps those
  Torch-only cells at base latency.

```mermaid
flowchart TD
    subgraph NEW["Narrowed bounded vector-norm fallback"]
        A["linalg_dispatch vector_norm"] --> B{"try_gpu matched?"}
        B -- yes --> C["Measured native envelope"]
        B -- no --> D["vector_norm_fallback"]
        D --> E{"dtype float64?"}
        E -- no --> F{"2D low-precision, any valid order?"}
        F -- yes --> G["Native feature_norm FP32 accumulator"]
        F -- no --> T["Torch vector_norm"]
        E -- yes --> H{"input dtype and axis"}
        H -- "FP16/BF16/FP32, 2D feature axis" --> I["Native FP64 feature_norm<br/>all orders; base column tiles if native unavailable"]
        H -- "last axis, ord 2 or +inf" --> J["Native FP64 vector_norm<br/>row tiles if alignment fails"]
        H -- "last axis ord 0/1/-inf, global ord 0/1/3" --> K["4 Mi-element row tiles; global chunks release each plane"]
        H -- "other orders, FP64 input, N-D feature, middle axis, small" --> T
        I -- "FP32 input" --> T
    end
    classDef fallback fill:#fde2e2,stroke:#b91c1c,color:#7f1d1d
    class T fallback
```

| Field | State |
| --- | --- |
| Operation | Vector p-norm reduction over a 2D feature axis, last axis, or all elements; no fused prologue or epilogue |
| Regimes | Quantization-time linear algebra reductions; small matrix regime `512x4096` (2 Mi elements) and large `4096x8192` / `8192x16384` (32–128 Mi elements). Not a token decode/prefill GEMM kernel |
| Dispatch domain | `linalg_dispatch` calls `try_gpu` first; when it returns `None`, the generalized fallback applies only on CUDA with an FP16/BF16 input (or any input for the FP64-output path), no `out`/kwargs/autograd/autocast/compile/functorch, and at least 8 MiB of FP32-equivalent input for the feature axis or `3 × 4 Mi` elements for last/global reductions. For low-precision feature-axis inputs with `dtype=None` or `torch.float32`, every valid order (`0`, `1`, `2`, `±inf`, finite `p`) uses the native kernel; `dtype=torch.float64` accepts FP16/BF16/FP32 inputs. Feature-axis native requires a supported device (`sm_89`, `sm_120`, `gfx1201`); last/global native requires a contiguous operand, `numel <= INT32_MAX`, width and storage offset multiples of 4, and 16-byte aligned base pointer. Last-axis row tiles apply to ord 0, 1, -inf and as the alignment fallback for ord 2/+inf; global chunks apply only to ord 0, 1, 3. Other orders, FP32/FP64 feature inputs, N-D feature axes, middle axes, non-contiguous globals, and small inputs stay on Torch |
| Layouts | Feature-axis accepts 2D row-major matrices with unit column stride and `stride(0) >= width`, including padded columns; last-axis/global tiled and native paths require contiguous layout. Outputs match Torch shapes for `keepdim`; no persistent cache |
| Numerics | FP32 accumulator for low-precision FP32/in-dtype feature outputs and FP64 accumulator for FP64 outputs; orders as listed above; NaN, ±inf, signed zero and special values follow Torch semantics. Independent FP64 Torch oracles gate feature-axis outputs at `rtol <= 1e-10` (FP64 output) and `1e-5` (FP32 output); last/global tiled and chunked outputs match at `1e-10` (FP64). Global `ord=0` counting is exact integer arithmetic and `ord=1` chunk sums are bitwise unchanged |
| Determinism | Fixed block, tile and chunk order; no atomics; repeated runs produce bitwise-identical output |
| Arch coverage | RTX 4090 (`sm_89`) and RTX 5090 (`sm_120`) run; Radeon AI PRO R9700 (`gfx1201`) is declared but not run on this host |
| Resources | `feature_norm` direct path uses `32 x 8` shared accumulators (`1 KiB` FP32 or `2 KiB` FP64) and no global scratch; rows above 8192 allocate `ceil(rows / 256) * columns` partials (about 1/256 of the input elements). Native last/global `vector_norm` allocates at most 1024 FP64 partials (`8 KiB`). Last-axis row tiles and global chunks use 4 Mi-element tiles: measured peaks are `32.03 MiB` for last-axis tiles and `20 MiB` (`ord=0`) or `32 MiB` (`ord=1`/`3`) for global chunks (vs `256–1024 MiB` full-plane Torch). The base feature column tile remains at 1 Mi elements (`< 40 MiB` peak) |
| Runtime contract | All kernels and fallback tiles launch on the caller's stream; no host synchronization or data-dependent host branch; existing measured fast-path CUDA graph replay is unchanged; fallback multi-launch tiling is not newly claimed for graph capture |
| Selectability | No environment switch. Shape, order, dtype and layout arguments select native, tiled, chunked or Torch. The benchmark script's `--legacy-feature-module` loads the base JIT extension to reproduce the prior native L2 path for A/B. Cells that measured slower than Torch and do not bound a large transient plane (FP32/FP64-input feature reductions, last-axis ord 3/4, global negative orders and generic p) stay on Torch |

Measured on RTX 4090 and RTX 5090 with torch 2.15.0+cu132; every FP64-output
cell is faster than the base commit or within the 3–6% interleaved A/B noise
floor, while low-precision feature-axis non-L2 cells trade 22–33 µs for
removing a 96–128 MiB FP32 plane.  Representative cells (full table in
[kernel scratch lifecycle](kernel-scratch-lifecycle.md#general-vector-norm-fallbacks-and-fp64-output)):

| Workload | RTX 4090 before → after | RTX 5090 before → after |
| --- | ---: | ---: |
| 4096x8192 FP16 feature ord2 `dtype=float64` | 24.06 MiB / 542.9 µs → 0.06 MiB / 125.1 µs | 24.06 MiB / 546.6 µs → 0.06 MiB / 106.5 µs |
| 4096x8192 FP32 feature ord2 `dtype=float64` | 448.06 MiB / 729.0 µs → 0.06 MiB / 454.4 µs | 512.06 MiB / 432.9 µs → 0.06 MiB / 147.4 µs |
| 4096x8192 FP16 feature ord1 `dtype=float32` | 96.03 MiB / 36.6 µs → 0.03 MiB / 58.0 µs | 128.03 MiB / 29.9 µs → 0.03 MiB / 51.5 µs |
| 4096x8192 FP16 last-axis ord2 `dtype=float64` | 256.03 MiB / 662.5 µs → 0.03 MiB / 131.5 µs | 256.03 MiB / 383.6 µs → 0.03 MiB / 101.1 µs |
| 4096x8192 FP16 last-axis ord1 `dtype=float64` | 256.03 MiB / 662.5 µs → 32.03 MiB / 280.9 µs | 256.03 MiB / 384.0 µs → 32.03 MiB / 213.7 µs |
| 4096x4096 FP16 global ord2 `dtype=float64` | 128.00 MiB / 339.2 µs → 0.01 MiB / 74.3 µs | 128.00 MiB / 182.7 µs → 0.01 MiB / 64.8 µs |
| 4096x4096 FP16 global ord0 `dtype=float64` | 128.00 MiB / 340.8 µs → 20.00 MiB / 125.6 µs | 128.00 MiB / 184.9 µs → 20.00 MiB / 131.1 µs |
| 4096x4096 FP16 global ord1 `dtype=float64` | 128.00 MiB / 338.7 µs → 32.00 MiB / 224.4 µs | 128.00 MiB / 180.3 µs → 32.00 MiB / 186.1 µs |
| 4096x4096 FP16 global ord3 `dtype=float64` | 128.00 MiB / 2624.5 µs → 32.00 MiB / 299.8 µs | 128.00 MiB / 1899.1 µs → 32.00 MiB / 239.6 µs |
| 8192x16384 FP16 global ord2 `dtype=float64` | 1024.01 MiB / 2582.6 µs → 0.01 MiB / 483.1 µs | 1024.01 MiB / 1605.2 µs → 0.01 MiB / 398.7 µs |

Regression tests in
[`tests/test_gpu_vector_norm_memory.py`](../tests/test_gpu_vector_norm_memory.py)
assert bounded peaks and FP64 Torch oracles for every native feature order,
split rows at 8193, special values, padded columns and keepdim, forced column
tiles, native/tiled last-axis and native/chunked global FP64 output, non-vector
widths, mixed magnitudes, and contract cases that keep regressed cells on
Torch.  The existing
[`tests/test_gpu_vector_norm.py`](../tests/test_gpu_vector_norm.py) envelope
suite is unchanged.

```bash
PYTHONPATH=. python scripts/bench_torch_linalg_scratch.py cuda_vnorm_memory \
  --legacy-feature-module /path/to/base-vector_norm.so
PYTHONPATH=. python scripts/bench_torch_linalg_scratch.py cuda_vnorm_ab \
  --legacy-feature-module /path/to/base-vector_norm.so
PYTHONPATH=. python -m pytest tests/test_gpu_vector_norm.py \
  tests/test_gpu_vector_norm_memory.py -q
```

#### Non-contiguous and explicit-dtype vector-norm fallbacks

The bounded fallback also covers explicit low-precision output dtypes equal to
the input dtype and non-contiguous 2-D inputs.  `_requested_dtype` validates
the requested output dtype; the feature-axis native path accepts `dtype`
equal to the input dtype and casts its single per-column result.  Non-contiguous
2-D calls use the contiguous parent layout when one exists (`_transpose_parent`)
or fixed 4 Mi-element row/column tiles and chunks: transposed last-axis views
route through native `feature_norm` on the parent (or row tiles for FP64
output), transposed FP64 feature-axis views use native row norms for
`ord=2`/`+inf` or row chunks otherwise, low-precision transposed global FP64
reductions use native or chunked global reductions, and row-sliced views use
the bounded tiles.  Row-strided non-FP64 last-axis calls, FP32/FP64-input
feature axes, N-D/middle axes, `out`, autograd, autocast, compiled and
functorch calls remain on Torch.

```mermaid
flowchart LR
    subgraph OLD["Before: non-contiguous and explicit-dtype calls reach Torch"]
        A["linalg_dispatch vector_norm"] --> B{"try_gpu matched?"}
        B -- yes --> C["Measured native envelope"]
        B -- no --> D["vector_norm_fallback"]
        D --> E{"Existing contiguous feature or FP64 cell?"}
        E -- yes --> F["Existing native or tiled fallback"]
        E -- no --> G["Torch vector_norm"]
        G --> H["Full-plane temporary<br/>96-512 MiB at 4096x8192"]
    end
```

```mermaid
flowchart LR
    subgraph NEW["After: parent layout and bounded 4 Mi-element tiles"]
        A["linalg_dispatch vector_norm"] --> B{"try_gpu matched?"}
        B -- yes --> C["Measured native envelope"]
        B -- no --> D["vector_norm_fallback"]
        D --> E{"valid requested dtype<br/>and large enough?"}
        E -- no --> T["Torch vector_norm"]
        E -- yes --> F{"2-D feature layout?"}
        F -- yes --> G["Native feature_norm<br/>FP32 or FP64 accumulator"]
        F -- no --> H{"non-contiguous 2-D?"}
        H -- no --> I["Existing contiguous FP64 path"]
        H -- yes --> J{"dtype float64?"}
        J -- yes --> K["_noncontiguous_2d_fp64_norm<br/>parent native, 4 Mi tiles or chunks"]
        J -- no --> L{"last axis and stride(0) == 1?"}
        L -- yes --> M["_noncontiguous_2d_last_norm<br/>native on parent or tiled last axis"]
        L -- no --> T
    end
    classDef fallback fill:#fde2e2,stroke:#b91c1c,color:#7f1d1d
    class T fallback
```

Measured on RTX 4090 and RTX 5090 with torch 2.15.0+cu132; every case is
`4096x8192` elements (33.55M), peak is the
`torch.cuda.max_memory_allocated` delta for one call, and latency is the
interleaved `bench_ab.ab` median (`rounds=6`, `iters=20`, warmup 5, per-case
noise floor 3.0–4.4%).  The full 13-case table and reproduction commands are
in
[non-contiguous vector-norm fallback scratch](kernel-scratch-lifecycle.md#non-contiguous-vector-norm-fallback-scratch).

| Workload | RTX 4090 before → after | RTX 5090 before → after |
| --- | ---: | ---: |
| FP16 feature `ord=1`, explicit `dtype=float16` | 96.02 MiB / 32.3 µs → 0.05 MiB / 61.1 µs | 128.02 MiB / 27.4 µs → 0.05 MiB / 54.2 µs |
| Transposed FP16 last-axis `ord=1`, `dtype=None` | 96.01 MiB / 36.9 µs → 0.02 MiB / 69.6 µs | 128.01 MiB / 28.5 µs → 0.02 MiB / 54.2 µs |
| Transposed FP16 last-axis `ord=1`, `dtype=float64` | 448.03 MiB / 665.7 µs → 0.03 MiB / 124.5 µs | 512.03 MiB / 392.7 µs → 0.03 MiB / 120.3 µs |
| Transposed FP16 feature `ord=2`, `dtype=float64` | 256.06 MiB / 664.3 µs → 0.06 MiB / 141.5 µs | 256.06 MiB / 387.1 µs → 0.06 MiB / 108.4 µs |
| Row-sliced FP16 feature `ord=1`, `dtype=float64` | 448.06 MiB / 665.4 µs → 0.06 MiB / 125.5 µs | 512.06 MiB / 396.2 µs → 0.06 MiB / 108.0 µs |

Regression tests assert bounded peaks and compare against an independent FP64
Torch oracle in
[`tests/test_gpu_vector_norm_memory.py`](../tests/test_gpu_vector_norm_memory.py).
The benchmark harness is
[`scripts/bench_vector_norm_layout.py`](../scripts/bench_vector_norm_layout.py).

### Blocked FP64 QR panel scratch

`qr_blocked` previously retained one WY update buffer per panel, totaling
about `n² / 2` doubles.  Factorization used one panel immediately to update
the trailing columns, while Q replay read each stored panel later.  The
kernel now allocates a single `n * kPanelColumns` (8 columns) scratch panel.
Factorization overwrites it per panel; Q replay recomputes each panel's W
from the stored reflectors, `tau` and `Gram` with `cutlass_wy_kernel` before
applying it to Q.

```mermaid
flowchart LR
    subgraph OLD["Before: all panel W buffers retained"]
        A["qr_blocked"] --> B["Allocate sum width*(n-offset)<br/>about n²/2 doubles"]
        B --> C["Factor each panel and apply its W"]
        C --> D["Replay Q from stored W panels"]
    end
```

```mermaid
flowchart LR
    subgraph NEW["After: one panel scratch plus replay recomputation"]
        A["qr_blocked"] --> B["Allocate n * kPanelColumns doubles"]
        B --> C["Factor panel, write W, update trailing columns"]
        C --> D["Replay Q: cutlass_wy_kernel recomputes W<br/>from reflectors, tau and Gram"]
        D --> E["apply_panel updates Q"]
    end
```

| Scratch | Before | After |
| --- | --- | --- |
| WY update storage | One W buffer per panel, about `n²/2` doubles | One `n * kPanelColumns` buffer reused per panel |
| Q replay | Reads stored W for every panel | Recomputes W from reflectors, `tau` and `Gram` before applying |

Measured on RTX 4090 (torch 2.15.0+cu132); peak is the
`torch.cuda.max_memory_allocated` delta and latency is the median of five
calls.

| Order | Before peak / latency | After peak / latency | Change |
| ---: | ---: | ---: | ---: |
| 512 | 5.05 MiB / 3.84 ms | 4.07 MiB / 4.28 ms | −0.98 MiB, +0.44 ms |
| 1024 | 21.05 MiB / 12.14 ms | 16.13 MiB / 13.02 ms | −4.92 MiB, +0.88 ms |
| 2048 | 80.20 MiB / 45.22 ms | 64.27 MiB / 47.02 ms | −15.93 MiB, +1.80 ms |

The single-panel scratch cuts peak VRAM by about 20% at these orders and costs
about 7–11% QR latency from the extra WY launch per panel.  Reconstruction and
orthogonality tests in [`tests/test_gpu_qr.py`](../tests/test_gpu_qr.py) still
pass against Torch, and the peak allocation bound is tightened to
`2*n²*8 + 2 MiB`.

```bash
PYTHONPATH=. python scripts/bench_torch_linalg_scratch.py cuda_qr
```
