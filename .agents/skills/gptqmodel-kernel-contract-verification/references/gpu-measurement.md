<!-- SPDX-FileCopyrightText: 2026 ModelCloud.ai
SPDX-License-Identifier: Apache-2.0 -->

# GPU timing on idle and shared devices

## 4. Measuring on an idle GPU vs a shared GPU

Find out which case you are in before every timing round, not once per
session, and record the case in the PR.

- List the compute processes on the device
  (`nvidia-smi --query-compute-apps=pid,used_memory --format=csv -i <dev>`, or
  `rocm-smi --showpids` on AMD). If a process is not yours, the GPU is shared.
- Run a fixed **sentinel**: a kernel whose time you know on a quiet GPU, such as
  a fixed-size copy or memset. If it is more than about 5% off its quiet value,
  the GPU is busy right now, whatever the process list says.

### Idle GPU (exclusive)

Here the noise comes from clocks, warm-up and caches, not from other work.

- Warm up (JIT builds, Triton autotune, module load, allocator, first touch)
  before timing. `bench_ab.py` warms the GPU, but kernel compilation and
  autotuning are your responsibility.
- Interleave the arms (`bench_ab.py` does this) so that clock and thermal
  drift affect both equally. For kernel-level claims, Nsight Compute with
  `--clock-control base` gives clock-stable durations. Do not change application
  clocks or driver settings unless the machine owner allows it.
- State whether L2 is cold or warm. For a cold L2, flush between launches and
  exclude the flush from kernel time.
- For decode shapes, which are often launch-bound, also time CUDA-graph replay
  when the kernel declares `KERNEL_FEATURE.GRAPH_CAPTURE`, because that is how
  decode loops run it. Pin the host thread so CPU contention does not leak in.
- A difference smaller than the measured noise floor is not a result.

### Shared GPU (other users or jobs on the same device)

Other contexts time-slice the SMs, pollute L2 and take memory bandwidth.
Absolute numbers cannot be trusted, and occupancy measurements describe the
mix of work, not your kernel.

- **Serialize through a lock.** Everyone who uses the device for anything
  (benchmarks, tests, quantization) takes the same lock, for example
  `flock /path/to/gpu.lock <cmd>`, and keeps each locked run short.
- If you cannot get the GPU to yourself, **measure ratios, not absolutes**: run
  both arms interleaved in the same process, take many short rounds, report only
  the A/B ratio, and discard rounds in which the sentinel moved.
- Prefer **profiler-serialized kernel metrics** for kernel-level claims: Nsight
  Compute replays a kernel in isolation, so its duration, achieved occupancy and
  DRAM throughput depend much less on other jobs than event timing does.
- Do not run your own GPU tests or builds while you are timing; they compete
  for the device too.
- **Do not publish** absolute or end-to-end numbers taken on a shared GPU. Mark
  them provisional and re-time on a quiet, locked GPU with a clean sentinel
  before posting them or changing AUTO selection.
- Never kill another user's process to get a quiet GPU. Wait, or ask the owner.
