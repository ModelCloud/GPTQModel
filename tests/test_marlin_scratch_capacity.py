# SPDX-License-Identifier: Apache-2.0
"""Execute the real shared C++ sizing helper without a CUDA device."""
import shutil
import subprocess
from pathlib import Path

import pytest
import torch


def test_shared_cpp_capacity_and_overflow(tmp_path):
    compiler = shutil.which("g++")
    if compiler is None:
        pytest.skip("C++ compiler required for shared Marlin sizing check")
    root = Path(__file__).resolve().parents[1]
    torch_root = Path(torch.__file__).resolve().parent
    source = tmp_path / "capacity.cpp"
    binary = tmp_path / "capacity"
    source.write_text(r'''
#include "marlin_scratch.cuh"
#include <cassert>
#include <limits>

int main() {
  const int64_t rows[] = {0,1,8,16,17,32,64,128,512,1024,1025,2048,2049,4096,8192};
  const int64_t expected[] = {0,270336,270336,270336,1081344,1081344,2162688,2162688,2162688,2162688,2162688,2162688,2162688,2162688,2162688};
  for (int i=0; i<15; ++i) {
    const auto both = marlin::marlin_scratch_sizes_checked(rows[i],28672,4096,132,256,true,true);
    assert(std::get<0>(both)==expected[i]);
    assert(std::get<1>(both)==std::min<int64_t>(rows[i],2048)*28672);
    const auto off = marlin::marlin_scratch_sizes_checked(rows[i],28672,4096,132,256,false,false);
    assert(std::get<0>(off)==0 && std::get<1>(off)==0);
  }
  // M <= 16 caps the reduction tile at thread_n=128; wider caller limits
  // and M > 16 keep the requested thread_n.
  const auto narrow = marlin::marlin_scratch_sizes_checked(16,28672,4096,132,64,true,false);
  assert(std::get<0>(narrow)==132*16*64);
  const auto wide_m = marlin::marlin_scratch_sizes_checked(17,28672,4096,132,256,true,false);
  assert(std::get<0>(wide_m)==132*32*256);
  const auto padded = marlin::marlin_scratch_sizes_checked(17,320,4096,132,256,true,true);
  assert(std::get<1>(padded)==5440);
  const auto wide = marlin::marlin_scratch_sizes_checked(100000,100000,4096,132,256,true,true);
  assert(std::get<1>(wide)==2048LL*100000LL);
  // N > 4096 halves the permutation launch cap to 1024 rows; N = 4096 keeps 2048.
  const auto wide_n = marlin::marlin_scratch_sizes_checked(8192,4096,4160,132,256,true,true);
  assert(std::get<1>(wide_n)==1024LL*4096LL);
  const auto boundary_n = marlin::marlin_scratch_sizes_checked(8192,4096,4096,132,256,true,true);
  assert(std::get<1>(boundary_n)==2048LL*4096LL);
  // Widths divisible only by 64 (or 128) cannot launch a 256-wide tile.
  const auto narrow_n16 = marlin::marlin_scratch_sizes_checked(16,28672,320,132,256,true,false);
  assert(std::get<0>(narrow_n16)==132*16*64);
  const auto narrow_n17 = marlin::marlin_scratch_sizes_checked(17,28672,320,132,256,true,false);
  assert(std::get<0>(narrow_n17)==132*32*64);
  const auto n128_m17 = marlin::marlin_scratch_sizes_checked(17,28672,128,132,256,true,false);
  assert(std::get<0>(n128_m17)==132*32*128);
  const auto n512_m17 = marlin::marlin_scratch_sizes_checked(17,28672,512,132,256,true,false);
  assert(std::get<0>(n512_m17)==132*32*256);
  assert(marlin::checked_scratch_mul(std::get<1>(wide),2,"bytes")==409600000LL);
  bool negative=false, negative_n=false, overflow=false, bytes=false;
  try { marlin::marlin_scratch_sizes_checked(-1,320,4096,132,256,true,true); }
  catch(const c10::Error&) { negative=true; }
  try { marlin::marlin_scratch_sizes_checked(2,320,-1,132,256,true,true); }
  catch(const c10::Error&) { negative_n=true; }
  try { marlin::marlin_scratch_sizes_checked(2,std::numeric_limits<int64_t>::max(),4096,132,256,false,true); }
  catch(const c10::Error&) { overflow=true; }
  try { marlin::checked_scratch_mul(std::numeric_limits<int64_t>::max(),4,"bytes"); }
  catch(const c10::Error&) { bytes=true; }
  assert(negative && negative_n && overflow && bytes);
}
''')
    command = [compiler, "-std=c++17", "-O0",
               f"-D_GLIBCXX_USE_CXX11_ABI={int(torch._C._GLIBCXX_USE_CXX11_ABI)}",
               "-I" + str(root / "gptqmodel_ext/marlin"),
               "-I" + str(torch_root / "include"), str(source),
               "-L" + str(torch_root / "lib"), "-Wl,-rpath," + str(torch_root / "lib"),
               "-lc10", "-o", str(binary)]
    compiled = subprocess.run(command, capture_output=True, text=True)
    assert compiled.returncode == 0, compiled.stderr
    executed = subprocess.run([str(binary)], capture_output=True, text=True)
    assert executed.returncode == 0, executed.stderr
