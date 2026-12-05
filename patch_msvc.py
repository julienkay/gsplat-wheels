"""Patch the gsplat CUDA sources so that they compile with MSVC on Windows.

Run it in the root of the gsplat source. Each patch fails when its pattern is not found,
so a new gsplat commit cannot pass with a patch that does nothing.

1. MSVC has no __builtin_ctz and __builtin_clzll. Use constexpr functions that work on host and device.
2. With MSVC, std::isfinite is a host-only template. Device code uses cuda::std::isfinite.
3. With MSVC, std::array<T, 0>::operator[] is not usable in device code. Use cuda::std::array.
"""

import pathlib
import re
import sys

CUDA = pathlib.Path("gsplat/cuda")

BITS = """#pragma once
// Bit functions for host and device. MSVC has no __builtin_ctz and __builtin_clzll.
#include <cstdint>

__host__ __device__ constexpr int gsplat_ctz(uint32_t x)
{
    int n = 0;
    while(n < 32 && !(x & (1u << n)))
        ++n;
    return n;
}

__host__ __device__ constexpr int gsplat_clzll(uint64_t x)
{
    int n = 0;
    while(n < 64 && !(x & (1ull << (63 - n))))
        ++n;
    return n;
}
"""


def patch(path: pathlib.Path, old: str, new: str, count: int = 0) -> None:
    text = path.read_text(encoding="utf-8")
    if old not in text:
        sys.exit(f"Patch failed: {old!r} is not in {path}.")
    path.write_text(text.replace(old, new) if count == 0 else text.replace(old, new, count), encoding="utf-8")


(CUDA / "include" / "GsplatBits.cuh").write_text(BITS, encoding="utf-8")
builtin = re.compile(r"__builtin_(ctz|clzll)\(")
files = [p for p in CUDA.rglob("*") if p.suffix in {".cu", ".cuh", ".h", ".cpp"} and builtin.search(p.read_text(encoding="utf-8"))]
if not files:
    sys.exit("Patch failed: no file uses __builtin_ctz or __builtin_clzll.")
for path in files:
    text = builtin.sub(r"gsplat_\1(", path.read_text(encoding="utf-8"))
    path.write_text('#include "GsplatBits.cuh"\n' + text, encoding="utf-8")
    print(f"Patched bit functions in {path}")

cameras = CUDA / "include" / "Cameras.cuh"
patch(cameras, "#include <cuda_runtime.h>", "#include <cuda_runtime.h>\n#include <cuda/std/cmath>", 1)
patch(cameras, "std::isfinite(", "cuda::std::isfinite(")

sh = CUDA / "csrc" / "SphericalHarmonicsL1PlusCUDA.cu"
patch(sh, "#include <array>", "#include <array>\n#include <cuda/std/array>", 1)
patch(sh, "std::array<opmath_t, MAX_K> acc{};", "cuda::std::array<opmath_t, MAX_K> acc{};")

left = [str(p) for p in CUDA.rglob("*") if p.suffix in {".cu", ".cuh"} and re.search(r"(?<!cuda::)std::isfinite\(", p.read_text(encoding="utf-8"))]
if left:
    sys.exit(f"Patch failed: these files still use std::isfinite: {left}")
