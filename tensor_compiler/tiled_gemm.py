import ctypes
from pathlib import Path
import subprocess
import time
from typing import Dict, Tuple
import torch


_GEMM_C_SOURCE = r"""
#include <stdint.h>
#include <string.h>

void naive_ijk_gemm(
    const float* restrict A,
    const float* restrict B,
    float* restrict C,
    int M, int N, int K
) {
    for (int i = 0; i < M; ++i) {
        for (int j = 0; j < N; ++j) {
            float acc = 0.0f;
            for (int k = 0; k < K; ++k) {
                acc += A[i * K + k] * B[k * N + j];
            }
            C[i * N + j] = acc;
        }
    }
}

void tiled_ikj_gemm(
    const float* restrict A,
    const float* restrict B,
    float* restrict C,
    int M, int N, int K,
    int BM, int BN, int BK
) {
    memset(C, 0, (size_t)M * (size_t)N * sizeof(float));

    for (int i0 = 0; i0 < M; i0 += BM) {
        const int i_max = (i0 + BM < M) ? (i0 + BM) : M;
        for (int k0 = 0; k0 < K; k0 += BK) {
            const int k_max = (k0 + BK < K) ? (k0 + BK) : K;
            for (int j0 = 0; j0 < N; j0 += BN) {
                const int j_max = (j0 + BN < N) ? (j0 + BN) : N;

                for (int i = i0; i < i_max; ++i) {
                    float* restrict c_row = C + i * N;
                    for (int k = k0; k < k_max; ++k) {
                        const float a_ik = A[i * K + k];
                        const float* restrict b_row = B + k * N;
                        for (int j = j0; j < j_max; ++j) {
                            c_row[j] += a_ik * b_row[j];
                        }
                    }
                }
            }
        }
    }
}
"""

_GEMM_LIB_CACHE: Dict[str, ctypes.CDLL] = {}


def _get_gemm_lib(cache_dir: str = ".jit_cache") -> ctypes.CDLL:
    if "lib" in _GEMM_LIB_CACHE:
        return _GEMM_LIB_CACHE["lib"]

    cdir = Path(cache_dir)
    cdir.mkdir(parents=True, exist_ok=True)
    c_path = cdir / "tiled_gemm_kernels.c"
    so_path = cdir / "tiled_gemm_kernels.so"

    if not so_path.exists():
        c_path.write_text(_GEMM_C_SOURCE, encoding="utf-8")
        subprocess.run(
            ["cc", "-O3", "-shared", "-fPIC", str(c_path), "-o", str(so_path)],
            check=True,
        )

    lib = ctypes.CDLL(str(so_path))
    lib.naive_ijk_gemm.argtypes = [
        ctypes.c_void_p,
        ctypes.c_void_p,
        ctypes.c_void_p,
        ctypes.c_int,
        ctypes.c_int,
        ctypes.c_int,
    ]
    lib.naive_ijk_gemm.restype = None

    lib.tiled_ikj_gemm.argtypes = [
        ctypes.c_void_p,
        ctypes.c_void_p,
        ctypes.c_void_p,
        ctypes.c_int,
        ctypes.c_int,
        ctypes.c_int,
        ctypes.c_int,
        ctypes.c_int,
        ctypes.c_int,
    ]
    lib.tiled_ikj_gemm.restype = None

    _GEMM_LIB_CACHE["lib"] = lib
    return lib


def c_naive_matmul(a: torch.Tensor, b: torch.Tensor) -> torch.Tensor:
    if a.ndim != 2 or b.ndim != 2 or a.shape[1] != b.shape[0]:
        raise ValueError(f"Incompatible 2D matmul shapes {tuple(a.shape)} and {tuple(b.shape)}")
    m, k = a.shape
    _, n = b.shape
    a_c = a.contiguous()
    b_c = b.contiguous()
    out = torch.empty((m, n), dtype=torch.float32)

    lib = _get_gemm_lib()
    lib.naive_ijk_gemm(
        ctypes.c_void_p(a_c.data_ptr()),
        ctypes.c_void_p(b_c.data_ptr()),
        ctypes.c_void_p(out.data_ptr()),
        m,
        n,
        k,
    )
    return out


def c_tiled_matmul(
    a: torch.Tensor,
    b: torch.Tensor,
    tiles: Tuple[int, int, int] = (64, 64, 64),
) -> torch.Tensor:
    if a.ndim != 2 or b.ndim != 2 or a.shape[1] != b.shape[0]:
        raise ValueError(f"Incompatible 2D matmul shapes {tuple(a.shape)} and {tuple(b.shape)}")
    m, k = a.shape
    _, n = b.shape
    bm, bn, bk = tiles
    a_c = a.contiguous()
    b_c = b.contiguous()
    out = torch.empty((m, n), dtype=torch.float32)

    lib = _get_gemm_lib()
    lib.tiled_ikj_gemm(
        ctypes.c_void_p(a_c.data_ptr()),
        ctypes.c_void_p(b_c.data_ptr()),
        ctypes.c_void_p(out.data_ptr()),
        m,
        n,
        k,
        bm,
        bn,
        bk,
    )
    return out


def benchmark_tiled_vs_naive_gemm(size: int = 384) -> dict:
    torch.manual_seed(175)
    a = torch.randn(size, size)
    b = torch.randn(size, size)

    # Warmup JIT load
    _ = c_tiled_matmul(a[:32, :32], b[:32, :32])

    t0 = time.perf_counter()
    out_naive = c_naive_matmul(a, b)
    naive_ms = (time.perf_counter() - t0) * 1000.0

    t1 = time.perf_counter()
    out_tiled = c_tiled_matmul(a, b, tiles=(64, 64, 64))
    tiled_ms = (time.perf_counter() - t1) * 1000.0

    flops = 2.0 * (size**3)
    return {
        "size": size,
        "naive_ms": naive_ms,
        "tiled_ms": tiled_ms,
        "speedup": naive_ms / max(1e-6, tiled_ms),
        "tiled_gflops": (flops / (tiled_ms / 1000.0)) / 1e9,
        "max_err": float((out_tiled - out_naive).abs().max().item()),
    }
