"""Triton correctness lab: vector add, row softmax, FP16->FP32 GEMM.

Run on a supported CUDA GPU: python labs/gpu_dsl/triton_ops.py
Optional: --inspect prints generated PTX evidence; --bench times one hot GEMM.
"""
import argparse

import torch
import triton
import triton.language as tl


@triton.jit
def _add(X, Y, Z, N, sx, sy, B: tl.constexpr):
    idx = tl.program_id(0) * B + tl.arange(0, B)
    keep = idx < N
    x = tl.load(X + idx * sx, mask=keep, other=0.0)
    y = tl.load(Y + idx * sy, mask=keep, other=0.0)
    tl.store(Z + idx, x + y, mask=keep)


@triton.jit
def _softmax(X, Z, N, srow, scol, B: tl.constexpr):
    row = tl.program_id(0)
    col = tl.arange(0, B)
    x = tl.load(X + row * srow + col * scol, mask=col < N, other=-float("inf"))
    weights = tl.exp(x - tl.max(x, axis=0))
    prob = weights / tl.sum(weights, axis=0)
    tl.store(Z + row * N + col, prob, mask=col < N)


@triton.jit
def _gemm(A, B, C, M, N, K, sam, sak, sbk, sbn,
          BM: tl.constexpr, BN: tl.constexpr, BK: tl.constexpr):
    m = tl.program_id(0) * BM + tl.arange(0, BM)
    n = tl.program_id(1) * BN + tl.arange(0, BN)
    k_local = tl.arange(0, BK)
    acc = tl.full((BM, BN), 0.0, tl.float32)
    for tile in range(tl.cdiv(K, BK)):
        k = tile * BK + k_local
        a = tl.load(A + m[:, None] * sam + k[None, :] * sak,
                    mask=(m[:, None] < M) & (k[None, :] < K), other=0.0)
        b = tl.load(B + k[:, None] * sbk + n[None, :] * sbn,
                    mask=(k[:, None] < K) & (n[None, :] < N), other=0.0)
        acc = tl.dot(a, b, acc)
    tl.store(C + m[:, None] * N + n[None, :], acc,
             mask=(m[:, None] < M) & (n[None, :] < N))


def _validate(tensors, dtype, ndim):
    for x in tensors:
        if not x.is_cuda or x.device != tensors[0].device:
            raise ValueError("all inputs must be CUDA tensors on one device")
        if x.ndim != ndim or x.dtype != dtype:
            raise ValueError(f"expected {ndim} dimensions and {dtype}")
        if x.requires_grad:
            raise ValueError("this forward-only lab does not implement autograd")
        # These introductory kernels use 32-bit index arithmetic.
        max_offset = sum((d - 1) * s for d, s in zip(x.shape, x.stride()) if d)
        if max(x.numel(), max_offset, *x.shape, *x.stride()) >= 2**31:
            raise ValueError("input exceeds this lab's 32-bit indexing limit")


def add(x, y):
    _validate((x, y), torch.float32, 1)
    if x.shape != y.shape:
        raise ValueError("vectors must have the same shape")
    z = torch.empty(x.shape, device=x.device, dtype=x.dtype)
    if x.numel():
        with torch.cuda.device(x.device):
            _add[(triton.cdiv(x.numel(), 256),)](
                x, y, z, x.numel(), x.stride(0), y.stride(0), B=256)
    return z


def row_softmax(x):
    _validate((x,), torch.float32, 2)
    rows, cols = x.shape
    if not 1 <= cols <= 4096:
        raise ValueError("single-tile lab requires 1 <= columns <= 4096")
    z = torch.empty(x.shape, device=x.device, dtype=x.dtype)
    if rows:
        with torch.cuda.device(x.device):
            _softmax[(rows,)](x, z, cols, *x.stride(), B=triton.next_power_of_2(cols))
    return z


def _launch_gemm(a, b, c):
    m, k = a.shape
    n = b.shape[1]
    return _gemm[(triton.cdiv(m, 16), triton.cdiv(n, 16))](
        a, b, c, m, n, k, *a.stride(), *b.stride(),
        BM=16, BN=16, BK=16, num_warps=4)


def gemm(a, b):
    """Return a contiguous FP32 tensor. Input shapes are [M,K] and [K,N]."""
    _validate((a, b), torch.float16, 2)
    m, k = a.shape
    if k != b.shape[0]:
        raise ValueError("GEMM inner dimensions must match")
    n = b.shape[1]
    if m * n >= 2**31:
        raise ValueError("output exceeds this lab's 32-bit indexing limit")
    c = torch.empty((m, n), dtype=torch.float32, device=a.device)
    if k == 0:
        return c.zero_()
    if m and n:
        with torch.cuda.device(a.device):
            _launch_gemm(a, b, c)
    return c


def check(label, actual, expected, *, atol, rtol):
    torch.testing.assert_close(actual, expected, atol=atol, rtol=rtol)
    error = (actual - expected).abs().max().item() if actual.numel() else 0.0
    print(f"{label}: max_abs_error={error:.6g}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--inspect", action="store_true", help="show GEMM PTX MMA instructions")
    parser.add_argument("--bench", action="store_true", help="time a warmed 512x512x512 GEMM launch")
    args = parser.parse_args()
    if not torch.cuda.is_available():
        raise SystemExit("a CUDA GPU is required")
    print(f"{torch.cuda.get_device_name(0)}, SM={torch.cuda.get_device_capability(0)}, "
          f"Torch {torch.__version__}, Triton {triton.__version__}")
    torch.manual_seed(7)
    for n in (0, 1, 256, 1031):
        x = torch.randn(2 * n, device="cuda")[::2]
        y = torch.randn(n, device="cuda")
        check(f"add {n}", add(x, y), x + y, atol=0, rtol=0)
    for rows, cols in ((0, 9), (3, 1), (5, 137), (2, 1024)):
        x = torch.randn(rows, 2 * cols, device="cuda")[:, ::2]
        if rows and cols > 1:
            x[0] += 1000  # overflow-prone if exp is applied without subtracting row max
        y = row_softmax(x)
        check(f"softmax {rows}x{cols}", y, x.double().softmax(-1).float(),
              atol=1e-6, rtol=2e-5)
        check("row sums", y.sum(-1), torch.ones(rows, device=x.device), atol=2e-6, rtol=0)
    for m, n, k in ((1, 1, 1), (37, 29, 41), (32, 48, 16), (4, 2, 0), (0, 3, 5)):
        a = torch.randn(m, 2 * k, dtype=torch.float16, device="cuda")[:, ::2]
        b = torch.randn(n, k, dtype=torch.float16, device="cuda").T
        check(f"gemm {m}x{n}x{k}", gemm(a, b), (a.double() @ b.double()).float(),
              atol=5e-5, rtol=1e-4)
    for fn in (lambda: add(torch.empty(1), torch.empty(1)),
               lambda: row_softmax(torch.empty((1, 4097), device="cuda")),
               lambda: gemm(torch.empty((2, 3), device="cuda", dtype=torch.float16),
                            torch.empty((4, 2), device="cuda", dtype=torch.float16))):
        try:
            fn()
        except ValueError as exc:
            print("expected rejection:", exc)
        else:
            raise AssertionError("invalid input was accepted")
    if args.inspect or args.bench:
        a = torch.randn((512, 512), device="cuda", dtype=torch.float16)
        b = torch.randn_like(a)
        c = torch.empty((512, 512), device="cuda", dtype=torch.float32)
        compiled = _launch_gemm(a, b, c)
        if args.inspect:
            lines = sorted({line.strip().split()[0] for line in compiled.asm["ptx"].splitlines()
                            if "mma.sync." in line})
            print("GEMM PTX MMA opcodes:", lines)
        if args.bench:
            ms = triton.testing.do_bench(lambda: _launch_gemm(a, b, c), warmup=25, rep=100,
                                        return_mode="median")
            print(f"hot GEMM M=N=K=512 median_ms={ms:.4f}")
    torch.cuda.synchronize()


if __name__ == "__main__":
    main()
