"""Teaching kernels for CUDA tile programming, with independent CPU references.

Run on a supported NVIDIA GPU: python labs/gpu_dsl/cutile_ops.py
Tested with cuda-tile 1.5.0. No external weights, downloads or benchmarks.
"""
from importlib.metadata import version

import cuda.tile as ct
import torch


@ct.kernel
def add_kernel(x, y, out, block: ct.Constant[int]):
    i = ct.bid(0)
    a = ct.load(x, (i,), (block,), padding_mode=ct.PaddingMode.ZERO)
    b = ct.load(y, (i,), (block,), padding_mode=ct.PaddingMode.ZERO)
    ct.store(out, (i,), a + b)


@ct.kernel
def softmax_kernel(x, out, width: ct.Constant[int]):
    row = ct.bid(0)
    values = ct.load(x, (row, 0), (1, width), padding_mode=ct.PaddingMode.NEG_INF)
    peak = ct.max(values, axis=1, keepdims=True)
    weights = ct.exp(values - peak)
    denom = ct.sum(weights, axis=1, keepdims=True)
    ct.store(out, (row, 0), weights / denom)


@ct.kernel
def gemm_kernel(a, b, out, bm: ct.Constant[int], bn: ct.Constant[int],
                bk: ct.Constant[int], transposed_b: ct.Constant[bool]):
    m, n = ct.bid(0), ct.bid(1)
    acc = ct.zeros((bm, bn), dtype=ct.float32)
    for k in range(ct.num_tiles(a, axis=1, shape=(bm, bk))):
        left = ct.load(a, (m, k), (bm, bk), padding_mode=ct.PaddingMode.ZERO)
        if transposed_b:
            # b is a contiguous [N,K] weight matrix. Only transpose its tile.
            weight = ct.load(b, (n, k), (bn, bk), padding_mode=ct.PaddingMode.ZERO)
            right = ct.transpose(weight)
        else:
            right = ct.load(b, (k, n), (bk, bn), padding_mode=ct.PaddingMode.ZERO)
        acc = ct.mma(left, right, acc)
    ct.store(out, (m, n), acc)


def check_inputs(*tensors, dims, dtype):
    for x in tensors:
        if not (x.is_cuda and x.is_contiguous() and x.ndim == dims and x.dtype == dtype):
            raise ValueError(f"Expected contiguous CUDA {dtype} tensor with {dims} dimensions")
        if x.device != tensors[0].device:
            raise ValueError("Inputs must share a CUDA device")


def vector_add(x, y):
    check_inputs(x, y, dims=1, dtype=torch.float32)
    if x.shape != y.shape:
        raise ValueError("Vector shapes must match")
    out = torch.empty_like(x)
    block = 256
    if x.numel():
        grid = ((x.numel() + block - 1) // block,)
        ct.launch(torch.cuda.current_stream(x.device), grid, add_kernel, (x, y, out, block))
    return out


def row_softmax(x):
    check_inputs(x, dims=2, dtype=torch.float32)
    rows, cols = x.shape
    if not 1 <= cols <= 1024:
        raise ValueError("This single-tile example accepts 1 to 1024 columns")
    width = 1 << (cols - 1).bit_length()
    out = torch.empty_like(x)
    if rows:
        ct.launch(torch.cuda.current_stream(x.device), (rows,), softmax_kernel, (x, out, width))
    return out


def gemm(a, b, *, transposed_b=False):
    check_inputs(a, b, dims=2, dtype=torch.float16)
    m, k = a.shape
    b_k, n = (b.shape[1], b.shape[0]) if transposed_b else b.shape
    if k != b_k:
        raise ValueError("GEMM inner dimensions must match")
    if min(m, n, k) == 0:
        return torch.zeros((m, n), dtype=torch.float32, device=a.device)
    bm, bn, bk = 16, 16, 16
    out = torch.empty((m, n), dtype=torch.float32, device=a.device)
    grid = ((m + bm - 1) // bm, (n + bn - 1) // bn)
    ct.launch(torch.cuda.current_stream(a.device), grid, gemm_kernel,
              (a, b, out, bm, bn, bk, transposed_b))
    return out


def compare(label, actual, reference, *, atol, rtol):
    # Moving the result to CPU also waits for the current CUDA stream.
    host = actual.cpu().double()
    torch.testing.assert_close(host, reference, atol=atol, rtol=rtol)
    error = (host - reference).abs().max().item() if host.numel() else 0.0
    print(f"{label}: max_abs_error={error:.3g}")


def main():
    if not torch.cuda.is_available():
        raise SystemExit("A supported CUDA device is required to run the cuTile kernels.")
    print(f"cuda-tile={version('cuda-tile')} torch={torch.__version__} "
          f"GPU={torch.cuda.get_device_name()} capability={torch.cuda.get_device_capability()}")
    rng = torch.Generator().manual_seed(7)
    for n in (0, 256, 1031):
        a = torch.randn(n, generator=rng)
        b = torch.randn(n, generator=rng)
        compare(f"add {n}", vector_add(a.cuda(), b.cuda()), (a + b).double(), atol=0, rtol=0)
    for rows, cols in ((2, 1), (3, 64), (5, 137)):
        x = torch.randn(rows, cols, generator=rng) - 1000
        # An all-negative constant row makes wrong zero padding easy to spot.
        x[0].fill_(-19)
        out = row_softmax(x.cuda())
        compare(f"softmax {rows}x{cols}", out, x.double().softmax(dim=-1),
                atol=2e-6, rtol=2e-5)
        torch.testing.assert_close(out.sum(-1).cpu(), torch.ones(rows), atol=2e-6, rtol=0)
    for m, n, k in ((16, 16, 16), (37, 29, 41), (3, 2, 1)):
        a = torch.randn(m, k, generator=rng).half()
        b = torch.randn(k, n, generator=rng).half()
        ref = a.double() @ b.double()
        for transposed in (False, True):
            packed = b.T.contiguous() if transposed else b
            out = gemm(a.cuda(), packed.cuda(), transposed_b=transposed)
            compare(f"gemm {m}x{n}x{k} transposed={transposed}", out, ref,
                    atol=2e-4, rtol=2e-4)


if __name__ == "__main__":
    main()
