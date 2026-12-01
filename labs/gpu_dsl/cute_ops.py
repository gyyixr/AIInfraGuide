"""CuTe DSL teaching kernels. Run with CUDA-enabled PyTorch and nvidia-cutlass-dsl."""
from importlib.metadata import version

import torch
import cuda.bindings.driver as cuda
import cutlass
import cutlass.cute as cute
from cutlass.cute.runtime import from_dlpack
from cutlass.utils import SmemAllocator


@cute.kernel
def add_kernel(a: cute.Tensor, b: cute.Tensor, out: cute.Tensor):
    tx, _, _ = cute.arch.thread_idx()
    bx, _, _ = cute.arch.block_idx()
    i = bx * 128 + tx
    at = cute.local_tile(a, (128,), (bx,))
    bt = cute.local_tile(b, (128,), (bx,))
    ct = cute.local_tile(out, (128,), (bx,))
    if i < a.shape[0]:
        ct[tx] = at[tx] + bt[tx]


@cute.jit
def launch_add(a: cute.Tensor, b: cute.Tensor, out: cute.Tensor, stream: cuda.CUstream):
    add_kernel(a, b, out).launch(grid=(cute.ceil_div(a.shape[0], 128), 1, 1),
                                 block=(128, 1, 1), stream=stream)


@cute.kernel
def softmax_kernel(x: cute.Tensor, out: cute.Tensor):
    lane, _, _ = cute.arch.thread_idx()
    row, _, _ = cute.arch.block_idx()
    pieces = cute.ceil_div(x.shape[1], 32)
    peak = cutlass.Float32(float("-inf"))
    for j in range(pieces):
        col = j * 32 + lane
        if col < x.shape[1]:
            peak = cute.arch.fmax(peak, x[row, col])
    peak = cute.arch.warp_reduction_max(peak)

    denom = cutlass.Float32(0)
    for j in range(pieces):
        col = j * 32 + lane
        if col < x.shape[1]:
            denom += cute.math.exp(x[row, col] - peak, fastmath=True)
    denom = cute.arch.warp_reduction_sum(denom)

    for j in range(pieces):
        col = j * 32 + lane
        if col < x.shape[1]:
            out[row, col] = cute.math.exp(x[row, col] - peak, fastmath=True) / denom


@cute.jit
def launch_softmax(x: cute.Tensor, out: cute.Tensor, stream: cuda.CUstream):
    softmax_kernel(x, out).launch(grid=(x.shape[0], 1, 1),
                                   block=(32, 1, 1), stream=stream)


@cute.kernel
def gemm_kernel(a: cute.Tensor, b: cute.Tensor, out: cute.Tensor):
    tx, ty, _ = cute.arch.thread_idx()
    bx, by, _ = cute.arch.block_idx()
    row, col = 8 * by + ty, 8 * bx + tx
    alloc = SmemAllocator()
    layout = cute.make_layout((8, 8), stride=(8, 1))
    sa = alloc.allocate_tensor(cutlass.Float16, layout, 16)
    sb = alloc.allocate_tensor(cutlass.Float16, layout, 16)
    acc = cutlass.Float32(0)
    for tile in range(cute.ceil_div(a.shape[1], 8)):
        ka, kb = 8 * tile + tx, 8 * tile + ty
        va, vb = cutlass.Float16(0), cutlass.Float16(0)
        if row < a.shape[0] and ka < a.shape[1]:
            va = a[row, ka]
        if kb < b.shape[0] and col < b.shape[1]:
            vb = b[kb, col]
        sa[ty, tx], sb[ty, tx] = va, vb
        cute.arch.sync_threads()
        for u in cutlass.range_constexpr(8):
            acc += cutlass.Float32(sa[ty, u]) * cutlass.Float32(sb[u, tx])
        cute.arch.sync_threads()
    if row < a.shape[0] and col < b.shape[1]:
        out[row, col] = acc


@cute.jit
def launch_gemm(a: cute.Tensor, b: cute.Tensor, out: cute.Tensor, stream: cuda.CUstream):
    gemm_kernel(a, b, out).launch(grid=(cute.ceil_div(b.shape[1], 8),
                                         cute.ceil_div(a.shape[0], 8), 1),
                                   block=(8, 8, 1), stream=stream)


def invoke(fn, *tensors):
    # The producer, kernel, and PyTorch reference all use the current stream.
    stream = cuda.CUstream(torch.cuda.current_stream().cuda_stream)
    fn(*(from_dlpack(t.detach()) for t in tensors), stream)


def check(name, actual, expected, *, atol, rtol):
    actual = actual.cpu()
    torch.testing.assert_close(actual, expected, atol=atol, rtol=rtol)
    print(f"{name}: max_abs={(actual - expected).abs().max().item():.7g}")


def main():
    if not torch.cuda.is_available():
        raise SystemExit("A supported CUDA GPU is required.")
    print("CuTe DSL", version("nvidia-cutlass-dsl"), "| PyTorch", torch.__version__,
          "|", torch.cuda.get_device_name(), "| capability", torch.cuda.get_device_capability())
    rng = torch.Generator(device="cuda").manual_seed(7)

    def rand(*shape, dtype=torch.float32):
        return torch.randn(*shape, dtype=dtype, device="cuda", generator=rng)

    for n in (1, 128, 1031):
        a, b = rand(n), rand(n)
        out = torch.full_like(a, torch.nan)
        invoke(launch_add, a, b, out)
        check(f"add {n}", out, a.cpu() + b.cpu(), atol=0, rtol=0)

    for rows, cols in ((1, 1), (2, 32), (5, 137)):
        # Padded row stride, large finite logits: catches layout and exp-overflow errors.
        padded = rand(rows, cols + 3) + 1000.0
        x = padded[:, :cols]
        out = torch.full((rows, cols), torch.nan, device="cuda")
        invoke(launch_softmax, x, out)
        check(f"softmax {rows}x{cols} stride={x.stride()}", out,
              torch.softmax(x.cpu().double(), dim=1).float(), atol=2e-6, rtol=1e-5)

    for m, n, k in ((1, 1, 1), (8, 8, 8), (37, 29, 41)):
        a = rand(m, k, dtype=torch.float16)
        b = rand(k, n, dtype=torch.float16)
        out = torch.full((m, n), torch.nan, device="cuda", dtype=torch.float32)
        invoke(launch_gemm, a, b, out)
        check(f"gemm M={m} N={n} K={k}", out,
              (a.cpu().double() @ b.cpu().double()).float(), atol=2e-5, rtol=1e-5)


if __name__ == "__main__":
    main()
