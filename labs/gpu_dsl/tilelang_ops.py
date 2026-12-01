"""TileLang 0.1.12 kernels. Run with a CUDA-enabled PyTorch and TileLang."""
import torch
import tilelang
import tilelang.language as T


@tilelang.jit(out_idx=[-1])
def vector_add(n, block=256):
    @T.prim_func
    def add(a: T.Tensor((n,), "float32"), b: T.Tensor((n,), "float32"),
            out: T.Tensor((n,), "float32")):
        with T.Kernel(T.ceildiv(n, block), threads=128) as bx:
            for i in T.Parallel(block):
                col = bx * block + i
                if col < n:
                    out[col] = a[col] + b[col]
    return add


@tilelang.jit(out_idx=[-1])
def row_softmax(rows, cols):
    # One row fits in one CTA. Inputs are finite and cols > 0.
    width = 1 << (cols - 1).bit_length()

    @T.prim_func
    def softmax(x: T.Tensor((rows, cols), "float32"),
                out: T.Tensor((rows, cols), "float32")):
        with T.Kernel(rows, threads=128) as row:
            v = T.alloc_fragment((1, width), "float32")
            row_max = T.alloc_fragment((1,), "float32")
            row_sum = T.alloc_fragment((1,), "float32")
            for i, j in T.Parallel(1, width):
                v[i, j] = T.if_then_else(j < cols, x[row, j], -T.infinity("float32"))
            T.reduce_max(v, row_max, dim=1)
            for i, j in T.Parallel(1, width):
                v[i, j] = T.exp(v[i, j] - row_max[i])
            T.reduce_sum(v, row_sum, dim=1)
            for i, j in T.Parallel(1, width):
                if j < cols:
                    out[row, j] = v[i, j] / row_sum[i]
    return softmax


@tilelang.jit(out_idx=[-1])
def tiled_gemm(m, n, k):
    bm, bn, bk = 32, 32, 16

    @T.prim_func
    def gemm(a: T.Tensor((m, k), "float16"), b: T.Tensor((k, n), "float16"),
             out: T.Tensor((m, n), "float32")):
        with T.Kernel(T.ceildiv(n, bn), T.ceildiv(m, bm), threads=128) as (bx, by):
            a_s = T.alloc_shared((bm, bk), "float16")
            b_s = T.alloc_shared((bk, bn), "float16")
            acc = T.alloc_fragment((bm, bn), "float32")
            T.clear(acc)
            for ko in T.serial(T.ceildiv(k, bk)):
                for i, j in T.Parallel(bm, bk):
                    ai, aj = by * bm + i, ko * bk + j
                    a_s[i, j] = T.if_then_else(ai < m and aj < k, a[ai, aj], T.float16(0))
                for i, j in T.Parallel(bk, bn):
                    bi, bj = ko * bk + i, bx * bn + j
                    b_s[i, j] = T.if_then_else(bi < k and bj < n, b[bi, bj], T.float16(0))
                T.gemm(a_s, b_s, acc)
            for i, j in T.Parallel(bm, bn):
                if by * bm + i < m and bx * bn + j < n:
                    out[by * bm + i, bx * bn + j] = acc[i, j]
    return gemm


def main():
    torch.manual_seed(7)
    print("TileLang", tilelang.__version__, "torch", torch.__version__,
          torch.cuda.get_device_name(), torch.cuda.get_device_capability())
    for n in (256, 1031):
        a = torch.randn(n, device="cuda")
        b = torch.randn_like(a)
        y = vector_add(n)(a, b)
        torch.testing.assert_close(y, a + b, atol=0, rtol=0)
        print(f"add {n}: exact")
    for rows, cols in ((1, 1), (5, 137), (4, 256)):
        x = torch.randn(rows, cols, device="cuda") - 100
        x[0].fill_(-99)  # all valid entries equal; padded lanes must carry no mass
        y = row_softmax(rows, cols)(x)
        ref = x.double().softmax(-1).float()
        torch.testing.assert_close(y, ref, rtol=1e-5, atol=1e-7)
        torch.testing.assert_close(y.sum(-1), torch.ones_like(y[:, 0]), rtol=0, atol=2e-6)
        print(f"softmax {rows}x{cols}: max abs {(y-ref).abs().max().item():.3g}")
    for m, n, k in ((32, 32, 16), (37, 29, 41)):
        a = torch.randn(m, k, device="cuda", dtype=torch.float16)
        b = torch.randn(k, n, device="cuda", dtype=torch.float16)
        y = tiled_gemm(m, n, k)(a, b)
        ref = (a.double() @ b.double()).float()
        torch.testing.assert_close(y, ref, rtol=1e-3, atol=1e-4)
        print(f"gemm {m}x{n}x{k}: max abs {(y-ref).abs().max().item():.3g}")


if __name__ == "__main__":
    main()
