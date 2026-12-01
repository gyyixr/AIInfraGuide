"""Streaming single-head attention forward for the GPU DSL interview chapter."""
import math

import torch
import triton
import triton.language as tl


@triton.jit
def _stream(Q, K, V, O, nq: tl.constexpr, nk: tl.constexpr, d: tl.constexpr,
            causal: tl.constexpr, bm: tl.constexpr, bn: tl.constexpr):
    rows = tl.program_id(0) * bm + tl.arange(0, bm)
    cols = tl.arange(0, bn)
    features = tl.arange(0, d)
    q = tl.load(Q + rows[:, None] * d + features[None, :],
                mask=rows[:, None] < nq, other=0.0)
    maximum = tl.full((bm,), -float("inf"), tl.float32)
    denom = tl.full((bm,), 0, tl.float32)
    numerator = tl.full((bm, d), 0, tl.float32)
    for block in range(tl.cdiv(nk, bn)):
        key_pos = block * bn + cols
        ptr = key_pos[:, None] * d + features[None, :]
        k = tl.load(K + ptr, mask=key_pos[:, None] < nk, other=0.0)
        v = tl.load(V + ptr, mask=key_pos[:, None] < nk, other=0.0)
        scores = tl.dot(q, tl.trans(k)) * (1.0 / tl.sqrt(float(d)))
        scores = tl.where(key_pos[None, :] < nk, scores, -float("inf"))
        if causal:
            scores = tl.where(rows[:, None] >= key_pos[None, :], scores, -float("inf"))

        new_max = tl.maximum(maximum, tl.max(scores, axis=1))
        alpha = tl.exp(maximum - new_max)
        p = tl.exp(scores - new_max[:, None])
        denom = denom * alpha + tl.sum(p, axis=1)
        numerator = numerator * alpha[:, None] + tl.dot(p.to(tl.float16), v)
        maximum = new_max
    tl.store(O + rows[:, None] * d + features[None, :],
             numerator / denom[:, None], mask=rows[:, None] < nq)


@torch.no_grad()
def attention(q, k, v, causal=False):
    if any(t.ndim != 2 or not t.is_cuda or t.dtype != torch.float16
           or not t.is_contiguous() or t.device != q.device for t in (q, k, v)):
        raise ValueError("Expected contiguous rank-two CUDA fp16 inputs on a common device")
    nq, d = q.shape
    nk = k.size(0)
    if k.shape != v.shape or k.size(1) != d or d not in (16, 32, 64):
        raise ValueError("Expected equal K/V shapes and a supported common head dimension")
    if min(nq, nk) == 0 or (causal and nq != nk):
        raise ValueError("Expected nonempty sequences; causal mode assumes square self-attention")
    out = torch.empty_like(q, dtype=torch.float32)
    with torch.cuda.device(q.device):
        _stream[(triton.cdiv(nq, 32),)](q, k, v, out, nq, nk, d, causal, 32, 32)
    return out


def main():
    torch.manual_seed(7)
    for nq, nk, dim, causal, gain in ((1, 1, 16, True, 1), (35, 67, 32, False, 1),
                                     (65, 65, 64, True, 1), (65, 65, 32, True, 4)):
        q, k, v = [torch.randn(n, dim, device="cuda", dtype=torch.float16)
                   for n in (nq, nk, nk)]
        q, k = q * gain, k * gain
        scores = q.double() @ k.double().T / math.sqrt(dim)
        if causal:
            scores.masked_fill_(torch.ones_like(scores, dtype=torch.bool).triu(1), -torch.inf)
        ref = (scores.softmax(-1) @ v.double()).float()
        y = attention(q, k, v, causal)
        torch.testing.assert_close(y, ref, rtol=2e-3, atol=1e-3)
        print(f"Q={nq} K={nk} D={dim} causal={causal}: max abs {(y-ref).abs().max().item():.3g}")
        if causal and nk > 1:
            changed = v.clone()
            changed[-1] += 5
            alternative = attention(q, k, changed, True)
            torch.testing.assert_close(y[:-1], alternative[:-1], rtol=0, atol=0)
            print("  earlier outputs invariant to changing final value")


if __name__ == "__main__":
    main()
