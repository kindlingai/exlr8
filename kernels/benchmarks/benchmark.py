"""Times exlr8.linear against a dense bf16 matmul on the same weights, for one projection shape.

    python benchmarks/benchmark.py [--in 6144] [--out 2048] [--k 3] [--codebook mul1]

EXLR8_KERNEL_DIR picks a local build, as in the tests. Random codes stand in for an encoded matrix: the decode cost
does not depend on the code values.
"""
import argparse
import os
import sys

import torch

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "tests"))
from conftest import load_kernel  # noqa: E402


def time_us(fn, iters=200, warmup=20):
    for _ in range(warmup):
        fn()
    start, end = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
    start.record()
    for _ in range(iters):
        fn()
    end.record()
    torch.cuda.synchronize()
    return start.elapsed_time(end) * 1000 / iters


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--in", dest="n_in", type=int, default=6144)
    ap.add_argument("--out", dest="n_out", type=int, default=2048)
    ap.add_argument("--k", type=float, default=3)
    ap.add_argument("--codebook", default="mul1")
    ap.add_argument("--rows", default="1,4,8,64")
    a = ap.parse_args()

    exlr8 = load_kernel()
    dev = torch.device("cuda")
    g = torch.Generator(device=dev).manual_seed(0)
    codes = torch.randint(0, 256, (a.n_in // 16, a.n_out // 16, int(32 * a.k)), dtype=torch.uint8, device=dev,
                          generator=g)
    suh = torch.randn(a.n_in, device=dev, generator=g).half()
    svh = (torch.rand(a.n_out, device=dev, generator=g) * 0.01).half()
    W = exlr8.dequantize(codes, a.k, a.codebook, suh, svh, torch.bfloat16)
    code_mb = codes.numel() / 1e6

    print(f"{torch.cuda.get_device_name()}: W {a.n_in} x {a.n_out}, {a.codebook} K{a.k}, "
          f"codes {code_mb:.2f} MB, bf16 {W.numel() * 2 / 1e6:.2f} MB")
    print(f"dequantize to bf16: {time_us(lambda: exlr8.dequantize(codes, a.k, a.codebook, suh, svh), 20):.1f} us")
    print("rows | exlr8.linear us | codes GB/s | dense bf16 matmul us")
    for m in (int(r) for r in a.rows.split(",")):
        x = torch.randn(m, a.n_in, device=dev, generator=g).bfloat16()
        t_q = time_us(lambda: exlr8.linear(x, codes, a.k, a.codebook, suh, svh))
        t_d = time_us(lambda: x @ W)
        print(f"{m:4d} | {t_q:15.1f} | {codes.numel() / t_q / 1e3:10.1f} | {t_d:20.1f}")


if __name__ == "__main__":
    main()
