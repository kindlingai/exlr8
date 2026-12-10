# exlr8 kernels

CUDA and AMD ROCm (HIP) kernels for [exlr8](../FORMAT.md) trellis-coded weights, packaged for Hugging Face's
[kernel-builder](https://huggingface.co/docs/kernels). They were written from FORMAT.md and support every codebook
and width the format defines: mcg, mul1, pmcgx and pmul1x, their `-f16` forms, K1-K5 (K6 for `-f16`), and the half
widths of the pair codebooks.

- **CUDA (`exlr8_cuda/exlr8.cu`)**: NVIDIA GPU backend (`language = "cpp-cuda"`).
- **ROCm (`exlr8_hip/exlr8.hip`, `exlr8_hip/exlr8_enc_common.h`)**: AMD GPU backend (`language = "cpp-rocm"`) supporting both wave32 (RDNA4 `gfx1201`, RDNA3 `gfx1100`) and wave64 (CDNA `gfx942`, `gfx90a`) with shared software OCP FP8 E4M3FN rounding. See [`docs/ROCM.md`](../docs/ROCM.md) for standalone ROCm encoder build details and verification status.

## Ops

A coded matrix W (in, out) is `codes`, uint8 `[in / 16, out / 16, 32 K]`, with side vectors `suh` [in] and `svh`
[out]: W = diag(suh) · Hb · T · Hb · diag(svh), where T is the decoded tile grid and Hb the block-diagonal 128 × 128
Hadamard. The HF weight is Wᵀ.

| function | does |
|---|---|
| `linear(x, codes, K, codebook, suh, svh)` | x @ W without building W. Up to 8 rows decode inside the product; more rows decode T once and use a dense matmul |
| `dequantize(codes, K, codebook, suh, svh, dtype)` | W (in, out) |
| `decode(codes, K, codebook)` / `decode_tiles(raw, K, codebook)` | the tile grid T, before rotation and scales |
| `hadamard_128(x, pre, post)` | H128(x · pre) · post on each 128-element block |
| `expert_codes(units, proj, K)` | an exlr8 expert projection's unit bytes, reordered into `codes` |

```python
from kernels import get_kernel

exlr8 = get_kernel("kindlingai/exlr8", version=1)
y = exlr8.linear(x, codes, 3, "mul1", suh, svh)
```

## Correctness

`tests/` checks the kernels three ways:
- Every tile test vector in FORMAT.md "Test values" (all four codebooks and the `-f16` forms) decodes to the
  published hash.
- Random tiles at every codebook and width decode bit for bit like the torch reference decoder (a copy of
  `loader/exlr8.py`).
- `dequantize` and `linear` (1 to 33 rows, fp32 and bf16) match the reference W and x @ W.

```sh
EXLR8_KERNEL_DIR=build/torch214-cu130-aarch64-linux python -m pytest tests
```

## Benchmark

`benchmarks/benchmark.py`, on one GB10 (DGX Spark class, sm_121), torch 2.14.1 + CUDA 13.0. W is a 6144 × 2048
expert projection: mul1 K3 codes are 4.72 MB, against 25.2 MB for the bf16 matrix.

| rows | exlr8.linear | dense bf16 matmul |
|---|---|---|
| 1 | 63-64 µs | 55-73 µs |
| 8 | 80-82 µs | 86-118 µs |

Ranges are over three runs, two of them on the kernel-builder build; the dense matmul varies more from run to run. The fused
decode reads 5.3x fewer weight bytes, is about even with the dense matmul at one row and faster at eight. Above
eight rows, `linear` decodes the whole matrix on every call, so a prefill path should call `dequantize` once and
keep W.

## Build

```sh
kernel-builder check-config .
kernel-builder build --variant torch214-cu130-aarch64-linux .
```

## License

MIT or Apache-2.0, at your option, except `tests/reference.py`, which keeps exllamav3's MIT license
(`tests/LICENSE-exllamav3`).
