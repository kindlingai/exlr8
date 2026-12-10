# AMD ROCm Support (`gfx1201` RDNA4 & General ROCm)

This repository provides two AMD ROCm / HIP components built to match the exact EXLR8 specifications ([`FORMAT.md`](../FORMAT.md), [`HESSIAN.md`](../HESSIAN.md), [`PIECE.md`](../PIECE.md), and the Campfire v1 OpenAPI protocol):

1. **Inference / decode kernels (`kernels/exlr8_hip/exlr8.hip`)**: ROCm backend for Hugging Face `kernel-builder` (`decode`, `matvec`, `had128`).
2. **Campfire v1 quantization encoder worker (`exlr8rocm/` + `kernels/exlr8_hip/viterbi_hip.hip`)**: End-to-end HIP + `hipBLAS` + `hipSOLVER` trellis Viterbi + Cholesky LDLQ quantization worker (`exlr8-rocm-worker`) with a bit-exact C++17 CPU reference backend (`libexlr8_cpu_enc.so`) and pure-NumPy fallback.

---

## Architecture Notes (ROCm 7.2 / RDNA4 `gfx1201` vs CDNA)

- **Wave32 (`gfx1201` RDNA4, `gfx1100` RDNA3) and Wave64 (`gfx942` MI300, `gfx90a` MI200)**:
  - Every warp shuffle and argmin/sum reduction in `kernels/exlr8_hip/` is guarded with runtime `warpSize` (`wave_shfl_xor_sub32`, `wave_reduce_argmin`, `wave_reduce_sum`).
  - EXLR8's 32-lane tile decode and 128-point Hadamard butterflies use 32-lane sub-warp width (`min(32, warpSize)`), so a 128-thread block maps cleanly to 4 wave32s on RDNA4 or 2 wave64s on CDNA with zero cross-lane corruption.
- **Software OCP FP8 E4M3FN Rounding**:
  - EXLR8 specifies OCP FP8 E4M3FN (bias 7, round-to-nearest-even, saturating finite to `±448.0`), whereas CDNA3 hardware FP8 uses FNUZ (bias 8).
  - `kernels/exlr8_hip/exlr8_enc_common.h` implements exact bit-level OCP E4M3FN conversion shared by HIP device kernels and CPU code, producing bit-identical weights across `gfx1201`, `gfx942`, `gfx90a`, and CPU.
- **Linear Algebra (`cuBLAS`/`cuSOLVER` → `hipBLAS`/`hipSOLVER`)**:
  - Hessian Cholesky damping (`hipsolverSpotrf`), block-16 triangular solves (`hipblasStrsm`), and LDLQ error-feedback matrix updates (`hipblasSgemm`) run in FP32 accumulation (`f32`) with automatic damping retry on near-singular Hessians.
- **Supported Campfire Codebooks**:
  - Defaults to advertising the three `PIECE.md`-specified codebooks (`mcg`, `mul1`, `pmcgx`), so Campfire routes only compatible layers to this worker. (`pmul1x` and `-f16` codecs are also implemented bit-exact for `FORMAT.md` verification and explicit `--codebooks` overrides.)

---

## Building the ROCm Docker Image

On Linux hosts that do not install the full ROCm userspace (`libamdhip64.so`) natively, build and run the worker inside the ROCm 7.2 container:

```sh
docker build \
  -f Dockerfile.rocm \
  --build-arg AMDGPU_TARGETS="gfx1201" \
  --build-arg ENCODER_COMMIT="$(git rev-parse --short=12 HEAD)" \
  -t exlr8-rocm-worker:rocm7.2 .
```

For multi-architecture clusters (RDNA4 + RDNA3 + CDNA3):

```sh
docker build \
  -f Dockerfile.rocm \
  --build-arg AMDGPU_TARGETS="gfx1201;gfx1100;gfx942;gfx90a" \
  --build-arg ENCODER_COMMIT="$(git rev-parse --short=12 HEAD)" \
  -t exlr8-rocm-worker:rocm7.2-multiarch .
```

To build `kernels/exlr8_hip` directly on a ROCm host or inside a ROCm dev container:

```sh
cmake -S kernels/exlr8_hip -B kernels/exlr8_hip/build \
  -DCMAKE_HIP_COMPILER=/opt/rocm/llvm/bin/clang++ \
  -DCMAKE_PREFIX_PATH=/opt/rocm \
  -DEXLR8_ROCM=ON \
  -DEXLR8_HIP_ARCHS="gfx1201"
cmake --build kernels/exlr8_hip/build -j 6
```

To build the C++17 CPU reference library without ROCm installed (used by CI and unit tests):

```sh
cmake -S kernels/exlr8_hip -B kernels/exlr8_hip/build \
  -DEXLR8_ROCM=OFF \
  -DEXLR8_BUILD_CPU=ON
cmake --build kernels/exlr8_hip/build -j 6
```

---

## Running on a Headless GPU with Docker

Prepare your Campfire API key file with strict `0600` permissions (the worker refuses files readable by group or others, symlinks, or CLI secret flags):

```sh
install -m 0600 /dev/null /path/to/campfire.key
# write your eq_... API key into /path/to/campfire.key
```

### Multi-GPU Desktop / Display-Safe Pinning

On hosts with both a display GPU (e.g. `renderD128`) and a headless compute GPU (e.g. `renderD129`), **never** pass `--device /dev/dri` wholesale. Pin strictly to `/dev/kfd` and the specific compute render node, pass numeric host device GIDs via `stat -c '%g'` (so container `/etc/group` mismatches cannot block device access), enable `--security-opt seccomp=unconfined` for ROCm KFD ioctls, and limit CPU cores if sharing the host:

```sh
docker run --rm -it \
  --user "$(id -u):$(id -g)" \
  --group-add "$(stat -c '%g' /dev/kfd)" \
  --group-add "$(stat -c '%g' /dev/dri/renderD129)" \
  --security-opt seccomp=unconfined \
  --device /dev/kfd \
  --device /dev/dri/renderD129 \
  -e HIP_VISIBLE_DEVICES=0 \
  --cpus=8 \
  -v /path/to/campfire.key:/run/secrets/campfire.key:ro \
  -v /path/to/hf-cache:/cache/hf \
  -v /path/to/hess-cache:/cache/hess \
  exlr8-rocm-worker:rocm7.2 \
  --url https://campfire.kindlingai.dev \
  --key-file /run/secrets/campfire.key \
  --hf-cache /cache/hf \
  --hess-cache /cache/hess \
  --backend rocm \
  --watch
```

### Using a Local BF16 Checkpoint (`--bf16`)

If the reference checkpoint is already on local disk (verifies `weights_id = sha256(config.json || model.safetensors.index.json)` and seeks only the claimed expert's tensors, including standard Hugging Face hub-cache symlinks into `blobs/`):

```sh
docker run --rm -it \
  --user "$(id -u):$(id -g)" \
  --group-add "$(stat -c '%g' /dev/kfd)" \
  --group-add "$(stat -c '%g' /dev/dri/renderD129)" \
  --security-opt seccomp=unconfined \
  --device /dev/kfd \
  --device /dev/dri/renderD129 \
  -e HIP_VISIBLE_DEVICES=0 \
  --cpus=8 \
  -v /path/to/campfire.key:/run/secrets/campfire.key:ro \
  -v /path/to/checkpoint:/checkpoint:ro \
  -v /path/to/hess-cache:/cache/hess \
  exlr8-rocm-worker:rocm7.2 \
  --url https://campfire.kindlingai.dev \
  --key-file /run/secrets/campfire.key \
  --bf16 /checkpoint \
  --hess-cache /cache/hess \
  --job glm53-mul1 \
  --backend rocm \
  --watch
```

### Single-Slot Dry Run (Encode & Verify Without Uploading)

```sh
exlr8-rocm-worker \
  --url https://campfire.kindlingai.dev \
  --key-file /path/to/campfire.key \
  --hf-cache /cache/hf \
  --job glm53-mul1 \
  --dry-run \
  --output-dir ./out-pieces
```

---

## Protocol Safety & Signal Handling

- Sends `X-Protocol-Version: 1` on every Campfire site request and validates `GET /api/config` before claiming.
- Fails fast with exit code `2` on `HTTP 426 Upgrade Required` (logging the site's `X-Protocol-Versions`).
- Enforces strict origin binding: `Authorization` and `X-Protocol-Version` are never sent to external presigned S3 upload URLs or across HTTP redirects.
- Blocks unsafe `Content-Disposition` filenames containing `/` or `..`, non-HTTPS endpoints, and link-local/private SSRF targets.
- Installs `SIGINT` and `SIGTERM` handlers so active claims are released promptly via `DELETE /api/claims/{job}/{layer}/{expert}` before exit.

---

## Verification Status

### CPU-Verified
- **Native C++17 encoder library (`libexlr8_cpu_enc.so`, sharing `kernels/exlr8_hip/exlr8_enc_common.h`)**: compiled cleanly with `-Wall -Wextra -Werror` under both GCC and Clang.
- **Codec & numerical parity**: all 36 `FORMAT.md` tile SHA-256 vectors, whole-table SHA-256 vectors, exhaustive 65,536-pattern OCP FP8 E4M3FN rounding, PyTorch `MT19937` float32 sign generation, tail-biting ring closure, block-16 Cholesky LDLQ, smooth Hessian shrinkage, and wrapped-diagonal scale search verified on both native C++ and pure-NumPy backends.
- **Format, protocol & security**: `PIECE.md` / `HESSIAN.md` JSON schemas, pre-upload decode + error parity checks, `exlr8writer` interop, mocked Campfire OpenAPI v1 flows (direct PUT, raw `http.client` presigned S3 PUT, idempotent retries, double-signal `ClaimGuard` cleanup, `503` DELETE tracking), `O_NOFOLLOW`/`fstat` key custody, and shared SSRF / redirect guards verified.

### Pending Containerized `gfx1201` Hardware Verification
- **ROCm 7.2 HIP compilation & on-GPU execution**: building `Dockerfile.rocm` (`-DCMAKE_HIP_COMPILER=/opt/rocm/llvm/bin/clang++`, `-DEXLR8_ROCM=ON`, `AMDGPU_TARGETS=gfx1201`), running `libexlr8_rocm_enc.so` (`viterbi_hip.hip` + `hipBLAS`/`hipSOLVER`), and running `kernel-builder` PyTorch ROCm tests for `kernels/exlr8_hip/exlr8.hip` on live `gfx1201` hardware are pending containerized ROCm 7.2 GPU execution.

---

## Running the Test Suite

Run all schema, writer, codec, numerical parity, security, and mocked Campfire v1 tests:

```sh
uv run --no-project --with jsonschema --with numpy --with xxhash \
  python -m unittest discover -s tests -v
```

To also exercise the C++17 native encoder library (`libexlr8_cpu_enc.so`) inside the test suite:

```sh
cmake -S kernels/exlr8_hip -B kernels/exlr8_hip/build -DEXLR8_ROCM=OFF -DEXLR8_BUILD_CPU=ON
cmake --build kernels/exlr8_hip/build -j 6
EXLR8_ROCM_LIB_DIR=kernels/exlr8_hip/build \
  uv run --no-project --with jsonschema --with numpy --with xxhash \
  python -m unittest discover -s tests -v
```
