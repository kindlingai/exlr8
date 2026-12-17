# q7x search on DGX Spark (GB10, sm_121a)

On Kimi-K3.1-Pro layer 41, expert 34, the V22 configuration took **25.067 s**
in search versus **231.52 s** for exlr8enc 0.1.26 (**9.24×**). The repeat
took 25.111 s. Both configurations used the same weights and Hessian.

| Offline configuration | GPU MHz | Scale search width | Search | Wall time |
| --- | ---: | ---: | ---: | ---: |
| exlr8enc 0.1.26 | 2385 | 1 | 231.52 s | 241.90 s |
| V22.0, host shim v11 mode 2, NEON v3 | 2346 | 3 | 25.067 s | 32.56 s |

This comparison includes different clocks, scale search widths and host
scheduling. The host skipped redundant launches. We did not isolate the
contribution of the CUDA kernels or measure a 9.24× end-to-end gain.

The encoded bits changed. All nine Hessian-weighted reconstruction errors
were lower on this expert. The two V22 outputs matched byte for byte.
Whole-model quality remains untested. See [per-projection data](measurements.json)
and the [experiment notes](https://coldtensor.com/notes/gb10-kimi-q7x/).

## Build the device module

From this directory with CUDA 13.0 targeting sm_121a, run

```sh
./build.sh
cuobjdump --dump-elf-symbols q7x_v22.cubin | grep STB_GLOBAL | grep k_pair
```

Expect 36 forward specializations and three backtracking kernels. The
measured build used ColdTensor revision `6f750dd`. This export renames
the translation unit, trims the argument header to the forward structure
and layout checks, and cleans up comments and whitespace. The flags in
`build.sh` match the recorded recipe. The build produces a device module
only. This directory has no host launcher, binary loader or model data.

## Review guide

* [q7x_v22.cu](q7x_v22.cu) contains the forward sweep, bidirectional
  candidate collection, closure test, bridge and warp backtracking. Start
  with `k_pair_fwd_g_w` and `k_pair_back`. The instantiations are at the end.
* [w11_blackwell_mma.cuh](w11_blackwell_mma.cuh) and
  [w13_pha_turbo.cuh](w13_pha_turbo.cuh) implement the Tensor Core paths,
  packed costs and backpointer writes. [w12_l2_b5tails.cuh](w12_l2_b5tails.cuh)
  handles cache policy and small batches.
* [v18_cone64_gss.cuh](v18_cone64_gss.cuh) covers restricted scale search.
  [w13_back_launch.cuh](w13_back_launch.cuh) handles cached backtracking.
  The numbered headers depend on definitions earlier in the translation
  unit. Compile them together through the supplied script.

## Host integration constraints

These kernels depend on the launch sequence used with exlr8enc 0.1.26.
They are experimental and disconnected from the public loader and writer.

* The forward grid used 48 blocks of 1024 threads. Dynamic shared memory
  was 81920, 65536 and 98304 bytes for B=3, 4 and 5 respectively. Opt in
  to the required shared memory and verify full grid residency before
  launch. The software grid barrier can deadlock if blocks cannot run
  together. Reset the barrier counter before each forward launch.
* Serialize access to the module's global scratch buffers and cache.
  Cached passes depend on input pointer identity, tile count, width and
  offsets. Preserve input lifetime and the cache invalidation order.
* [FwdArgs](fwd_args.h) is passed by value. X contains 64 float quads per
  tile. The full search uses mode 2, offset 0, steps [0,64) and bp_t0=0.
  In that path the host marks scale searches with the sentinel integer
  value 1 in cb. The backward interface takes separate parameters and
  uses an inclusive final step. Review buffer sizing, cache invalidation
  and pass ordering with the encoder before running either entry point.

For comparisons, hold weights, Hessian, clocks, scale search width and
refinement schedule fixed across builds. The historical runs used
`--refine 64,32,96`. Record search and wall time separately, check all
nine projection/width errors, and compare repeated outputs byte for byte.
The Python tests in the parent directory exercise the search reference
only. They do not validate this device module.
