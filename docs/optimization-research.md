# Decode optimization research (V100)

Status: first investigation session, 2026-11-26. All numbers below were measured on the reference V100 box, build
`f9b7dd09` (engine `bin/basalt --serve`), power limit 250 W, model `Qwen3.8-FN-UD-IQ3_XXS.basalt`. They are the
baseline the next session starts from. Nothing here is implemented yet.

The goal of this file: a new session can pick up the optimization work without re-running the benchmarks or re-reading
the decode path.

## 1. The machine

| | |
|---|---|
| Access | `ssh x9ai.mini.igorxp5.dev`, repo at `/home/ai/lapilli` (same commit as the local checkout), binaries in `bin/` |
| GPU | 1 x Tesla V100-PCIE-32GB, max SM clock 1380 MHz, driver 580.178.04, PCIe gen3 x16 |
| CUDA | 12.9 and 13.3 installed; the engine links `libcudart.so.12` (12.9). Use `/usr/local/cuda-12.9/bin/nsys` |
| CPU | 2 x Xeon E5-2660 v2 (Ivy Bridge, 10 cores each, SMT on, 40 threads), **no AVX2, no FMA**, NUMA 2 nodes (node0 48 GB, node1 62 GB, distance 21) |
| RAM | 107 GB; system RAM read speed is the constraint for the CPU expert tier |
| Model | `/home/ai/models/Qwen3.8-FN-UD-IQ3_XXS.basalt` |
| Serve flags used in these measurements | `--resident-experts --ram-reserve-mib 10240 --vram-reserve-mib 700 --ple-io ram --kv int8 --kv-resident 32768 --max-context 204800 --conversation-cache-mib 8192 --vision --grammar on` |

The serve stack on the box also serves the coding agent. Free the GPU (stop `serve.server` + `bin/basalt`) before any
benchmark; do not kill it unattended.

## 2. Model and placement

Qwen3.8-Flash-Next, pack geometry in `include/basalt/models/qwen4exp/geometry.hpp`: 48 layers = 12 QSA (full attention,
head_dim 256, 24 query heads / 2 KV heads) + 36 GDN (linear attention, state 128 x 48 value heads), 512 experts per MoE
layer, top-k `K = 10`, expert width `FF = 640`, **n_embd 2560** (not 5120; the geometry header and the `native_gu2_kernel`
trace instantiation `<22,22,80,..>` both say 32x80 = 2560), so about 4.9 M params per expert, vocab 248320, one MTP layer.
Attention and projections are Q6_K / Q8_0; experts are IQ2_S / IQ3_XXS gate-up with IQ4_NL / Q2_0 down.

Reference run placement (bench, no profile file): 25.5 GiB expert cache on the card (13276 to 13725 experts of 24576),
20.8 GiB of experts resident in RAM, 26.8 GiB ngram table in RAM, KV int8 0.3 GiB at 32K, dense weights on the card
about 5.2 GB (29.7 GiB total on cuda0 minus the expert cache minus KV). Expert blobs: 4 sizes, largest 2.66 MB (the
first session's "1.95 MB average" is a rough figure; use ~2.0-2.66 MB).

## 3. How one decode step is built

- The window is a host loop over 48 layers (`src/models/qwen4exp/decode/session.cpp`, `session_loop`): each layer is
  two captured CUDA graphs, `pre[l]` (everything up to and including the router) and `post[l]` (combine, out
  projection, residual). The graph unit is one layer because a graph bakes its arguments
  (`include/basalt/models/qwen4exp/decode/session.hpp`).
- `pre[l]` ends by ringing a doorbell (mapped pinned memory). The host spins on it with `cudaEventQuery`, then starts
  the CPU expert pool on the bytes the doorbell published, enqueues the pool result (`cudaMemcpyAsync(parts_dev, ...)`),
  launches `post[l]` and then `pre[l+1]`. The GPU is idle from the ring until `post[l]` is launched, except for `pre[l]`'s
  tail.
- Experts are split by tier: resident in VRAM (computed by the grouped GPU kernel in `pre`), resident in RAM (computed
  by the CPU pool, `src/kernels/cpu/`), peer GPUs (unused here). `dm_combine4_kernel`
  (`src/models/qwen4exp/kernels/native_moe.cu:141`) sums them; its `WAITC` variant spins on the pool's completion word
  and reads the CPU rows through mapped memory, so its time is the CPU tier's latency.
- The drafter (spec 8) runs verify windows of T = 2 to 9 rows; T=1 is plain decode. `--spec 0` disables drafting and is
  the reproducible arm.
- Attention is QSA: sparse selection (`block_scores`, `block_topk_reg`, `resolve`, `copy_kernel`) over an int8 KV cache,
  then `attn_chunk_v2` / `attn_merge_v2`. Decode time is flat with depth (18.2 ms/token at 8K vs 18.0 at 32K), so
  attention depth is not a decode problem at these contexts.

## 4. Baselines (`basalt-bench`, 250 W)

`bin/basalt-bench --model PACK --spec 0 -p 8192,32768 --depth-decode 192 -r 2 --seed 7 -- <serve flags>`

| depth | cold | warm | ms/token |
|---|---|---|---|
| 8K | 48.7 t/s | 54.9 t/s | 18.2 |
| 32K | 53.8 t/s | 55.6 t/s | 18.0 |

Prefill about 1080 t/s at 32K. With the drafter (default spec 8) the same bench gives 79.3 t/s (192 tokens) and 82.2 t/s
(256 tokens); the live server measured 80 to 105 t/s depending on draft acceptance. The bench's `--spec 0` number is the
stable anchor; with the drafter the tokens-per-window (T) changes with the generated text, so runs are only comparable
through the per-window breakdown below.

## 5. Where the time goes (engine's own `--decode-timing`)

T=1, `--spec 0`, 32K, 50.8 t/s:

```
19.70 ms/window = verify 19.35 (GPU-reach 14.40 + host after ring 3.47 [plan 0.07 actq 0.11 jobs 0.01
  CPU 3.25] + stage 0.02) + commit/emit 0.00 + draft 0.04
per layer-window: CPU experts 0.65 (0.65 entries), VRAM hits 9.35
```

Serving config, drafter on, 32K, 79.3 t/s, 4.09 tokens/window:

```
51.52 ms/window = verify 47.45 (GPU-reach 20.98 + host after ring 24.41 [plan 0.20 actq 0.65 jobs 0.05
  CPU 23.42] + stage 0.08) + commit/emit 0.00 + draft 3.42
per layer-window: CPU experts 4.21 (5.71 entries), VRAM hits 40.67; hit rate 87.7%
```

An entry is one routed (expert, row) pair: 5.71 entries per layer over 4.21 distinct experts, so a CPU blob is reused
for about 1.36 rows. At T=1 the pool has 0.65 entries and 0.65 experts per layer.

- GPU-reach is the host-observed time from launching `pre` to seeing the ring: the GPU critical path through
  attention/GDN, routing and the resident experts, summed over 48 layers.
- Host after ring is mostly the CPU expert pool; the GPU runs `post[l]` during part of it.
- At T=1 the GPU is 73 % of the token; in the serving config the CPU pool is 45 % and the GPU 41 %. This is the single
  most important fact in this file: **the optimization target depends on the arm**. T=1 is GPU-bound, the real serving
  workload on this box is CPU-pool-bound.

## 6. Kernel inventory (nsys, per token or per window)

T=1 window, 162 tokens, summed kernel time per token (GPU was ~100 % busy, no launch-gap problem):

| kernel | ms/token | launches/token | grid | what |
|---|---|---|---|---|
| `dm_combine4` | 5.3 | 48 | 5 | MoE combine, spins on the CPU pool word: the CPU tier's latency |
| `native_q6_k_mmvq` | 4.6 | 247 | 640x32 | Q6_K projection GEMVs, one warp per block, 18.7 us each |
| `wait_flag_ge_kernel` | 2.4 | ~1 | 1 | doorbell wait on the GPU side |
| `gdn_commit_lazy` | 2.1 | 47 | 80 | GDN conv/recurrent state commit |
| `dm_route` + `route_v2` | 2.5 | 96 | 8-31 | MoE router (two per layer) |
| experts (`native_gu2` 22/18, `native_down_multi`) | 3.4 | 47 | 80 | grouped expert GEMVs (resident tier) |
| `hc8_up4b/down4b/red4b` | 2.7 | 290 | 10-160 | hyper-connection residual read/write |
| `native_small_q80` | 0.7 | 48 | 640 | small Q8_0 projections |
| QSA pieces (`q6k_vscore`, `block_topk`, `kv_post`, `copy`, `attn_chunk`, `resolve`, `merge`) | ~2.0 | ~300 | | sparse attention |

Serving window, 51 steps, summed kernel time per step (sums to 115 % of wall because streams overlap):

| kernel | ms/step | launches/step | note |
|---|---|---|---|
| `dm_combine4` | 21.4 | 48 | 447 us per layer: CPU pool latency |
| `native_mmvq_multi` (8 type variants) | 8.4 | 261 | dense projections, T rows |
| `gdn_commit_lazy` | 4.8 | 47 | |
| `dm_route` | 4.7 | 96 | |
| experts | 6.4 | 71 | gu2 + down, 130 us and 67 us per launch |
| `draft_attn_chunk` | 1.5 | 4 | delta drafter |
| rest | ~8 | | attention, hc8, quantization, sampler |

Memcpy, serving window: H2D 4003 MB / 2.9 s (the pool's miss rows, 1.64 MB per layer), D2H 2204 MB, PCIe not saturated.
At T=1: 15.9 MB/token H2D.

### 6b. GPU-timeline stage decomposition (engine `--profile`, no external profiler)

`--profile` turns on the verifier's GPU stamps; `profile_report()` prints one `basalt decode GPU stages (ms/window)`
line split into GDN (36 layers) and QSA (12 layers), summed over the whole window. A serving run (spec 8, T=3.53,
49.43 ms/window, 57.5 t/s) gives:

| stage (ms/window) | GDN (x36) | QSA (x12) | what it is |
|---|---|---|---|
| **copy+combine** | **10.44** | **3.12** | the MoE combine (`dm_combine4`): it SPINS on the CPU pool's done word, so this is the CPU tier seen from the GPU |
| VRAM hits | 6.57 | 2.10 | the resident (VRAM) grouped experts |
| q8+qkv/q-idx gemv | 2.65 | 1.17 (q8+kv-idx) | projections + q/kv dot |
| hc-read0 | 1.66 | 0.50 | hyper-connection read 0 (norm/down/up) |
| hc-read1+router | 1.63 | 0.55 | hyper-connection read 1 + router |
| shared+quant | 1.46 | 0.49 | shared expert + activation quantize |
| out-proj | 1.23 | 0.45 | MoE out projection |
| hc1 read | 1.22 | 0.45 | |
| rec / conv | 0.94 / 0.92 | - | GDN recurrence / conv |
| router | 0.80 | 0.26 | |
| head | 0.84 | - | |
| scores+topk / kv-resolve / attention | - | 0.67 / 0.70 / 0.71 | QSA sparse attention |
| **total** | **42.42** | | matches the 42.73 verify figure |

- `waitCPU`/`waitA`/`waitB` are ~0.03-0.08 ms: the pool wait is NOT attributed to a wait stage, it is inside
  `copy+combine` (the combine kernel spins). So **`copy+combine` at 13.56 ms/window is the single biggest GPU stage and
  it is the CPU pool's latency**. This is the GPU-side confirmation of the `dm_combine4` reading in section 6.
- The host-side line adds: `draft wait 3.53`, `draft prof read 2.63` (this is `--profile` overhead), `graph launch 0.75`,
  `adapt join 0.34`, `adapt thread 0.98`, `commit`/`emit` small.
- **Odd number to flag:** the same line reports `observe 181999.098 ms/window` — obviously wrong (it would be 3.7 hours
  per window). Suspected cause: an uninitialized or mis-scaled field in the host-stamp array (`decode_gaps().hms[17]`,
  the "observe" slot) or a device/host clock mixed unit. Not on the critical path, but it means the `observe` column
  cannot be trusted; the adaptive tier's real cost should be read from `adapt join`/`adapt thread` instead.

**`--profile` has real overhead, so read its numbers as ratios.** Same flags, `--spec 0`: 19.71 ms/window without it
(50.7 t/s) vs 22.72 ms/window with it (44.0 t/s) — about 15 % slower (GPU-reach 14.55 -> 16.35 ms); never quote its t/s.

`--spec 0` (T=1) GPU stages, for contrast — the T=1 token is GPU-bound, so `copy+combine` is only 2.92 ms/window
(GDN 2.22 + QSA 0.70), VRAM hits 4.12 (3.10 + 1.02) and the rest of the 22.46 is the dense/GDN/attention path:
`q8+qkv/q-idx gemv` 2.31+0.83, `hc-read0` 1.26+0.38, `shared+quant` 1.26+0.43, `rec` 1.04, `out-proj` 0.96+0.36,
`hc1 read` 0.95+0.36, `hc-read1+router` 0.88+0.30, `scores+topk` 0.60, `attention` 0.43.
- **Same bug at T=1:** `run entry 61683.905 ms/window`; the `decode events` report's `run entry>launch` is trustworthy.

## 7. Roofline verdict

- Bytes per token/step: dense weights about 5.2 GB + routed experts (T=1: 9.35 x 48 x 1.95 MB = 875 MB; serving: 40.7 x
  48 x 1.95 MB = 3.8 GB). T=1: 6.1 GB in 14.4 ms = **424 GB/s**. Serving: 9.0 GB in 21.0 ms = **428 GB/s**.
- **Measured achievable read bandwidth on this card (a standalone `sm_70` probe, `/tmp/bw_probe.cu` + `/tmp/q6k_probe.cu`):
  ~873 GB/s** for a plain 16-byte-load stream (HBM2 peak is ~900), and **~852-866 GB/s for the Q6_K GEMV access shape
  itself** (one warp per row, 4200-14280-byte rows, XOR instead of the products). So the doc's earlier "750-800" guess was
  low, and the one-warp-per-row read pattern is NOT a limiter -- it already reaches the card's bandwidth. Note the strong
  shape sensitivity: 80 blocks x 128 threads reached only ~375 GB/s; ~512 threads or many blocks are needed to cover
  latency. So the GPU half at **~424 GB/s is ~49 % of the 873 achievable: about 2x headroom**, but the headroom is NOT in
  `native_q6_k_mmvq`'s access pattern -- that kernel's reads can saturate. It must be in kernels that are not
  bandwidth-bound (see the memory-vs-wait split below).
- **The grouped expert-tier pattern also saturates.** `/tmp/exp_probe.cu` (one 256-thread block per expert blob, read
  through a shuffled group table, dequant removed) reaches **864.8 GB/s at 512 groups** (only 462 at 64 groups, 702 at
  128). `native_gu2_kernel` launches **grid(80,10) = 800 blocks** of 256 (`gu2.cuh:434`, 16 rows a block, 2 a warp), so it
  has the parallelism; `native_down_multi_kernel` is grid(80,10) too. Yet the resident-expert path moves only ~0.9-1.1 GB
  per T=1 token (9.4 resident experts/layer x 48 x a ~2.0-2.66 MB blob; the model reports "largest blob 2.66 MB, 4 blob
  sizes") in 3.45 ms = **255-315 GB/s, ~30-36 % of peak**. Since the pattern probe saturates, that gap is the kernel's own
  cost -- **the IQ2_S/IQ4_NL dequant and instruction mix, not the access**: this is the top GPU-side target (~2.4 ms/token
  if it reached peak). `hc8_*` (grid 160 x 256, 2.7 ms over ~290 launches) and `gdn_commit_lazy` (grid 80, 2.1 ms) were
  guessed latency/launch-bound here; **section 15 corrects this** -- the launch gaps are ~1 us, hc8 is limited by the small
  per-launch volume, and the lazy commit is mostly overlapped pool wait.
- The CPU pool, serving window: about 274 expert-row entries over about 202 distinct blobs, about 394 MB of expert
  reads in 23.42 ms, so **about 17 GB/s** and about 5.4 GFLOP of MACs = **about 230 GFLOPS** (AVX1 peak is about
  700). So it is at neither ceiling: not memory (the measured host read ceiling is **50 GB/s**, see section 12.2) and
  not float throughput. The AVX1 kernels are already specialized (SSSE3 integer dots, decode once per window) and the
  NUMA A/B made things worse, so the limiter is the batch structure (48 tiny batches of about 5.7 jobs, a barrier each)
  or the code's instruction mix. This needs one microbenchmark of a pool batch from the engine, not a guess.
- At T=1 the same pool numbers are about 31 entries, about 60 MB in 3.25 ms = about 18 GB/s.
- **The pool's own phase split, from the `generate` path** (which prints the `pool multi` line the serve path does not;
  `/home/ai/prof/` generate run, spec 8, T~2.52, 27 rounds): `gate/up 17.719  quantize 0.000  down 13.763 ms/round;
  10.4 GB/s over the rows phases; CPU pool call 11.178 ms/round`, and `CPU experts 1.57 distinct / 1.97 routed per layer`.
  So the pool's achieved bandwidth is **~10.4 GB/s against the 50 GB/s measured host ceiling** -- it is NOT
  host-bandwidth bound (contrast with the GPU, which is at ~49 % of *its* ceiling). The limiter is the AVX1 instruction
  mix and/or the per-layer batch (the gate/up and down parts are serialized per layer with a barrier). Note:
  `quantize 0.000` is a **reporting artifact** -- `ms_multi_q` (`include/basalt/kernels/cpu/pool.hpp:111`) is printed at
  `report.cpp:122` but never written; do not read it as "quantize is free".
- `dm_combine4`'s time is the pool's latency seen from the GPU; it is not a separate cost.
- **Which kernels are really bandwidth-bound?** With 873 GB/s achievable, `native_q6_k_mmvq` at 4.6 ms/token is either
  reading up to ~4.0 GB at peak, or less than that with headroom -- but the shape probe says its reads *can* saturate, so
  it is not where the aggregate 49 % comes from. The non-q6k part of the 14.4 ms GPU-reach is not bandwidth-bound:
  resident experts 3.45 ms for ~875 MB = **254 GB/s**, `gdn_commit_lazy` 2.1 ms, `hc8_*` 2.7 ms over ~290 launches,
  `dm_route`+`route_v2` 2.5 ms, QSA ~2 ms. Those, plus the CPU-pool waits (`dm_combine4` 5.3 ms, `wait_flag_ge` 2.4 ms at
  T=1), are the real targets -- not the Q6_K GEMV. **This corrects the first session's guess that Q6_K's layout was the
  GPU bottleneck.** The exact per-kernel byte counts (to confirm which are bandwidth-bound) still need either the ncu
  route or a counts-from-the-model estimate.

## 8. V100-specific losses visible in the boot log

- `mid_chain: device not covered (80 SMs, 98304 B optin smem; need 16, 101376)`: the fused GDN block
  (`src/models/qwen4exp/kernels/mid_chain.cu`, `SMEM_MAX = 101376` in `attn_chain_kernel.cuh`) misses the V100's
  96 KiB opt-in shared memory by **3072 bytes**, so all 36 GDN layers run the unfused chain instead. Whether closing
  that gap pays has to be measured against the kernels it replaces (`gdn_commit_lazy` alone is 2.1 ms/token at T=1).
- `fallback: GDN qkv + z without dense_tc_pair (types 14 / 14 and 8 / 8)`: the tensor-core pair path does not cover
  Q6_K/Q8_0 GDN projections on Volta.
- The AVX1 CPU tier is the only CPU path on this box (no AVX2), already using SSSE3 `maddubs`/`madd` integer dots and
  decode-once-per-window (`src/kernels/cpu/iq_avx1.cpp`). Little room left there.
- `volta_compat.cuh` emulates `mma.sync m16n8k16` and `ldmatrix` with shuffles + FMAs on sm_70 (PTX exposes only
  m8n8k4); the native Volta decode attention uses WMMA instead (`decode_wmma3_kernel` / `decode_884_kernel` in
  `src/kernels/cuda/gqa_attn.cu`; that file is the Qwen3.5 dense path, not this model).

## 9. Switches that already exist for A/B

All off by default; a change that wins replaces the path (CONTRIBUTING, one fast path).

- `BASALT_MULTI_V70=R` (R = 1/2/4, `auto`): V100 multi-column layout. `native_q5_k_multi_v70_kernel` (line 1246) and
  `native_q80_multi_v70_kernel` (1317) only; it applies to Q5_K (and Q8_0 behind `BASALT_Q80_V70`) with ncols > 1. This
  model has no Q5_K weights, so it is a no-op here. On by default only for DeepSeek-V4.1-Flash.
- `BASALT_MULTI_EXACT=0`: for ncols > 1, use llama.cpp's "upstream" multi-column layout (`native_mmvq_multi_kernel`,
  NW/ROWS per width) instead of the exact layout. The exact layout is the default and keeps every column bitwise equal to
  a single-column call; the upstream layout is faster but groups partial sums differently, so a row's result depends on
  its window's width. Q6_K already has a multi-column path in both layouts: `native_q6_k_staged_kernel` (line ~1390,
  exact, short rows) and, with `BASALT_MULTI_EXACT=0`, the generic upstream kernel. So the "Q6_K has no multi layout"
  idea in the first draft was wrong.
- `BASALT_DENSE_MMA=1`: `dense_mmvq` tensor-core variants 21/22 on Volta's `mma.m8n8k4` (`dense_mma_kernel`,
  `src/kernels/cuda/dense_mmvq.cu:576`), off by default. Only routes Q8_0/NVFP4 products (not Q6_K) and only for
  windows of 5+ rows (`src/dense/forward.cpp:89`), and it changes the sampled text (same comment), so it is
  quality-visible and cannot be A/B'd on t/s.
- `BASALT_ATTN_V=1|2|4`: decode attention variants (default 3 = one-pass WMMA; 4 = Volta m8n8k4, 1/2 = two-pass WMMA).
  This one is bit-stable, so a `--spec 0` t/s A/B is valid.
- `BASALT_ATTN_PROMPT`, `BASALT_DENSE_MMVQ_VARIANT`: prompt/MMVQ variants.
- `--pool-workers N`, `--pool-affinity`, `--expert-cache N|auto`, `--vram-reserve-mib`, `--no-pool`,
  `--graph-only`, `--stage-timing`, `--decode-timing`, `--stats`, `--profile` (`src/program/cli/help.cpp`).
  **`--profile`** (`diagnostics().profile`, `flags.cpp:148`) turns on the verifier's GPU stage stamps and the
  `pool multi` report (`verify/profile.cpp`), which prints gate/up, **quantize**, down ms and the achieved **GB/s** of
  the CPU pool. This is the engine's own decomposition of the CPU tier and needs no external profiler.
  Both floor arms are **unusable with this model**: `--gpu-only-full` dies at load with
  `session_replay_full: not captured with post graphs`, and `--no-pool` dies at load with
  `verify: needs the profile-filled VRAM expert tier` (the verify window path cannot run without the VRAM expert
  cache that `--no-pool` removes). So the pure-GPU floor is not directly measurable on this model; use the nsys
  kernel sums minus `dm_combine4`/`wait_flag` as a proxy.

## 10. Profiling kit already on the box (`/home/ai/prof`, outside the repo)

- `run.sh baseline|nsys|nsys-spec|export`: bench and nsys captures at 32K with the serve flags above.
- `analyze.py <sqlite> <window_s>`: busy-percentage timeline, per-kernel totals for the last window, memcpy kinds.
- `decode32k.nsys-rep` / `decode32k_spec8.nsys-rep` and their `.sqlite` exports; `baseline_spec0.log`, `expA/expC` logs,
  engine logs with the `decode timing` lines under `logA/`, `logC/`, `log_*/`.
- Pitfalls: nsys must be the 12.9 one (`/usr/local/cuda-12.9/bin/nsys`, 2025.1.3); the default `/usr/local/bin/nsys` is
  CUDA 13.3 and captures nothing of this binary. The bench spawns the engine, so `--trace-fork-before-exec=true` is
  required. In the 2025.1 sqlite export the kernel name columns hold StringIds ids, not strings. A trace with
  `--cuda-graph-trace=node` shows graph nodes individually.
- `bin/basalt-probe` summary kept at `/home/ai/prof/probe.log` (28 lines); the `--profile` stage lines at
  `/home/ai/prof/prof_s8/engine.log` and `prof_s0`.
- **`ncu`: how to actually use it on this box.** The `ncu` on `$PATH` (`/usr/local/cuda-12.9/bin/ncu`) is only a wrapper
  that resolves to the LATEST installed Nsight Compute, `/opt/nvidia/nsight-compute/2026.2.1`, and **NVIDIA dropped Volta
  (sm_70) support in Nsight Compute 2025.3** — so 2026.2.1 prints `Failed to load Nsight Compute CUDA modules. GPU is not
  supported.` The fix for the version is to invoke the Volta-capable one that CUDA 12.9 already ships:
  `/usr/local/cuda-12.9/nsight-compute-2025.2.1/ncu` (version 2025.2.1, the last release supporting Volta). Verified on a
  tiny `sm_70` kernel: with 2025.2.1 the "unsupported" error goes away.
  The second gate is permission: `/proc/driver/nvidia/params` shows `RmProfilingAdminOnly: 1`, so any profile fails with
  `ERR_NVGPUCTRPERM` (non-admin users cannot read GPU performance counters); there is no passwordless sudo (`sudo -n true`
  fails). To fix it as root:
  `echo 'options nvidia NVreg_RestrictProfilingToAdminUsers=0' > /etc/modprobe.d/nvidia-profiling.conf`, then reload the
  driver (`rmmod nvidia_uvm nvidia_drm nvidia_modeset nvidia && modprobe nvidia`, or reboot) and check
  `grep RmProfilingAdminOnly /proc/driver/nvidia/params` -> `0`. Alternatively run `ncu` itself as root.
  Kernel *timings* do not need any of this: nsys works unprivileged.
  **But even as root, ncu fails on the engine's kernels** with
  `Failed to prepare kernel for profiling` / `An error was reported by the counter measurement library: Unknown Error on
  device 0` (both `--replay-mode kernel` and `application`, with or without a large `--vram-reserve-mib`).
  **Root cause: the engine's own serve watchdog, not ncu.** A trivial `sm_70` kernel profiles fine in every metric set; the
  engine kernels do not, and the engine log shows the real failure:
  `basalt serve: error: no progress for 60 s during a request (decode -1) - stopping the engine`. ncu's device
  serialization deadlocks the engine's spin-wait protocol (the GPU kernels `dm_combine4`/`wait_flag_ge` spin on the CPU
  pool's doorbell, and the pool cannot advance while ncu holds the device), so the host makes no progress and the
  watchdog (`src/program/serve/protocol.cpp:294`, hardcoded 60 s, then `release_gpu_waits` + `abort()`) kills the engine;
  ncu then reports the prepare failure. Two earlier hypotheses were wrong and are recorded so they are not retried:
  (a) permission is fine once `sudo` is used; (b) it is NOT out of VRAM -- `--vram-reserve-mib 16384` (engine used 14.5 GiB,
  ~17 GiB free) still fails identically, and the `NVRM: failed to allocate page table!` in dmesg is a consequence of the
  aborted context, not the cause. Other causes ruled out: no DCGM/`nv-hostengine`/MPS/other-ncu, no
  `/tmp/nvidia/nsight_compute/lock`; the tiny kernel proves the ncu/driver stack works.
  **Workaround attempted and it ALSO deadlocks: the non-serve `generate` path has no watchdog, so ncu does not abort --
  it hangs forever** (verified: engine pinned at 100 % GPU / 32 GiB, no progress, 15+ min; must be killed with
  `sudo pkill -9 -x ncu; sudo pkill -9 -x basalt`). So **ncu kernel replay is ruled out for this engine**, watchdog or
  not: ncu serializes the device and the engine's GPU kernels spin on the CPU pool's doorbell, which the host cannot raise
  while the device is held. `bin/basalt --model MODEL --tokens IDS --max-new N <serve flags>` IS the generate path (no
  `generate` subcommand; `bin/basalt generate` errors `unknown argument: generate`). Do not re-run ncu on the engine.
  The remaining clean route for per-kernel counters would be a standalone bench (needs `-DBUILD_TESTING=ON`; note
  `native_expert_bench` needs a model **GGUF** shard and the box has none, only vocab ggufs). For bandwidth questions the
  synthetic pattern probe (like `/tmp/q6k_probe.cu`) already suffices and needs no profiler.

## 11. Traps for the next session

- Compare `--spec 0` runs, or normalize by the per-window breakdown: with the drafter, T and tok/s move with the text
  (observed T = 3.4 to 5.5 across identical flags), and CPU entries per layer scale with T.
- The CPU pool's entries per layer are what matter, not tok/s: 0.65 entries at T=1, 5.71 entries over 4.21 experts at
  T=4.6, 8.09 entries over 5.85 experts at T=5.5.
- Type counts in the engine help mention "19 expert-pool workers + the host thread". Workers are not pinned and there is
  no NUMA-aware placement; the A/B says pinning does not help, so leave it alone.
- `dm_combine4` is a *gauge* of the CPU tier (it spins and reads mapped host rows). Do not "optimize" it before the CPU
  pool question is settled.
- The first 8K/32K run of a fresh engine process includes cache warming; the second repetition is the steady state.

## 12. Ranked targets and next steps

1. **GPU kernels that are NOT bandwidth-bound, and the CPU-pool waits.** The measured ceiling is 873 GB/s and the Q6_K
   GEMV shape already reaches ~866, so the first session's "Q6_K layout is the bottleneck" is *wrong*. Real targets, from
   section 7: **resident experts at 255-315 GB/s** (3.45 ms; **section 17: the gap is occupancy (211 regs, 1 block/SM),
   not the dequant; `MINB=2` gives -18 % in the kernel, the rest is the IQ2_S decode + `dp4a`**),
   `hc8_*` (2.7 ms / ~290 launches; **sections 15-16: not launch-bound, small-launch-volume-bound,
   and its batched/fused fix is not feasible on V100 -- off the list**),
   `gdn_commit_lazy` (2.1 ms; **section 15: mostly overlapped pool wait, probably hidden**), routing (2.5 ms), QSA (~2 ms),
   plus the waits `dm_combine4` (5.3 ms) and `wait_flag_ge` (2.4 ms) at T=1.
   **ncu is not available** (section 10: it deadlocks the engine, watchdog or not) and neither are nsys GPU metrics
   (unsupported on Volta). So measure with synthetic pattern probes (`/tmp/{bw,q6k,exp}_probe.cu`, any user, no profiler)
   and/or read the kernels; a standalone bench would need `-DBUILD_TESTING=ON` (and a model GGUF for
   `native_expert_bench`, which the box lacks). No-counter fallback: launch count x per-launch weight bytes = achieved
   GB/s.
2. **A/B the existing switches before writing code, but only the bit-stable ones on t/s.** `BASALT_ATTN_V=4` (and 1/2) is
   bit-stable: `--spec 0`, 32K, ABBA against the default (variant 3). `BASALT_DENSE_MMA=1` and `BASALT_MULTI_EXACT=0`
   change the sampled text, so t/s is not comparable across them; measure them with nsys on one kernel (the Q6_K/dense
   product time in a verify window), or normalize by T. `BASALT_MULTI_V70` is a no-op for this model (no Q5_K).
3. **The CPU pool (45 % in serving), about 17-21 GB/s of expert reads.** It is at neither the memory nor the instruction
   ceiling, so first find the limiter. **The engine has its own tuner**: `bin/basalt-probe --model MODEL [-- ENGINE
   FLAGS]` (usage in `src/program/probe_main.cpp:53`) starts the engine, measures each subsystem over conv/struct/prose
   fixtures and prints the machine's rates plus the cold/probe decode speeds (`probe_rates.cpp`, `probe_report.cpp`).
   It was run this session (spec default, 8k ctx, 21.3 GiB experts in RAM). Its summary: **Tesla V100-PCIE-32GB 791 GB/s
   (theoretical peak) | PCIe 11.2 GB/s | RAM 50 GB/s** (host read through the pool at every worker count), cold decode
   prose 74 / conv 86 / struct 110 t/s. It offered **no `--pool-workers` suggestion**, i.e. the auto 20 workers is the
   best it found. So the pool's ~10-17 GB/s is ~1/5 to ~1/3 of the measured 50 GB/s host ceiling: **not host-bandwidth
   bound**.
   Other pool levers:
   (a) SMT — the pool uses only the 20 physical cores (19 workers + host); a memory-latency-bound kernel could use the
   20 hyperthread siblings, but pool.hpp claims it "tracks core count almost exactly" (predicts SMT does NOT help).
   (b) fewer entries, i.e. more experts in VRAM (requantize the dense Q6_K weights to free about 2 GB, or a learned
   placement profile via `--expert-profile-save`). Each 1 % of hit rate is about 0.4 ms per window.
   (c) NUMA was tested earlier and made things worse, but that test also halved the core count; `numactl --interleave=all`
   is still open.
4. Lower priority: close the 3072-byte shared-memory gap so the fused GDN chain runs (section 8), and the GDN
   `dense_tc_pair` fallbacks.

Open questions: the per-kernel DRAM ceiling (ncu — now usable, needs permission); whether a Q6_K multi-column layout wins
at T=1; how much of the expert GPU time is the IQ2_S dequant; whether the pool is latency-bound (SMT A/B); the host-stamp
bug (section 6b).

## 13. Second session (same day): what was added

- **Measured the GPU read ceiling: ~873 GB/s** (16-byte stream) and **~866 GB/s for the Q6_K GEMV access shape** -- so the
  Q6_K pattern is NOT the bottleneck; kernels like the resident experts (254 GB/s) are. The roofline is ~49 % of 873, not
  of the earlier guessed 750-800 (section 7).
- ncu: version fixed (CUDA 12.9 ships the Volta-capable `nsight-compute-2025.2.1`), permission fixed by `sudo`; **but the
  live serve engine cannot be profiled** -- ncu serializes the device, the engine's spin-wait protocol deadlocks and its
  60 s watchdog aborts (section 10). Workaround: the watchdog-free `generate` path (`/home/ai/prof/ncu_gen.sh`, sudo).
- Both floor arms and most A/B switches are dead ends (section 9); `--profile` (6b) shows `copy+combine` is the largest
  serving GPU stage; `bin/basalt-probe` (12.3): host read ceiling 50 GB/s, no better `--pool-workers`. Baselines
  re-confirmed; host-stamp bug in 6b.

## 14. Exact commands used (reproduce)

The bench kit is `/home/ai/prof/{run.sh,analyze.py,exp.sh,exp2.sh,gf.sh,prof.sh,ncu.sh,ncu_gen.sh,ncu_diag.sh}`; logs are
under `/home/ai/prof/`. The serve flags unless noted:
`--resident-experts --ram-reserve-mib 10240 --vram-reserve-mib 700 --ple-io ram --kv int8 --kv-resident 32768 --gpu 0`.

- Baseline raw decode: `bin/basalt-bench --model MODEL --spec 0 -p 32768 --depth-decode 192 --seed 7 -- <flags>`.
- Serving arm: same with `--spec 8` (or the default) and `--depth-decode 128`.
- GPU-timeline stages: add engine flag `--decode-timing --profile` after `--`; read the
  `basalt decode GPU stages (ms/window):` line in `<logs>/engine.log`.
- Machine tuner: `bin/basalt-probe --model MODEL --logs DIR -- <flags>`; summary on stdout, full log in `DIR/engine.log`.
- nsys: `/usr/local/cuda-12.9/bin/nsys profile --trace-fork-before-exec=true --cuda-graph-trace=node -o out -f true
  <bench command>`, then `nsys export --type sqlite`.
- Bandwidth ceiling: `/tmp/bw_probe.cu` (plain stream) and `/tmp/q6k_probe.cu` (Q6_K shape), built with
  `nvcc -arch=sm_70 -O3`; run as any user, no profiler. Gave 873 / 866 GB/s.
- ncu: `/usr/local/cuda-12.9/nsight-compute-2025.2.1/ncu --target-processes all --kernel-name-base demangled
  --kernel-name 'regex:<kernel>.*' --launch-skip N --launch-count 1 --set full <command>`, run under **sudo**. On the
  serve engine it trips the watchdog (section 10); prefer `sudo /home/ai/prof/ncu_gen.sh [kernel]` (generate path).

Two runs are needed for a steady-state number (the first has cache warming).

## 15. Third session: the `hc8_*` and `gdn_commit_lazy` "launches"

The second session ranked these two as "almost certainly latency/launch-bound" structural wins. This session tested that
directly (trace analysis + two synthetic shape probes + one A/B). **The launch-count hypothesis is wrong for both.** The
real picture:

**Launch structure (from `decode32k.sqlite`, 198 T=1 tokens; the whole trace is 62475 ms / 348250 launches).**
- `hc8_down4b` / `hc8_red4b` / `hc8_up4b`: 19206 launches each = **97 hc reads/token** (48 layers x 2 halves + the head
  read) x 3 kernels = **291 launches/token**, 2.68 ms/token total (down 1.081, red 0.537, up 1.060). Mean per kernel:
  down 11.14 us (grid 80 x 672), red 5.54 us (grid 11 x 256 at T=1), up 10.92 us (grid 160 x 256).
- `gdn_commit_lazy`: 9308 launches = **47/token**, nsys sum 2.15 ms/token, mean 45.6 / p50 57.7 us, spread 4.6-519 us.
- **The GPU-side inter-kernel gaps are ~1.0 us** (down->red 1.00, red->up 1.01, q6k->down 0.99, combine->down 1.31,
  all over 19206 samples). So the *dispatch* cost of the 291 launches is about 2 us per read = ~0.19 ms/token, ~7 % of the
  hc8 time. Fusing the three hc kernels is not the win it looked like. (The 46-94 us "gaps" around hc8 in the earlier
  report are the CPU-pool waits, not launch gaps.)

**The hc8 read is already the fastest of its own variants (A/B, new this session).** `hc8_gr.cu` selects the
implementation from the env: default `BASALT_HC8_4B` (the three-kernel 4b read, cc<8) vs `BASALT_HC8_4B=0` (the sliced
read) vs `BASALT_HC8_4B=0 BASALT_HC8_SK=0` (the plain read). They are bit-stable, so t/s A/B is valid. `--spec 0`, 32K,
run 2: **default 54.4, sk 49.7, generic 46.0 t/s** (one A/B pass each; run 1 had the same ordering, 48.2 / 47.3 / 43.3).
The three-kernel path is the right one; there is no free variant here.
The *fused* read (`hc_fused_read`, `src/models/qwen4exp/kernels/hc_fused.cu:1476`) is Blackwell-only: its `dev_info()`
requires `compute capability major == 12` and 99 KiB opt-in smem (`hc_fused.cu:1190`), so on the V100 `dec_hc` is false and
the engine runs the `hc8_gr` fallback. That is why the hc8 kernels appear at all.

**Why the hc8 kernels stick at ~300 GB/s: the shape, not the launch count (new probes).** `/home/ai/prof/hc8_probe.cu`
reproduces the down shape (one 128-column slice per block, 324 rows, int8 + f16 scales, the same `v4_cvt16`). Results:
- the real config (grid 80 x 672): **382 GB/s single-launch**; row-major reading the same volume: 324 GB/s -- so the
  column-slice stride is *not* the problem;
- the **same 3.3 MB launch back-to-back x30 reaches 732 GB/s** (4.81 us/launch) -- the shape can saturate;
- scaling the rows shows the cap is the *volume per launch*: 3.3 MB -> 382, 10 MB -> 516, 33 MB -> 662, 332 MB -> 739
  (row-major 853). A single 3.3 MB kernel cannot reach steady state.
The real `down4b` reads ~3.49 MB in 11.14 us = 313 GB/s and `up4b` ~3.61 MB in 10.92 us = 330 GB/s, i.e. **close to the
single-launch shape cap** (the probe's 9.22 us single-launch includes host submit latency that the engine's graphs avoid, so
the real kernels may be ~1-2 us above the pure pattern). The hc read streams ~690 MB/token (97 x ~7.1 MB) at ~257 GB/s; at the
back-to-back 732 GB/s that would be ~0.94 ms instead of 2.68, so ~1.7 ms/token is on the table -- **but only by making
each launch bigger** (batched halves/layers), which is a data-dependency redesign, not a launch-count fix.

**`gdn_commit_lazy`'s 2.15 ms is mostly overlapped CPU-pool wait, not commit work (new probe).**
`/home/ai/prof/gdn_probe.cu` reproduces the state-commit memory pattern (state [row 128][head 48][col 128] f32, one
(head, 32-col) item per 128-thread block, claimed one at a time, 35 layers = 6720 items = 110 MB read + 110 MB written).
At the kernel's own configuration (grid 80 x 128 threads = 6.2 % occupancy, the `fin_blocks_ = sms` choice): **698 GB/s
r+w, 0.315 ms**. More blocks help only a little (160 -> 773, 640 -> 742). So the shape and the occupancy are *not* the
limiter. The real kernel's commit work is therefore ~0.3-0.5 ms/window; the reported 2.15 ms is dominated by the
`kLazyPfBlocks = 32` blocks that, after committing, run the L2 prefetch and **wait on the pool's `stop` word**
(`verify_kernels.cu:431-475`) -- the same wall interval that `dm_combine4` already reports as the CPU tier. At T=1 the
pool wait per layer (~68 us from the 3.25 ms host-after-ring) exceeds the commit (~6-12 us), so the lazy commit should be
**hidden**. **Consequence: `gdn_commit_lazy` is very likely not a real target, and its nsys sum double-counts the pool
wait; do not put it ahead of the resident experts.** (Its `fin_blocks_`/prefetch could still be A/B'd, but a rebuild is
needed -- there is no env -- and `bin/basalt` is build f9b7dd09 while the tree is now dd2fdc81, so a rebuild would also
pick up the AVX1 CPU-pool change and confound the comparison; build a worktree at f9b7dd09 to test it.)

**Net for this session:** the two "cheap structural wins" are not wins; the hc8 limit is per-launch volume (section 16
shows the batched redesign is not feasible on V100), and the lazy commit is probably already hidden. The ranked target list
is unchanged at the top (resident-expert GEMVs at 255-315 GB/s, and the CPU pool), and hc8 moves from
"latency/launch-bound" to "small-launch volume-bound" and effectively **off** the list. Commands: build the probes with
`nvcc -arch=sm_70 -O3 -o /tmp/<name> /home/ai/prof/<name>.cu`; the hc8 A/B
is `env BASALT_HC8_4B=0  bin/basalt-bench ...` (`BASALT_HC8_SK=0` for the plain path).

## 16. Third session, part 2: can the hc8 read be batched?

The hc8 read is at ~257 GB/s and the card does ~873; the natural idea is to make each launch bigger. This session built a
faithful standalone port of `hc8_down4b_kernel<1>` (`/home/ai/prof/hc8d_probe.cu`) and a cold-DRAM volume sweep
(`/home/ai/prof/hc8b_probe.cu`) to test it. **The batching route is a dead end on V100; the current kernels are at their
per-launch memory floor.** Evidence:

- **The faithful port reproduces the engine and is memory-bound, not compute-bound.** `down4b` port: **9.2 us / 382 GB/s**
  for the 3.53 MB read (engine: 11.14 us). A loads-only variant (no `v4_cvt16`, no `v4_dot16`, no shuffle) is **not faster**
  (10.2 us), and streaming loads (`__ldcs`) are slower (12.3 us). So the int8->float conversion and the dot are entirely
  hidden behind the weight read; there is nothing to win in the arithmetic.
- **The real cap is the per-launch volume (cold DRAM, `/home/ai/prof/hc8b_probe.cu`, 256 MB read once per launch).**
  3 MB -> 439 GB/s, 7 MB -> 589, 32 MB -> 738, 256 MB -> 769; a fit gives **~3.1 us fixed per launch + 731 GB/s marginal**.
  A single 3.5 MB launch cannot reach steady state. L2-resident (same buffer back-to-back) reaches 732 at 3 MB, so an L2
  hit is worth ~1.7x over the cold read.
- **Batching across reads is blocked by data dependencies.** Within a layer the order is hc-attn read -> attention ->
  hc-ffn read -> MoE; across layers, layer L+1's read needs layer L's output. The only axis that batches is the *token*
  count, and the verify window already does it: the same read costs 2.68 ms/token at T=1 but **~0.89 ms/token in the
  serving arm** (spec8 trace: down+red+up = 208.4 ms over ~57 windows x 4.09 tokens). So hc8 is 13.6 % of the T=1 token
  but only ~7 % of the serving token.
- **The one real fused path, `hc_fused_read` (`hc_fused.cu:1476`), cannot run on V100.** It needs sm_90 TMA
  (`cp.async.bulk.tensor.*`, and `BASALT_SM90_ASM` is `__trap()` off sm_90, `volta_compat.cuh:462`) and
  **101376 B of opt-in shared memory** (`hc_fused.cu:1190`) -- V100's max is 98304 B, the same 3072 B gap as the GDN
  `mid_chain` (section 8). It also uses 8-bit tensor-core up slices. A V100 port would be a new kernel, not a flag.
- **L2 prefetch: tested, and it does not pay (this session).** `basalt::volta::bulk_prefetch_l2` is a **no-op on Volta**
  (`volta_compat.cuh:267`), but the plain `prefetch.global.L2` hint (`gu2.cuh:473`) does work. `/home/ai/prof/pf_probe.cu`
  and `pf_probe2.cu` model the read as down (3.3 MB, 80x672) -> red (110 KB, 11x256) -> up (3.3 MB, 160x256) with L2
  flushed between reps. Results:
  - **Prefetching `qu` from the busy down or red kernel is a net LOSS (+1 us/read)**: both kernels are latency/volume-bound
    with no idle bandwidth, so the added prefetch traffic costs more than the up-kernel saving (down +2 us, up -1 us). Pf
    from both = worse still.
  - **Even with the prefetch counted as free, it does not help**: the ceiling (qd+qu both L2-resident, prefetch excluded)
    is 19.4 vs 28.6 us, but qd (3.3) + qu (3.3) = **6.6 MB > the 6 MB L2**, so prefetching `qu` before the down kernel
    lets down's own `qd` read evict it -- up measured 11.3 us prefetched vs 12.3 cold, i.e. within noise. There is no
    window where `qu` can stay resident across the down read.
  So the micro-idea is dead too: hc8 stays **off** the target list.

**Conclusion:** hc8 is a genuine ~13.6 % of the T=1 token / ~7 % of the serving token, but it is already
small-launch-volume-bound, its reads cannot be merged, the fused kernel needs hardware V100 does not have, and the L2
prefetch substitute loses. This leaves the resident-expert GEMVs (255-315 GB/s) and the CPU pool as the top targets,
unchanged.

Probes: `nvcc -arch=sm_70 -O3 -o /tmp/hc8d_probe /home/ai/prof/hc8d_probe.cu` (faithful down4b + loads-only + `__ldcs`);
`nvcc -arch=sm_70 -O3 -o /tmp/hc8b_probe /home/ai/prof/hc8b_probe.cu <grid> <threads>` (cold volume sweep);
`nvcc -arch=sm_70 -O3 -o /tmp/pf_probe2 /home/ai/prof/pf_probe2.cu <reps>` (prefetch placements).

## 17. Fourth session: the resident-expert GEMVs (`native_gu2_kernel`)

Section 7 left the resident experts as the top GPU target: the pattern probe saturates, so the 255-315 GB/s was blamed
on the IQ2_S/IQ4_NL dequant. This session built the authoritative probe (`/home/ai/prof/gu2_probe.cu`) -- it compiles the
engine's own device code with `-DIQ_DEV_ONLY=1` and calls the **real** `native_gu2_kernel`, so there is no porting
error -- and found the real cause is **occupancy, not the dequant**. A one-line launch-bounds change makes the kernel
**18 % faster**.

**The real shapes (from `decode32k.sqlite`, per token).** The gate/up kernel runs 47x a token and the down kernel 48x:
`native_gu2_kernel<22,22,80,1,6>` (5148 launches, IQ2_S), `native_gu2_kernel<18,18,80,1,6>` (4158, IQ3_XXS),
`native_down_multi_kernel<20,true,4>` (8910, IQ4_NL) and `<42,true,4>` (594, Q2_0). `KC = 80` confirms **n_embd 2560**
(the doc's 5120 was wrong), and both gu2 instantiations have **MINB = 1**: the launcher's `gu2_usable(L)` branch
short-circuits every `BASALT_GU2_MINB` choice, so the 2560-value rows were never tunable.

**Root cause: 211 registers, one block an SM.** `ptxas -v` on the real kernel:
`native_gu2_kernel<22,22,80,1,6>` uses **211 registers** and 8192 B smem -> exactly one 256-thread block an SM
(**12.5 % occupancy**), and the 800-block grid is 10 serial waves. The kernel is latency-bound on the smem grid lookups
and their dependent `prmt`/`dp4a` chain. Probe, gy = 10 (10.5 MB a launch, the T=1 shape):

| variant | us | GB/s | note |
|---|---|---|---|
| `gu2<22,22,80,1,6>` (engine) | 42-48 | 218-250 | 211 regs, 1 block/SM |
| **`gu2<22,22,80,2,6>`** | **33.8-37.9** | **277-311** | 128 regs, 2 blocks/SM, 32 B spill |
| `gu2<..,80,3,6>` | 96-106 | ~100 | 80 regs, 264 B spill -> much worse |
| `gu2<..,80,4,6>` | 132-142 | ~75 | 64 regs, 360 B spill |
| `ref_read` / `loadonly` | 18.4-19.5 | 539-569 | the memory floor at this grid/volume |
| `stageonly` (grid staging only) | 8.2 | - | mostly the empty 800-block launch |
| `decodeonly` (`F::load`, no dot) | 26.6 | 394 | decode ALU is ~8 us over the floor |
| full minus decodeonly | ~9 | | the `dp4a` apply chain |

So **the memory access is fine** (a loads-only variant with the *identical* addresses hits the floor), and the gap is
ALU/latency, of which the single biggest fixable piece is the 1-block occupancy. `MINB = 2` wins at every group count
and every entry count (ncols 1/2/4/6: -25 %, -27 %, -26 %, -25 %); only gy = 1 (all 10 routes on one expert) is within
noise. The arithmetic order is unchanged, so the change is **bit-stable**.

**The down kernel is already optimal.** `native_down_multi_kernel<20,..>` at the engine's default (4 blocks an SM via
`BASALT_EXP_LB=3`) gives 22.5 us / 410 GB/s; 1 and 2 blocks an SM give 26.6 us. So the default is right and nothing
changes there.

**Grid staging and a table read are not worth changing.** `stageonly` costs 8.2 us, but in the full kernel the staging
overlaps the weight loads: a decode variant that reads the grid straight from the device table (`table_grid<22>()`,
`__ldg`-cached, no smem/sync) is only **1 us** faster (25.6 vs 26.6). Not worth the invasive signature change.

**Engine confirmation (bit-stable, so this is a valid A/B).** With the change gated behind `BASALT_GU2_80MINB`
(0 = old, 2 = new, default 2 on cc7):
- nsys kernel sums, same binary, `--spec 0 -p 8192 --depth-decode 64`: `native_gu2_kernel` mean **45.4 -> 37.3 us a
  launch (-18 %)**, total 2.33 -> 1.92 ms/token.
- `--profile` GPU stages, `--spec 0` T=1: **VRAM hits 4.15 -> 3.82 ms/window (-8 %)**, total 22.2 -> 21.6 ms/window.
- `basalt-bench --spec 0` best of 5: 51.3 -> 51.9 t/s (+1 t/s, at the noise floor -- the T=1 token is only ~10-12 %
  these kernels, so the end-to-end gain is ~1.6 %, not resolvable in t/s). The `--spec 8` arm is not comparable: T
  varies run to run from drafter nondeterminism (2.95 vs 3.60 here), exactly as section 11 warns.

**Verdict.** The resident-expert GEMV is now **partly** off the target list: the fixable half (occupancy) is fixed for
an 18 % kernel / ~1.6 % T=1 token gain, and the remaining gap to the 539 GB/s single-launch floor is the IQ2_S grid
decode plus the `dp4a` apply chain, which are inherent to the format at T=1 (the memory floor itself is only 539 GB/s
because a 10.5 MB launch cannot reach steady state -- the same small-launch-volume limit as hc8, section 16).

**Change (uncommitted):** `src/kernels/cuda/iq_kernels.cu` -- a `gu2_minb_80()` selection (2 blocks an SM on cc7, else
1, `BASALT_GU2_80MINB` overrides) used by the `gu2_usable(L)` and `GU_MIX` gu2 branches.

Probes: `nvcc -arch=sm_70 -O3 -I/home/ai/lapilli/include -o /tmp/gu2_probe /home/ai/prof/gu2_probe.cu` and run
`/tmp/gu2_probe <groups> <entries> <reps>`. Engine A/B: `bin/basalt-bench --model MODEL --spec 0 -p 32768
--depth-decode 192 --seed 7 -- <serve flags>` under `env BASALT_GU2_80MINB=0` vs unset.
