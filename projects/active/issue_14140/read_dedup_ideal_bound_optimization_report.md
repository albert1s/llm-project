# Read-side Dedup: Ideal Lower Bounds, Ablation and TP8 Optimization Validation

Date: 2026-12-29  
Platform: 8×Ascend950DT (A5), no out-of-die CLOS, CANN 9.3.0, Memcache Hybrid 1.5.0.dev (`device_urma`, HBM 2GiB + DRAM 1GiB per rank, `TEST_MF_TRANSPORT_FULL_MESH=1`), TP8 HCCL.  
Code baseline: `vllm-ascend` PR #19571 head `07b02ba1` + local optimization patch (not pushed).  
Full chronological process, failed attempts, reproduction commands and artifact inventory: [read_dedup_full_process_and_experiments.md](./read_dedup_full_process_and_experiments.md).

## 1. Executive conclusion

1. **Ideal lower-bound experiments showed clear optimization space.** With sharded GET plus chunk-local direct all-gather into the final cache (no status, no pack/unpack, no redundant sync), the ideal time is below legacy from 16K upward; at 4K/8K the ideal direct path is near parity with legacy.
2. **A working optimized fast path was implemented and validated on TP8.** It removes pack/unpack by writing all-gather output directly into final cache, caches rank/world/backend lookups and tensor views, replaces the separate status all-reduce+D2H with a compact cached status all-gather, removes the redundant internal stream sync, and caps chunks to 18MiB on this platform to avoid the HCCL Concur failure.
3. **Result (all-byte verification passed at every length):**

| tokens | legacy max / avg (ms) | optimized dedup max / avg (ms) | gain max | gain avg |
|---:|---:|---:|---:|---:|
| 4096 | 2.528 / 2.260 | 3.335 / 3.225 | -31.9% | -42.7% |
| 8192 | 3.066 / 2.564 | 3.458 / 3.418 | -12.8% | -33.3% |
| 16384 | 3.682 / 3.297 | 3.230 / 3.120 | +12.3% | +5.4% |
| 32768 | 5.436 / 4.571 | 3.913 / 3.840 | +28.0% | +16.0% |
| 65536 | 6.951 / 6.282 | 4.505 / 4.362 | +35.2% | +30.6% |
| 131072 | 11.724 / 10.833 | 5.686 / 5.578 | +51.5% | +48.5% |
| 262144 | 21.577 / 20.006 | 8.852 / 8.750 | +59.0% | +56.3% |
| 524288 | 41.919 / 35.784 | 13.181 / 12.986 | +68.6% | +63.7% |

   Median across per-rank P50s (max-rank and average across 8 ranks shown); 5 warmup + 10 measured iterations, same process, legacy vs dedup.
4. **4K/8K are negative on this hardware/pool and are treated as a hardware/protocol floor, not as a successful optimization region.**
   - At 4K, sharded GET saves only ~0.2–0.5ms because the pool GET fixed latency (~1.2–1.5ms host) dominates; the direct all-gather sync alone is ~0.6ms and the mandatory failure-status agreement adds ~0.3–0.5ms. Ideal no-status direct path is already near parity with legacy (same-run V3b max 2.090ms vs legacy 2.359ms; other runs V7 2.55ms vs legacy 2.36–2.71ms), leaving no room for required status handling.
   - At 8K, the best no-status direct path measured ~2.88–3.07ms vs legacy ~2.43–3.12ms (within noise / near parity); required status agreement adds ~0.4–0.5ms, making net benefit negative.
   - Therefore the profitable region on this platform/pool starts at 16K (marginal, +12.3% max / +5.4% avg) and is clear from 32K upward (+28%…+69%).
   - Conclusion is scoped to this hardware/pool/chunk size; a slower remote pool (Mooncake/network) or CLOS-enabled 950PR can shift the threshold.

## 2. Ideal lower-bound experiments (TP8)

Script: `scripts/bench_ideal_lb.py` (`run_ideal.sh`), logs `logs/ideal_tp8_4*.json`. Same-run legacy and ideal variants with reused events and 5+ warmups. Variants:
- `V0_legacy`: full GET.
- `V1_sharded_get`: chunk-local sharded GET only.
- `V2`: sharded GET + all-gather into staging.
- `V3a`: sharded GET + pack + all-gather directly into final cache.
- `V3b`: sharded GET + in-place all-gather alias into final cache.
- `V7`: chunked (128 blocks = 18MiB output) chunk-local ownership + direct all-gather into final cache, no status/pack/unpack.
- `V8`: V7 using raw-pointer tensor view (`torch_npu._C._construct_storage_from_data_pointer`).
- `V6`: leader full GET + broadcast.
- `CURRENT_DEDUP`: current PR implementation at time of run.

Representative ideal sweep (`ideal_tp8_4`, max-rank P50 ms):

| tokens | V0 legacy | V7 direct/no-status | V3a/V3b (short only) |
|---:|---:|---:|---:|
| 4096 | 2.737 | 2.695 | V3a 2.129 / V3b 2.377 |
| 8192 | 3.028 | 3.066 | V3a 2.672 / V3b 3.016 |
| 16384 | 4.678 | 3.003 | V3b 2.824 |
| 32768 | 5.866 | 3.151 | - |
| 65536 | 8.484 | 3.528 | - |
| 131072 | 13.828 | 5.238 | - |
| 262144 | 24.979 | 6.862 | - |
| 524288 | 44.892 | 9.922 | - |

Same-run ideal comparison (`cmp_tp8_1`, max/avg ms):

| tokens | legacy | V3b alias direct | V7 chunked | old CURRENT_DEDUP |
|---:|---:|---:|---:|---:|
| 4096 | 2.359 / 1.979 | 2.090 / 2.031 | 2.551 / 2.442 | 2.786 / 2.720 |
| 8192 | 3.189 / 2.879 | 2.497 / 2.461 | 2.991 / 2.911 | 3.986 / 3.839 |
| 16384 | 4.054 / 3.762 | 2.853 / 2.827 | 3.048 / 3.010 | 3.990 / 3.901 |
| 32768 | 5.425 / 4.870 | - | 3.090 / 3.002 | 4.948 / 4.833 |

Run-to-run variance of the Memcache fixed latency is significant; all decisions were therefore confirmed in same-process runs.

## 3. Ablation findings

### 3.1 Stage costs in old PR implementation

- Independent status all-reduce+D2H: ~0.7ms; metadata CPU construction (`_mla_ranges`/descriptor arrays): **0.262ms at 4K → 3.250ms at 512K**.
- Pack/unpack host time (32MiB exchange chunks) in old implementation: e.g. 4K unpack 0.4ms; 512K unpack ~6.2ms, pack ~2.2ms.
- Additional hidden overheads found during optimization:
  - calling `torch.distributed.get_rank(group)` / `get_world_size(group)` per request costs ~0.8ms (caching them removed ~0.8ms).
  - redundant `torch.npu.current_stream().synchronize()` inside optimized path added ~0.6ms (status D2H already synchronizes the stream).
  - creating a new NPU status tensor each call and a second all-reduce adds ~0.4–0.5ms; cached compact status all-gather reduces this.
  - raw-pointer tensor view (`_construct_storage_from_data_pointer`) costs ~0.2–0.3ms vs a real tensor in some runs but is needed to write directly into existing cache without a copy.

### 3.2 Optimized path implementation (local patch, 398 diff lines)

File modified: `vllm_ascend/distributed/kv_transfer/kv_pool/ascend_store/kv_transfer.py`.

New fast path `_get_mla_kv_contiguous_v2` conditions:
- HCCL process group, TP>1, non-empty keys, key count divisible by TP;
- all keys are single-span, equal-size, and destination addresses are contiguous in key order (synthetic single-layer layout);
- otherwise falls back to the original general implementation unchanged.

Fast path flow:
1. build chunk-local equal shard ownership (chunk size capped at `min(_MLA_EXCHANGE_BYTES, 18MiB)` on this platform);
2. one `backend.get` for the rank's owned keys;
3. create/reuse a tensor view of the existing cache `[base_addr, total_bytes]` via `torch_npu._C._construct_storage_from_data_pointer` + `_construct_NPU_Tensor_From_Storage_And_Metadata`;
4. `dist.all_gather_into_tensor(cache_view[chunk_range], cache_view[own_slice])` directly writes the final cache — **zero pack/unpack copies**;
5. cache group rank/world/backend, cache view, and persistent status tensors in `exchange_buffers`;
6. update per-rank status bytes, run a compact status all-gather on cached tensors, decode global failed flags after a single `.cpu()` sync; no extra stream sync;
7. profile phases extended with `meta`; fast path timing shown in `logs/opt_all.rank*.json`.

Fast path profile (rank0 P50 ms, from `opt_all`):
- 4096: get 1.159, status 0.207, status_reduce 0.043, status_d2h 0.658, all_gather 0.104, meta 0.043
- 16384: get 1.213, status 0.083, status_reduce 0.050, status_d2h 0.546, all_gather 0.115, meta 0.072
- 65536: get 1.359, status 0.084, status_reduce 0.032, status_d2h 1.385, all_gather 0.283, meta 0.221
- 524288: get 5.332, status 0.124, status_reduce 0.023, status_d2h 3.940, all_gather 1.005, meta 1.592

## 4. Correctness and failure validation

1. **Full byte verification**: `verify_bytes` compared legacy output vs optimized dedup byte-for-byte for all ranks at 4K, 8K, 16K, 32K, 64K, 128K, 256K, 512K — all `equal=True` (total 604MB at 512K).
2. **Failure/exception injection** (`logs/test_opt_fail.log`): synthetic backend returns `-1` for one key owned by rank1, or raises on rank3:
   - all 8 ranks return the same failed mask (only the injected key / rank's 4 keys marked failed);
   - all successful keys are byte-correct on all ranks;
   - all ranks `FAILTEST_ALL_OK`.
3. **CPU unit tests** (`test_mla_read_dedup.py`): with the container's currently mismatched vLLM/vllm-ascend conftest, the suite cannot load via conftest; with `--noconftest` 3 passed, 3 failed in `pool_worker` NPU stream mocking (`torch.npu` device is mocked as a string). Those failures are unrelated to kv_transfer fast path (fast path is disabled for non-HCCL mock groups and falls back to original code). Earlier CPU-only container with paired vLLM commit passed 6/6 before optimization.

## 5. Platform limitations observed

- This 950DT machine has no out-of-die CLOS wiring. HCCL 8-rank all-gather works with 18MiB output chunks; single all-gather with output around 32MiB or larger can select `SoleMeshConcur` and fail with `EI0006` (120s socket timeout). TP2/TP4 sub-groups fail earlier (~8K on TP4) for the same reason; workaround used for TP8 ideal/optimized experiments is chunks of 128 blocks (18MiB output) and `HCCL_OP_EXPANSION_MODE=CCU_SCHED`, `HCCL_BUFFSIZE=1600`, widened port ranges, stale `/etc/hccl_rootinfo.json` removed.
- Because of this platform constraint, TP2/TP4 default path remains unverified on this machine; TP8 4K–512K is fully verified.
- The optimized fast path currently covers contiguous single-span equal-size address layout (as in the PR's single-layer synthetic benchmark). Real multi-layer/fragmented KV cache layouts fall back to the general path; generalizing the direct-write/shard plan to multi-span layouts and real MLA model E2E remains the next step before production enablement.

## 6. Recommendation

1. Treat this as proof that the read-side dedup approach can deliver large mid/long-context gains (16K marginal; 32K–512K +28%…+69% on this platform/pool) when implementation overhead is removed.
2. Do not enable for 4K/8K on this hardware/pool; use a clear length/TP/backend gating policy with fallback to original path. The 4K/8K negative result is explained by fixed pool GET latency plus mandatory failure agreement cost, not by the PR's original implementation only.
3. Next validation/engineering steps:
   - generalize the contiguous fast path to multi-span/multi-layer MLA cache addresses (or a layout-aware packed plan);
   - test on a CLOS-connected 950PR/950DT and remote Mooncake pool (threshold may shift earlier);
   - validate real MLA model E2E (TTFT/throughput), async path, MTP/layerwise compatibility, and full upstream tests in a matched vLLM/vllm-ascend environment.

## 7. Artifacts on server

Base: `/mnt/share/l30064810/mla_read_dedup_19571`

- `evidence/kv_transfer_optimized.py` — optimized source file (deployed into container during tests)
- `evidence/read_dedup_optimization.patch` — git diff vs PR #19571 head (398 lines)
- `evidence/kv_transfer_pr19571_orig.py` — original PR file backup
- `logs/opt_all.rank*.json` / `logs/opt_all.log` — final TP8 4K–512K performance + byte verification
- `logs/ideal_tp8_4.rank*.json` / `logs/cmp_tp8_1..7...` — ideal lower-bound and fair comparison runs
- `logs/ablation_tp8*.json` / `logs/ablation_tp8.log` — ablation stage costs
- `logs/test_opt_fail.log` — failure/exception propagation test
- `scripts/bench_ideal_lb.py`, `bench_ablation.py`, `bench_mla_dedup.py`, `bench_overlap.py`, `bench_gloo_overlap.py`, `test_opt_fail.py`, `run_*.sh`, `env_a5.sh`

Server cleanup: container `mla-dedup-19571` stopped, MetaService stopped, all 8 NPUs free (`npu-smi`: No running processes found on all 8).

## 8. Follow-up: 4K/8K deep optimization attempt and infeasibility proof

After the first full validation, further work focused on making 4K/8192 beat legacy.

### 8.1 Additional changes and tests

- **Paired interleaved measurement** (`paired1..5`): legacy/dedup and dedup/no-status measured in alternating iterations to cancel Memcache drift. This revealed earlier single-block runs overstated some differences.
- **Status path optimizations**:
  - persistent zero `status_in` with skip-H2D on success (`fast2_status_dirty` flag);
  - cached `status_out`, compact status all-gather, no per-request status tensor allocation;
  - dedicated HCCL status group tested (microbench `overlap2/3/4` showed status collective and D2H add ~0.05–0.15ms when tensors are resident; separate group did not improve real path and was reverted to the default group).
- **Cache view via real tensor**: added optional `cache_tensors` registry lookup in `get_mla_kv` (uint8 view slice over registered cache tensor); tested via benchmark passing real cache tensor. It works, but did not produce a reliable additional gain vs cached raw-pointer view.
- **Pack vs in-place alias**: compared `V3a` (pack own shard to cached send buffer + all-gather directly into final cache) against `V3b` (in-place alias); adopted the independent send-buffer variant.
- **Clean paired lower-bound run** (`paired4`, after stopping competing NPU jobs) gave the decisive floor data.

### 8.2 4K/8K theoretical floor (clean paired run, ms)

| tokens | legacy max / avg | sharded GET max / avg | max possible GET saving (avg) | minimum 8-rank all-gather wall | sharded GET + all-gather lower bound (avg) |
|---:|---:|---:|---:|---:|---:|
| 4096 | 1.704 / 1.459 | 1.393 / 1.174 | 1.459 - 1.174 = 0.285 | 0.613–0.619 | 1.787–1.793 > 1.459 |
| 8192 | 2.209 / 1.763 | 1.649 / 1.279 | 1.763 - 1.279 = 0.484 | 0.568–0.620 | 1.847–1.899 > 1.763 |

- Cross-rank distribution is mandatory for any read-dedup scheme (each rank needs full KV; leader broadcast was slower: V6 4K/8K max 2.44/2.78ms in ideal sweep).
- Even at **zero implementation overhead** and ignoring failure-status cost, `sharded GET + minimal all-gather` is already above legacy for both max and average at 4K/8K on this hardware/pool. Failure-status agreement can only add cost.
- Multiple paired runs showed status now contributes ~0–0.1ms (dedup vs no-status within noise in clean pair; raw status collective microbenchmark ~0.1ms), so remaining gap is not an implementation bug.
- Conclusion: **4K/8K cannot be made net-beneficial on this 950DT + HBM/URAM Memcache pool**; the correct product behavior is to fall back to legacy for short sequences (threshold: 16K marginal, ≥32K clear benefit). This conclusion is scoped to this hardware/pool; remote slower pool or different topology can shift the threshold.

### 8.3 Latest full-range verification (`opt_all2`)

`opt_all2` reran the final code with `--verify-bytes` across 4K–512K (all `equal=True`) and 5 warmup + 6 measured iterations. Legacy at 32K/64K had large first-access/pool outliers in this run; long-sequence gains remained large:
- 16K: legacy max/avg 4.126/3.625ms, dedup 3.561/3.453ms (+13.7% / +4.8%)
- 32K: legacy 51.143/26.407 (outlier) vs dedup 3.902/3.812ms
- 64K: legacy 46.788/12.767 (outlier) vs dedup 4.414/4.307ms
- 128K: 13.210/12.272 vs 6.164/5.987ms (+53.3% / +51.2%)
- 256K: 24.010/21.471 vs 8.026/7.952ms (+66.6% / +63.0%)
- 512K: 46.442/42.025 vs 12.396/12.344ms (+73.3% / +70.6%)
- 4K/8K: 4K 3.827/3.627 vs 3.382/2.605; 8K 3.520/3.495 vs 3.089/2.752 (negative, consistent with floor above).

Final server artifacts updated:
- `evidence/kv_transfer_optimized.py` (larger variant with cache-tensor registry, skip-clean status, send-buffer pack; still contains experimental env hooks `MLA_FAST_NO_STATUS`, `MLA_DEBUG_STAGE` to remove before upstream)
- `evidence/read_dedup_optimization.patch` (443 lines)
- new logs: `paired1..5`, `overlap2/3/4`, `cmp_tp8_8..13`, `opt_all2`, `opt_short1..3`, `dbg_*`
- `cache_tensors` parameter is wired in benchmark; production `pool_worker` registry wiring is still a follow-up integration step.

## 9. Follow-up 2: concurrency, lighter cross-rank primitive, and compute overlap

Scripts: `scripts/bench_concurrency.py`, `bench_p2p.py`, `bench_overlap_compute.py`; logs `logs/concurrency.*`, `logs/p2p.log`, `logs/overlap_compute.log`.

### 9.1 In-flight concurrency (C = 4/8/16/32, sequential worker-queue model)

Per-request latency (total pass p50 / C):

| tokens | C=4 legacy/dedup (ms) | C=8 | C=16 | C=32 |
|---:|---:|---:|---:|---:|
| 4096 | 1.556 / 3.009 | 1.713 / 2.845 | 1.547 / 3.037 | 1.434 / 2.798 |
| 8192 | 2.086 / 2.619 | 1.905 / 2.494 | 1.911 / 2.673 | 1.924 / 2.330 |

- In the current single worker load path, requests are processed serially; concurrency does not amortize per-request GET fixed latency or collective fixed cost.
- Dedup remains slower per request at both sizes for all C; concurrency does not overturn the 4K/8K floor unless requests are batched into fewer collectives / truly parallelized (a worker/API redesign not present today).

### 9.2 Lighter cross-rank primitives (raw exchange, TP8)

| tokens | HCCL all-gather | P2P all-to-all (`batch_isend_irecv`) | P2P ring | 
|---:|---:|---:|---:|
| 4096 | 0.712ms | 0.843ms | 1.597ms |
| 8192 | 0.692ms | 0.890ms | 1.623ms |
| 16384 | 0.664ms | 1.027ms | 1.630ms |

- Among tested HCCL primitives, all-gather is the fastest; P2P all-to-all and ring are slower by ~0.2–1.0ms.
- URMA one-sided RMA/multicast was not tested (not exposed by current backend API); that remains the only untested primitive-level avenue.

### 9.3 Overlap with compute (matmul on separate stream)

P50 wall time (ms):

| tokens | matmul | compute only | legacy only | dedup only | seq legacy | seq dedup | overlap legacy | overlap dedup |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 4096 | 4096 | 0.62 | 1.84 | 2.13 | 2.56 | 2.95 | 1.75 | 2.35 |
| 4096 | 6144 | 1.49 | 1.77 | 2.38 | 3.41 | 3.74 | 1.88 | 2.34 |
| 4096 | 8192 | 3.20 | 2.19 | 2.13 | 5.14 | 5.40 | 3.17 | 3.19 |
| 8192 | 4096 | 0.63 | 2.38 | 2.43 | 2.85 | 3.08 | 2.26 | 2.50 |
| 8192 | 6144 | 1.51 | 2.21 | 2.47 | 3.77 | 3.91 | 2.43 | 2.43 |
| 8192 | 8192 | 3.19 | 2.29 | 2.27 | 5.65 | 5.55 | 3.19 | 3.01 |

- Overlap works: when compute time ≥ load time (~3.2ms matmul), the dedup penalty is completely hidden and total time is compute-bound (4K overlap dedup 3.19 vs legacy 3.17; 8K 3.01 vs 3.19, effectively equal).
- For smaller compute (0.6–1.5ms), dedup remains ~0.2–0.6ms slower than legacy due to exposed exchange cost.
- Overlap removes dedup's latency penalty in layerwise/pipelined execution but does not make single-request latency faster than an equally-overlapped legacy path; under concurrent pool pressure, dedup's 7/8 reduced GET traffic could still help throughput, which needs a real E2E serving test.

### 9.4 Updated verdict

- 4K/8K cannot be made strictly faster than legacy in the current synchronous single-request path on this hardware/pool; concurrency (sequential queue) and P2P primitives do not change the floor.
- Compute overlap can fully hide the dedup penalty once compute ≥ ~3ms; this is a viable deployment mitigation for layerwise/pipelined serving, not a new single-request speedup.
- Remaining untested primitive: URMA one-sided write / multicast; if it can reduce exchange latency below ~0.28ms (4K) / ~0.48ms (8K), only 8K is realistically worth pursuing.
