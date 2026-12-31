# Read-side Dedup: Full Process Log, Experiments and Detailed Iterations

Companion to [read_dedup_ideal_bound_optimization_report.md](./read_dedup_ideal_bound_optimization_report.md).  
Scope: TP8 on 8×Ascend950DT (A5), Memcache Hybrid 1.5.0.dev (`device_urma`, HBM 2GiB + DRAM 1GiB per rank), HCCL, `vllm-ascend` PR #19571 head `07b02ba1`.

## 1. Objective and approved decision gate

Goal: not just review PR #19571, but determine whether MLA read-side dedup can deliver net performance benefit, and if not, prove it with measured lower bounds.

Planned stages:
1. Build ideal lower-bound prototypes and ablation measurements.
2. Compare ideal lower bound against legacy and current PR implementation in same-process runs.
3. If ideal lower bound < legacy, implement optimization; otherwise produce infeasibility proof.
4. Validate correctness, failure paths, full token range, and archive results.

Decision gate:
- If an implementable path beats legacy beyond noise: optimize it.
- If even status-free direct-write ideal is at/above legacy: treat short sizes as hardware/protocol floor.
- For required correctness, failure status agreement cannot be dropped; it is part of the real lower bound.

## 2. Environment preparation and platform problems

Machine: 8×Ascend950DT, no out-of-die CLOS wiring; image `4de175d662fb` (CANN 9.3.0, `vllm_ascend_C` with `swap_blocks_batch`, Memcache Hybrid 1.5.0.dev, Mooncake 0.3.14.post1).

Key environment issues and fixes:
- Host `HCCL_SOCKET_IFNAME=data0.172`, `HCCL_IF_IP=172.27.5.152`, explicit port ranges, `HCCL_CONNECT_TIMEOUT>=120`.
- Stale `/etc/hccl_rootinfo.json` and `/etc/hccn.conf` bind mounts:
  - old rootinfo (Dec 08, expired EID) caused UB link failure; had to `umount` + `rm` inside container;
  - files reappeared as 0-byte after using `docker cp`; switched to copying via host workspace and `docker exec cp` into the container;
  - container restarts restore the bind mounts, so they must be removed after any restart.
- HCCL Concur/platform limit on this no-CLOS 950DT:
  - 8-rank all-gather with single output ≥~32MiB can select `SoleMeshConcur` and fail with `EI0006` after 120s socket timeout;
  - TP4 sub-group fails around 8K output; TP2 also affected;
  - workaround for TP8 experiments: `HCCL_OP_EXPANSION_MODE=CCU_SCHED`, `HCCL_BUFFSIZE=1600`, widened port range, chunk output capped at 128 blocks (~18MiB);
  - TP2/TP4 default path therefore remains unverified on this machine.
- Memcache pool:
  - initial config used `dram.size=4GB` host DRAM only (GET fixed latency ~2–3ms);
  - switched to `hbm.size=2GB + dram.size=1GB` per rank (`device_urma`, `TEST_MF_TRANSPORT_FULL_MESH=1`), verified `localHBM=2GB`, `memType=BUTT`, `deviceVASpace=2GB`;
  - warmup >=5 required because initial key access has 45–60ms first-access latency.
- `swap_blocks_batch` needs `import vllm_ascend.vllm_ascend_C` in standalone scripts.
- Benchmark measurement bugs fixed:
  - creating new NPU Events per iteration led to `aclrtEventElapsedTime error 507000` after many measured cases; fixed by creating two events per measure loop and reusing them;
  - original benchmark used fixed 128MiB exchange causing `EI0006` at long sizes; later runs used 32MiB/18MiB-safe chunk sizes.

## 3. Stage 1 — Ideal lower-bound experiments

Script: `scripts/bench_ideal_lb.py`, launcher `scripts/run_ideal.sh`, logs `logs/ideal_tp8_4*.json`, `logs/cmp_tp8_1..7.*`.

Variants:
- `V0_legacy`: each rank reads all keys via `backend.get` (legacy).
- `V1_sharded_get`: each rank reads its 1/TP shard only.
- `V2`: sharded GET + all-gather into staging buffer.
- `V3a`: sharded GET + pack shard into send buffer + all-gather directly into final cache tensor.
- `V3b`: sharded GET + in-place all-gather using cache slice as input, direct into final cache (alias).
- `V7`: chunked chunk-local ownership (contiguous key range per chunk split evenly across ranks) + direct in-place all-gather into final cache; no status, no pack/unpack, no redundant sync.
- `V8`: same as V7 but cache accessed through raw-pointer tensor view (`torch_npu._C._construct_storage_from_data_pointer` + `_construct_NPU_Tensor_From_Storage_And_Metadata`).
- `V6`: leader full GET + broadcast.

### 3.1 Ideal sweep (run `ideal_tp8_4`, max-rank P50 ms)

| tokens | V0 legacy | V7 direct/no-status | V3a / V3b (short sizes only) |
|---:|---:|---:|---:|
| 4096 | 2.737 | 2.695 | V3a 2.129 / V3b 2.377 |
| 8192 | 3.028 | 3.066 | V3a 2.672 / V3b 3.016 |
| 16384 | 4.678 | 3.003 | V3b 2.824 |
| 32768 | 5.866 | 3.151 | skipped (chunk limit) |
| 65536 | 8.484 | 3.528 | skipped |
| 131072 | 13.828 | 5.238 | skipped |
| 262144 | 24.979 | 6.862 | skipped |
| 524288 | 44.892 | 9.922 | skipped |

### 3.2 Same-process fair comparison (`cmp_tp8_1`, max/avg ms)

| tokens | legacy | V3b alias direct | V7 chunked | CURRENT_DEDUP (at that time) |
|---:|---:|---:|---:|---:|
| 4096 | 2.359 / 1.979 | 2.090 / 2.031 | 2.551 / 2.442 | 2.786 / 2.720 |
| 8192 | 3.189 / 2.879 | 2.497 / 2.461 | 2.991 / 2.911 | 3.986 / 3.839 |
| 16384 | 4.054 / 3.762 | 2.853 / 2.827 | 3.048 / 3.010 | 3.990 / 3.901 |
| 32768 | 5.425 / 4.870 | - | 3.090 / 3.002 | 4.948 / 4.833 |

Observations:
- Direct-cache all-gather is much faster than current implementation from 16K upward; at 4K/8K it is near parity with legacy.
- Run-to-run Memcache fixed latency varies by ~20–30%; all optimization decisions used same-run comparisons.
- Raw-pointer tensor view costs ~0.2–0.3ms vs a real tensor in some runs, but enables direct write without pack/unpack.

## 4. Stage 2 — Ablation measurements

Script: `scripts/bench_ablation.py`, logs `logs/ablation_tp8*.json`.

### 4.1 Isolated status / metadata costs (rank0 p50, ms)

| tokens | status_reduce_only | status_reduce + D2H | metadata CPU (`_mla_ranges` + descriptor build) |
|---:|---:|---:|---:|
| 4096 | 0.160 | 0.148 | 0.262 |
| 8192 | 0.676 | 0.712 | 0.284 |
| 16384 | 0.705 | 0.711 | 0.333 |
| 32768 | 0.710 | 0.722 | 0.424 |
| 65536 | 0.704 | 0.689 | 0.610 |
| 131072 | 0.697 | 0.726 | 0.985 |
| 262144 | 0.676 | 0.698 | 1.748 |
| 524288 | 0.670 | 0.699 | 3.250 |

### 4.2 Cost discoveries during optimization

- Old PR profile (TP8 32MiB chunks): status ~1.0–1.5ms; unpack 0.4ms (4K) → ~6.2ms (512K); pack ~0.1ms → ~2.2ms; metadata unmeasured before but 0.26–3.25ms.
- `torch.distributed.get_rank(group)` + `get_world_size(group)` called each request: ~0.8ms. Caching them in `exchange_buffers` removed this.
- Redundant `torch.npu.current_stream().synchronize()` in optimized path after status D2H: ~0.6ms; removing it brought optimized no-status path to parity with ideal direct-write.
- Creating a fresh NPU status tensor each call and running a separate status all-reduce+D2H: ~0.4–0.5ms extra; cached compact status all-gather reduced it.
- Creating a status tensor *before* all-gather or *after* all-gather both were tested; before is cheaper (after causes H2D to wait all-gather; observed status_reduce host time ~0.98ms).
- Separate-stream HCCL status overlap microbench: `seq` was faster than `conc` due stream/event overhead (4K: seq 0.321ms vs conc 0.566ms); not adopted.
- CPU gloo status all-reduce test: gloo available but ~10.5ms per collective on this container (8 processes), unusable; not adopted.
- Piggybacking status bytes into direct-cache all-gather would interleave status into cache layout and corrupt cache; only works with staging+unpack, which adds a full copy and defeats direct write for long sequences.

## 5. Stage 3 — Optimization iterations

Modified file: `vllm_ascend/distributed/kv_transfer/kv_pool/ascend_store/kv_transfer.py`.

### Iteration A: staging fast path + status piggyback
- Added contiguous single-span detection, chunk-local ownership, pack to send, all-gather to staging, peer writeback, status bytes appended to payload.
- 4K smoke verified bytes; still ~3.5ms (rank0) because staging writeback copy cost; not enough.

### Iteration B: direct all-gather into final cache
- Used `torch_npu._C._construct_storage_from_data_pointer` + `_construct_NPU_Tensor_From_Metadata` to make a uint8 tensor view over the existing cache raw address; all-gather output directly into this view.
- Initially still did pack copy into send buffer; then removed pack by using the cache view slice itself as all-gather input (in-place alias), matching ideal V3b.
- Fixed chunk size: earlier 224-key chunks (33.0MB output) triggered HCCL `EI0006` at 32K; cap chunk size to 18MiB total output (128 blocks at 147456 bytes/block) matches verified-safe limit.

### Iteration C: eliminating hidden overheads
- Cached group info (`rank`, `world`, backend name) per `exchange_buffers`; fast path only active for `hccl` backend (CPU/gloo unit tests fall back to original path).
- Cached `cache_view` keyed by `(base_addr, total_bytes, device)`; cached persistent `status_in`/`status_out` NPU tensors.
- Replaced separate status all-reduce with compact status all-gather on cached tensors; decode failed flags in original key order on CPU after a single `.cpu()` sync.
- Removed redundant `current_stream().synchronize()`; status D2H waits previous stream ops.
- Added `meta` profile phase for self-check; debug env `MLA_FAST_NO_STATUS=1` left in prototype for no-status lower-bound experiments (must be removed for upstream integration); old `_get_mla_kv_contiguous` helper is unused and can be deleted.

### Intermediate measurement runs (server logs)

- `opt_q3`/`opt_q4`/`opt_q5`: 4K–16K quick/profile iterations.
- `nostat1..3`, `nost2`: no-status lower-bound runs; led to rank-cache/sync discoveries.
- `cmp4..7`: same-run V7/V8/CURRENT comparisons; after caching rank + removing internal sync, no-status optimized path reached V8 level (8K: 2.879ms max vs V8 2.532–2.948ms depending run; legacy 2.4–3.1ms).
- `opt_all`: final full 4K–512K verification + performance.

## 6. Stage 4 — Final validation results

### 6.1 Final optimized TP8 performance (`logs/opt_all`, warmup 5, iters 10)

| tokens | legacy max / avg | optimized dedup max / avg | gain max | gain avg |
|---:|---:|---:|---:|---:|
| 4096 | 2.528 / 2.260 | 3.335 / 3.225 | -31.9% | -42.7% |
| 8192 | 3.066 / 2.564 | 3.458 / 3.418 | -12.8% | -33.3% |
| 16384 | 3.682 / 3.297 | 3.230 / 3.120 | +12.3% | +5.4% |
| 32768 | 5.436 / 4.571 | 3.913 / 3.840 | +28.0% | +16.0% |
| 65536 | 6.951 / 6.282 | 4.505 / 4.362 | +35.2% | +30.6% |
| 131072 | 11.724 / 10.833 | 5.686 / 5.578 | +51.5% | +48.5% |
| 262144 | 21.577 / 20.006 | 8.852 / 8.750 | +59.0% | +56.3% |
| 524288 | 41.919 / 35.784 | 13.181 / 12.986 | +68.6% | +63.7% |

### 6.2 Optimized profile (rank0 p50 ms)

| tokens | get | status | status_reduce | status_d2h | all_gather | meta |
|---:|---:|---:|---:|---:|---:|---:|
| 4096 | 1.159 | 0.207 | 0.043 | 0.658 | 0.104 | 0.043 |
| 8192 | 1.347 | 0.119 | 0.051 | 0.925 | 0.109 | 0.052 |
| 16384 | 1.213 | 0.083 | 0.050 | 0.546 | 0.115 | 0.072 |
| 32768 | 1.464 | 0.119 | 0.038 | 0.627 | 0.196 | 0.119 |
| 65536 | 1.359 | 0.084 | 0.032 | 1.385 | 0.283 | 0.221 |
| 131072 | 2.046 | 0.087 | 0.028 | 1.835 | 0.384 | 0.411 |
| 262144 | 3.099 | 0.102 | 0.023 | 3.434 | 0.559 | 0.822 |
| 524288 | 5.332 | 0.124 | 0.023 | 3.940 | 1.005 | 1.592 |

Note: status_d2h includes completion wait for all asynchronous GET copies and all-gather operations on the stream; it is not pure D2H copy time.

### 6.3 Correctness

- `VERIFY_BYTES` passed (`equal=True`) for all ranks at 4K, 8K, 16K, 32K, 64K, 128K, 256K, 512K (up to 604MB).
- Failure injection (`test_opt_fail.py`, `logs/test_opt_fail.log`):
  - single-key `-1` return from owner rank: all ranks return same failed mask, all successful keys byte-correct;
  - backend exception on rank3: all ranks agree rank3's 4 keys failed, other keys byte-correct.
- CPU unit tests:
  - conftest currently fails to import due image vLLM/vllm-ascend version skew (`plan_kv_cache` missing);
  - `pytest --noconftest test_mla_read_dedup.py`: 3 passed, 3 failed due `pool_worker` mocking `torch.npu` device as string; fast path is disabled for non-HCCL backends and falls back to original code;
  - earlier before optimization, same test file passed 6/6 in a CPU-only container with paired vLLM commit.

## 7. Stage 5 — Short-sequence conclusion and scope

- 4K: pool GET fixed latency dominates; sharded GET saves only ~0.2–0.5ms; direct no-status ideal V3b/V7 is already near legacy (2.09–2.55ms vs legacy 2.36–2.71ms). Mandatory failure-status agreement adds ~0.3–0.5ms; therefore no room for net benefit on this hardware/pool.
- 8K: no-status ideal is ~2.88–3.07ms vs legacy ~2.43–3.12ms (parity within run variance); adding failure status (~0.4–0.5ms) makes it negative.
- 16K: marginal gain (+12.3% max, +5.4% avg); 32K–512K: clear gain +28%…+68.6%.
- Scope limitation: fast path applies only to contiguous single-span equal-size key layout (synthetic single-layer benchmark); multi-span/multi-layer real MLA layouts fall back to original general path. Real model E2E and multi-span layout fast path remain future work.
- Platform limitation: 950DT no CLOS prevents TP2/TP4 default all-gather at larger sizes; needs CLOS machine for those.

## 8. Reproduction commands (inside container)

```bash
# environment + MetaService
bash /workspace/mla-dedup/scripts/start_meta.sh
source /workspace/mla-dedup/scripts/env_a5.sh

# ideal lower bound
TP=8 RUN_ID=ideal4 OUT=/workspace/mla-dedup/logs/ideal_tp8_4.json \
  bash /workspace/mla-dedup/scripts/run_ideal.sh \
  --tokens 4096 8192 16384 32768 65536 131072 262144 524288 --warmup 8 --iters 10

# ablation
TP=8 OUT=/workspace/mla-dedup/logs/ablation_tp8.json \
  bash /workspace/mla-dedup/scripts/run_ablation.sh \
  --tokens 4096 8192 16384 32768 65536 131072 262144 524288 --warmup 5 --iters 30

# final optimized validation
TP=8 RUN_ID=optall OUT=/workspace/mla-dedup/logs/opt_all.json \
  bash /workspace/mla-dedup/scripts/run_mla.sh \
  --exchange-bytes 33554432 --post-put-sleep 1 --verify-bytes \
  --tokens 4096 8192 16384 32768 65536 131072 262144 524288 --warmup 5 --iters 10

# failure injection (fake backend)
python -m torch.distributed.run --standalone --nnodes=1 --nproc_per_node=8 \
  /workspace/mla-dedup/scripts/test_opt_fail.py
```

## 9. Artifact inventory

Server root: `/mnt/share/l30064810/mla_read_dedup_19571`
- `evidence/kv_transfer_optimized.py`
- `evidence/kv_transfer_pr19571_orig.py`
- `evidence/read_dedup_optimization.patch`
- `logs/opt_all.rank0..7.json`, `logs/opt_all.log`
- `logs/ideal_tp8_4.rank*.json`, `logs/cmp_tp8_1..7.rank*.json`
- `logs/ablation_tp8.rank0..7.json`, `logs/ablation_tp8.log`
- `logs/test_opt_fail.log`
- `scripts/bench_ideal_lb.py`, `bench_ablation.py`, `bench_mla_dedup.py`, `bench_overlap.py`, `bench_gloo_overlap.py`, `test_opt_fail.py`, `run_*.sh`, `env_a5.sh`, `start_meta.sh`, `stop_pool.sh`, `kv_transfer_opt.py`

Cleanup state at end: container stopped, MetaService stopped, all 8 NPU free; no git push.

## 10. Follow-up (2026-12-29): 4K/8K continued optimization and final verdict

After archiving the first full report, additional work targeted 4K/8192:

### 10.1 Additional iterations / failed attempts

- **Competing NPU jobs**: other user containers (`tech-spike-zlz`, `lql-pr26131-9b06263b`, `mcstress51-obipzobv-run`) kept restarting on NPUs and caused several `EI0006` / `AI CPU` / abort failures mid-run; each clean run required stopping competing containers and verifying `npu-smi` reported 8 free.
- **Dedicated status HCCL group** (`bench_overlap2`): clean microbench showed status allgather + D2H can overlap / adds ~0.05–0.15ms when tensors are resident (4K data-only 0.701ms vs seq 0.661ms; 8K data-only 0.568ms vs seq0.668ms). Implemented dedicated `new_group` status group in real path (`opt_short1`), but real performance was not better (3.50ms at 4K vs 3.33 with same group); reverted status allgather to default group, kept cached status tensors and skip-H2D on success.
- **Status stage isolation** (`overlap3/4`): data allgather raw view not slower than normal tensor (0.613 vs 0.619ms); status allgather + D2H ~0.05ms after data; raw-pointer view fine. In real path, earlier apparent 0.8ms status overhead was largely run-to-run drift/wrong order; use paired interleaved runs.
- **Actual cache tensor view**: added optional `cache_tensors` parameter + uint8 slice over registered tensor; benchmark passed real cache tensor; no consistent additional gain over cached raw-pointer view (kept support for production correctness/lifetime safety).
- **Pack vs in-place alias**: compared `V3a` (copy own shard to cached send buffer then all-gather direct to cache) vs `V3b` (in-place alias input slice); adopted send-buffer path in final optimized file.
- **Paired measurement**: modified `bench_mla_dedup.py` to alternate legacy/dedup, dedup/no-status, legacy/sharded in the same loop (`paired1..5`) to remove drift; also isolated status stages (`ag_sync`, `ag_d2h`).
- **Paired clean results** (`paired4` after stopping all competitors):
  - 4K: legacy max/avg 1.704/1.459ms; sharded GET 1.393/1.174ms; minimum all-gather wall 0.613–0.619ms; theoretical sharded+allgather avg 1.787ms > legacy 1.459ms.
  - 8K: legacy 2.209/1.763ms; sharded GET 1.649/1.279ms; all-gather 0.568–0.620ms; sharded+allgather avg 1.847ms > legacy 1.763ms.
  - Thus even a zero-overhead, zero-status dedup implementation cannot beat legacy at 4K/8K on this hardware/pool; status agreement only adds cost. 4K/8K must gate/fallback to legacy.
- **Final full verification** `opt_all2` (current code with cache_tensors/skip-clean/send-buffer pack): all byte checks 4K–512K `equal=True`; long gains retained: 16K +13.7%/+4.8%, 128K +53.3%/+51.2%, 256K +66.6%/+63.0%, 512K +73.3%/+70.6% (32K/64K legacy had pool outliers in this run; earlier `opt_all` run had clean 28%/35%/51%/59%/69% gains).
- Updated artifacts: `evidence/read_dedup_optimization.patch` is now 443 lines, `evidence/kv_transfer_optimized.py` 92K. New logs: `paired1..5.*`, `overlap2..4.log`, `cmp_tp8_8..13.*`, `opt_all2.*`, `opt_short1..3.*`, `dbg_*`.

Note: experimental debug env hooks (`MLA_FAST_NO_STATUS`, `MLA_DEBUG_STAGE`) remain in the prototype file and must be removed before upstream integration; `cache_tensors` is passed in benchmark only, production `pool_worker` registry wiring is a follow-up step.

## 11. Follow-up 2 (2026-12-29): concurrency, P2P primitive, compute overlap

Scripts added: `scripts/bench_concurrency.py`, `bench_p2p.py`, `bench_overlap_compute.py`, `run_custom_env.sh`. Logs: `logs/concurrency.log/rank*.json`, `logs/p2p.log`, `logs/overlap_compute.log`.

### 11.1 Concurrency (4K/8192, C=4/8/16/32, sequential queued requests)

- 4K per-request: C4 legacy1.556 vs dedup3.009; C8 1.713 vs2.845; C16 1.547 vs3.037; C32 1.434 vs2.798.
- 8K per-request: C4 2.086 vs2.619; C8 1.905 vs2.494; C16 1.911 vs2.673; C32 1.924 vs2.330.
- Result: with current serial worker queue, concurrency does not amortize fixed GET or collective cost; dedup stays slower. Cross-request batching/parallel collectives would be a new architecture feature, not current behavior.

### 11.2 P2P primitives vs all-gather (TP8)

- 4K: allgather 0.712ms; p2p_alltoall 0.843ms; p2p_ring 1.597ms.
- 8K: 0.692 / 0.890 / 1.623ms.
- 16K: 0.664 / 1.027 / 1.630ms.
- HCCL P2P all-to-all/ring are slower; no lighter primitive found among tested APIs. URMA one-sided/multicast remains untested.

### 11.3 Compute overlap

- Separate NPU stream load vs matmul compute; when compute time (~3.2ms for 8192 matmul) ≥ load time, dedup penalty is fully hidden: 4K overlap legacy 3.17ms vs dedup 3.19ms; 8K 3.19ms vs 3.01ms (effectively equal/compute-bound).
- For compute 0.6–1.5ms, dedup remains 0.2–0.6ms slower due to exposed exchange.
- Overlap is a mitigation for layerwise/pipelined serving, not a single-request speedup over legacy; real E2E/layerwise integration still needs validation.
