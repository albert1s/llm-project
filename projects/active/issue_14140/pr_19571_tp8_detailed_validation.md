# PR #19571：8 卡（TP8）详细验证记录

> 日期：2026-12-28  
> 机器：195.161.3.51（Kunpeng 950，8×Ascend950DT，SOC `ascend950dt_9582`，驱动 `npu-smi 26.3.0.b082`）  
> 容器：`mla-dedup-19571`，镜像 `4de175d662fb`（vllm-ascend nightly-ci-main-a5-openeuler r402，CANN 9.3.0.P036，torch_npu 2.13.0.post1+dev20261216，memcache_hybrid 1.5.0.dev20261221）  
> 代码：`/vllm-workspace/vllm-ascend` 在容器内直接 `git checkout` PR #19571 head `07b02ba1`（未重新编译，沿用镜像预编译 `vllm_ascend_C*.so`）；配对 vLLM commit `15ed2a49b511`。  
> 原始数据目录：服务器 `/mnt/share/l30064810/mla_read_dedup_19571/logs/`，脚本目录 `/mnt/share/l30064810/mla_read_dedup_19571/scripts/`。

## 1. 结论摘要

1. **8 卡（TP8）功能与字节正确性通过**：Memcache `device_urma`（HBM+DRAM 池）下，4K–512K 全部长度、全部 8 个 rank 的 legacy 与 dedup 写回结果逐字节一致。
2. **8 卡默认路径（128MiB exchange chunk）在本机无法跑过 32K/64K**：在 64K 处 HCCL 触发 `EI0006` socket timeout；将 `_MLA_EXCHANGE_BYTES` 降到 **32MiB** 后可稳定完成 4K–512K。
3. **TP8 稳态收益边界清晰**（max-rank P50，32MiB 交换块）：
   - 4K：`-98.7%`（dedup 明显更慢）
   - 8K：`-72.5%`（明显更慢）
   - 16K：`-3.2%`
   - 32K：`-2.3%`
   - 64K：`+0.4%`（基本持平）
   - 128K：`+15.1%`
   - 256K：`+30.3%`
   - 512K：`+43.5%`
4. **短序列主要成本是固定开销**：TP8 下 `status`（all-reduce + D2H）约 1.0–1.5ms，HCCL all-gather 固定延迟约 0.5ms 设备 / 1.2ms 墙钟，pack/unpack 0.2–6ms；而 4K/8K 的分片 GET 节省只有约 0.4–0.5ms，不足以覆盖固定开销，64K 后才由 GET 节省反超。
5. **Memcache 1.5.0.dev 在 A5 `device_urma` 上存在首次访问延迟**：每个新 key 集合的前 1–4 次完整 GET 会出现约 45–60ms 的额外延迟，之后恢复稳定的 3–4ms；验证时必须使用 ≥5 次 warmup，否则 P50 会被污染。
6. **HCCL/平台限制仍然存在**：本机是 8×Ascend950DT 且无出框 CLOS；2/4 rank 子组大消息 `all_gather` 触发 `AicpuAllGatherSoleMeshConcur` 双链路，第二路依赖 `plane_clos_0` 必挂（此前已定位，见 20261206 文档）；8 rank 大消息也会在某些尺寸触发 `EI0006`，本机通过 32MiB chunk + `CCU_SCHED` 环境规避。

## 2. 环境与关键配置

### 2.1 容器与代码状态

- 容器内 `/vllm-workspace/vllm-ascend`：`07b02ba1b test: cover MLA dedup exclusion guards`，**未重新编译**；
- 独立源码副本（参考）：`/workspace/mla-dedup/code/vllm-ascend`（PR head）、`/workspace/mla-dedup/code/vllm`（配对 commit）；
- 编译扩展：`vllm_ascend_C.cpython-312-aarch64-linux-gnu.so` 保持镜像原文件；基准脚本需要显式 `import vllm_ascend.vllm_ascend_C` 才会注册 `torch.ops._C_ascend.swap_blocks_batch`。

### 2.2 Memcache 池配置（最终验证口径）

`config/mmc-meta.conf`：

```ini
ock.mmc.log_level = info
ock.mmc.meta_service_url = tcp://127.0.0.1:39600
ock.mmc.meta_service.config_store_url = tcp://127.0.0.1:39601
ock.mmc.meta_service.metrics_url = http://127.0.0.1:39602
```

`config/mmc-local.conf`（每个 rank 一个 LocalService；HBM+DRAM）：

```ini
ock.mmc.log_level = info
ock.mmc.log_path = /workspace/mla-dedup/logs/memcache
ock.mmc.meta_service_url = tcp://127.0.0.1:39600
ock.mmc.local_service.config_store_url = tcp://127.0.0.1:39601
ock.mmc.local_service.deployment_mode = in_process
ock.mmc.local_service.world_size = 8
ock.mmc.local_service.protocol = device_urma
ock.mmc.local_service.dram.size = 1GB
ock.mmc.local_service.max.dram.size = 4GB
ock.mmc.local_service.hbm.size = 2GB
ock.mmc.local_service.max.hbm.size = 2GB
ock.mmc.local_service.storage.enabled = false
```

验证日志确认：

```text
role=provider (localDRAM=1073741824, localHBM=2147483648)
Initialize success: deviceId: 0, rankId: 0, rankCount: 8, maxHBMSize: 2147483648, maxDRAMSize: 4294967296, deviceVASpace: 2147483648, hostVASpace: 1073741824, memType: BUTT
```

早期使用的纯 DRAM 4GB 池（`localHBM=0, memType=HOST`）未作为最终结论口径。

### 2.3 HCCL 环境（`scripts/env_a5.sh`）

```bash
export HCCL_SOCKET_IFNAME=data0.172
export HCCL_IF_IP=172.27.5.151
export HCCL_NPU_SOCKET_PORT_RANGE=64000-64600
export HCCL_IF_BASE_PORT=65000
export HCCL_EXEC_TIMEOUT=120
export HCCL_CONNECT_TIMEOUT=120
export HCCL_OP_EXPANSION_MODE=CCU_SCHED
export HCCL_BUFFSIZE=1600
```

容器环境还包括：

```text
ASCEND_LOCAL_COMM_RES={"version":"1.3"}
TEST_MF_TRANSPORT_FULL_MESH=1
MF_HYBM_ENABLE_4K_PAGE=1
PYTORCH_NPU_ALLOC_CONF=expandable_segments:True
```

### 2.4 本机 HCCL 排障要点（重要）

1. **旧 `/etc/hccl_rootinfo.json` 必须移除**：宿主机文件为 12-08 的旧版本（EID `df62`），与当前 URMA 实际 EID（`df68/df6a`）不一致；容器挂载旧文件时大消息建链失败。容器重启会把该挂载恢复，需要重新 `umount + rm`（容器内 `/etc/hccl_rootinfo.json`、`/etc/hccn.conf`）。
2. **`HCCL_CONNECT_TIMEOUT` 合法范围是 [120, 7200]**，设置为 60 会直接报 `EI0001`。
3. **`HCCL_SOCKET_IFNAME=data0.172`、`HCCL_IF_IP=172.27.5.151`** 必须显式设置，否则 HCCL 默认选错网卡导致 socket 超时。
4. **A5 无 CLOS 的 Concur 缺陷**：4/2 rank 子组大消息 `all_gather` 走 `AicpuAllGatherSoleMeshConcur`，第二路依赖 `plane_clos_0` 永久 `CONNECTING`；此前已确认 `HCCL_ALGO` 等环境变量无法绕过（见 `20261206_a5_hccl_4rank_concur_validation.md`）。
5. **8 卡大消息**：默认 128MiB exchange 在 64K（单次 all-gather 输出 75.5MB）出现 `EI0006`；使用 `HCCL_OP_EXPANSION_MODE=CCU_SCHED`、`HCCL_BUFFSIZE=1600`、更宽端口段并将 `_MLA_EXCHANGE_BYTES` 限制为 32MiB 后 4K–512K 全部通过。

## 3. 基准脚本口径与关键修复

测试脚本：`scripts/bench_mla_dedup.py`，启动脚本：`scripts/run_mla.sh`（source `env_a5.sh` + `start_meta.sh`）。

最终稳态口径：

```bash
TP=8 RUN_ID=tp8steady1 \
OUT=/workspace/mla-dedup/logs/mla_tp8_steady1.json \
bash /workspace/mla-dedup/scripts/run_mla.sh \
  --exchange-bytes 33554432 \
  --post-put-sleep 1 \
  --tokens 4096 8192 16384 32768 65536 131072 262144 524288 \
  --warmup 5 --iters 10
```

测试模型：单层合成 MLA，block=128 token，每 token 1152 字节，每 block=147,456 字节；每个 rank 拥有独立 604MB cache tensor（支撑到 512K token），按 shard 分片 PUT 到共享 Memcache 池。

关键修正（避免错误结论）：

1. **显式导入 `vllm_ascend.vllm_ascend_C`**：否则 `torch.ops._C_ascend.swap_blocks_batch` 未注册。
2. **PUT 改为 shard 分片**：最初所有 rank 都 PUT 全量 key，同一 key 被写 8 次；改为每个 rank 仅 PUT 自己负责的 key shard，并在所有 rank 间 `dist.barrier()`。
3. **PUT 后等待 1–2 秒**：Memcache 1.5 在写入后存在短时间状态收敛，sleep 后可消除首读的额外 ~50ms。
4. **warmup 从 2 提高到 5**：每个新 key 集合前 1–4 次完整 GET 会经历约 45–60ms 首次访问延迟；例如 16K 逐迭代实测：
   ```text
   ITERS [45.64, 44.89, 3.33, 3.57, 3.83, 3.14, ...]
   ITERS [40.58, 46.96, 4.32, 4.08, 3.47, 3.78, ...]
   ITERS [56.42, 3.47, 3.54, 3.30, 2.86, 3.51, ...]
   ```
   warmup=5 后全部测量点稳定单调。
5. **交换块限制**：`kv_transfer._MLA_EXCHANGE_BYTES = 33554432`（32MiB，TP8 下每 chunk 4MiB/rank）。

## 4. 正确性结果（全字节对比）

执行：

```bash
TP=8 RUN_ID=tp8bytes2 ... bash scripts/run_mla.sh \
  --exchange-bytes 33554432 --post-put-sleep 1 --verify-bytes \
  --tokens 4096 8192 16384 32768 65536 131072 262144 524288 \
  --warmup 1 --iters 1
```

对每个 token 长度，先向 `ref_cache` 做一次 legacy 全量 GET，再向 `cache` 做一次 dedup `get_mla_kv`，然后逐字节 `torch.equal(cache[:bytes], ref_cache[:bytes])`。

结果：8 个 rank、8 个长度全部 `equal=True`，`EXIT=0`；比对字节数分别为：

| tokens | 比对字节数 |
|---:|---:|
| 4096 | 4,718,592 |
| 8192 | 9,437,184 |
| 16384 | 18,874,368 |
| 32768 | 37,748,736 |
| 65536 | 75,497,472 |
| 131072 | 150,994,944 |
| 262144 | 301,989,888 |
| 524288 | 603,979,776 |

## 5. TP8 稳态性能结果

条件：HBM+DRAM 池、32MiB 交换块、`post-put-sleep=1s`、`warmup=5`、`iters=10`，取 **max-rank P50**；`delta = (legacy - dedup) / legacy`，正数表示 dedup 更快。

| tokens | legacy (ms) | 分片 GET (ms) | dedup (ms) | delta |
|---:|---:|---:|---:|---:|
| 4096 | 2.606 | 2.148 | 5.177 | -98.7% |
| 8192 | 2.974 | 2.558 | 5.131 | -72.5% |
| 16384 | 4.635 | 2.541 | 4.785 | -3.2% |
| 32768 | 5.821 | 2.727 | 5.953 | -2.3% |
| 65536 | 7.692 | 3.237 | 7.659 | +0.4% |
| 131072 | 12.428 | 3.846 | 10.555 | +15.1% |
| 262144 | 23.844 | 4.934 | 16.620 | +30.3% |
| 524288 | 46.131 | 6.563 | 26.083 | +43.5% |

### 5.1 stage profile（rank0 P50，单位 ms）

`status` 包含 `status_reduce + status_d2h`；`all_gather` 为 host enqueue 累计，真实设备完成等待体现在 `stream_wait`/最终同步中。

| tokens | get | status | pack | all_gather | unpack | stream_wait |
|---:|---:|---:|---:|---:|---:|---:|
| 4096 | 1.08 | 1.52 | 0.10 | 0.10 | 0.40 | 0.08 |
| 8192 | 1.30 | 1.17 | 0.11 | 0.11 | 0.42 | 0.09 |
| 16384 | 1.35 | 1.00 | 0.11 | 0.11 | 0.20 | 0.10 |
| 32768 | 1.17 | 1.16 | 0.23 | 0.19 | 0.57 | 0.14 |
| 65536 | 1.87 | 1.14 | 0.38 | 0.32 | 1.19 | 0.20 |
| 131072 | 2.75 | 1.29 | 0.57 | 0.53 | 1.57 | 0.32 |
| 262144 | 3.99 | 1.20 | 0.97 | 0.79 | 2.72 | 1.80 |
| 524288 | 6.41 | 1.17 | 2.19 | 1.68 | 6.19 | 0.40 |

要点：

- `get` 从 1.08ms 增长到 6.41ms，远小于 legacy 全量读取（2.6→46.1ms），说明分片去重确实降低了池读时间；
- 但 4K/8K 时固定 `status`（1.17–1.52ms，其中 D2H 约 0.9–1.0ms）+ all-gather 固定延迟 + pack/unpack 已超过 GET 节省；
- 512K 时 `unpack` 已成为最大单项（6.19ms），`status` 仍约 1.17ms，后续优化空间主要在 unpack/回写和 status D2H。

### 5.2 per-rank legacy P50（ms，8 个 rank）

| tokens | rank0..rank7 legacy P50 |
|---:|---|
| 4096 | 1.90, 2.29, 2.25, 2.61, 1.84, 2.21, 2.38, 2.52 |
| 8192 | 2.34, 2.97, 1.87, 2.75, 2.30, 2.80, 2.55, 2.31 |
| 16384 | 4.14, 4.15, 3.66, 4.20, 3.74, 3.86, 4.64, 4.17 |
| 32768 | 4.60, 5.05, 5.05, 4.92, 4.70, 5.15, 4.47, 5.82 |
| 65536 | 6.89, 7.69, 7.57, 6.94, 7.66, 6.32, 6.77, 7.00 |
| 131072 | 11.47, 12.36, 12.07, 12.11, 12.39, 11.44, 12.43, 12.35 |
| 262144 | 19.18, 21.29, 20.72, 19.62, 23.69, 21.95, 23.84, 21.20 |
| 524288 | 39.38, 45.23, 44.17, 43.22, 39.37, 44.26, 46.13, 40.05 |

## 6. TP8 原始 HCCL / status 本底

命令：`TP=8 bash scripts/run_hccl.sh --tokens 4096 8192 16384 32768 --sizes-mib 1 2 4 --status-bytes 16 32 128 512 2048 4096 --warmup 3 --iters 20`

### 6.1 all-gather（按 token 映射与固定输入）

| case | 输入/rank 字节 | 输出总字节 | total P50 (ms) | device P50 (ms) |
|---|---:|---:|---:|---:|
| tokens=4096 | 589,824 | 4,718,592 | 1.235 | 0.525 |
| tokens=8192 | 1,179,648 | 9,437,184 | 1.202 | 0.491 |
| tokens=16384 | 2,359,296 | 18,874,368 | 1.218 | 0.554 |
| tokens=32768 | 4,718,592 | 37,748,736 | 1.279 | 0.529 |
| fixed 1MiB | 1,048,576 | 8,388,608 | 1.215 | 0.577 |
| fixed 2MiB | 2,097,152 | 16,777,216 | 1.377 | 0.788 |
| fixed 4MiB | 4,194,304 | 33,554,432 | 1.411 | 0.702 |

结论：TP8 下 4.7–37.7MB 输出的 all-gather 设备时间约 0.49–0.55ms，总耗时约 1.2ms，固定延迟占主导；这对小序列不利。

### 6.2 status all-reduce（uint8，MAX）

| 字节数 | total P50 (ms) | device P50 (ms) |
|---:|---:|---:|
| 16 | 0.529 | 0.236 |
| 32 | 0.533 | 0.218 |
| 128 | 0.637 | 0.252 |
| 512 | 1.376 | 0.910 |
| 2048 | 1.149 | 0.450 |
| 4096 | 1.077 | 0.516 |

注意：实际 dedup 的 `status` profile 约 1.0–1.5ms，其中主要部分是 `status_d2h`（约 0.9–1.0ms），而不是 all-reduce 本身；这块是短序列固定开销的重要来源。

## 7. 分析

1. **4K/8K TP8 明显变慢（-98.7% / -72.5%）**：GET 节省仅约 0.4–0.5ms，`status` already 1.2–1.5ms，加上 pack/unpack 与 all-gather，固定开销占主导。与 PR 作者在 950PR 上短序列变慢的结论方向一致，但在本机 HBM/URMA 池 + 32MiB 分块的数值不同。
2. **16K/32K 接近临界（-3.2% / -2.3%）**：GET 节省增到约 2–3ms，但仍略低于 status + 交换/回写增量；优化 `status_d2h` 或减少 unpack（目前 0.2–0.6ms）有翻正空间。
3. **64K 持平、128K+ 稳定收益（+15.1% / +30.3% / +43.5%）**：GET 节省随字节数线性增长，固定开销被摊薄；512K 时 dedup 已比 legacy 快约 20ms。
4. **与作者 950PR 结果的关系**：作者用的是 950PR + CLOS 连线 + Memcache Hybrid 1.3.0 + 默认 128MB 交换块；本机是 950DT + 无 CLOS + Memcache 1.5.0.dev + 32MiB 交换块 + HBM/DRAM 池。方向一致（短序列亏、长序列赢），但阈值从作者约 32K–64K 偏移到本机约 64K–128K，**不能把本机数值直接外推到 950PR，也不能把作者的数值当成 950DT 的预期**。
5. **8 卡验证的收益是干净条件下的**：全字节对拍通过、分片 PUT 与真实写侧语义一致、warmup 足够排除首次访问延迟；但交换块被限制在 32MiB（非默认 128MiB），需要明确标注。

## 8. 未完成项 / 下一步

1. **TP2/TP4 默认路径**：仍受本机 A5 无 CLOS 的 `SoleMeshConcur` 缺陷阻塞；需换 CLOS 已连线的 950PR，或在本机用小块分块 / broadcast / 修正后的 P2P 作为替代路径验证。
2. **8 卡失败路径**：缺少 key、backend 返回非法结果、异常注入的全 rank 一致性验证尚未跑。
3. **8 卡 chunk size 对比**：32MiB 为当前可控最大值；可继续测 16/64MiB（64MiB 可能再次触发 HCCL EI0006）量化分块开销。
4. **真实负载**：真实 MLA 模型（GLM-5.2 / DeepSeek 等）、16K/64K/长上下文、多请求并发、MTP/layerwise/shared-pool 的 8 卡 E2E 还未跑。
5. **优化方向**：
   - 消除 `status_d2h` 固定 ~0.9–1.0ms（合并状态通道/常驻设备端状态/延迟读取）；
   - 降低大序列 `unpack` 6.19ms（合并/直接写入/减少中间 staging）；
   - 减少 Python range/descriptor 构造开销；
   - 评估小块 allgather 的固定开销与 chunk 大小最优值。

## 9. 原始数据与脚本位置

服务器 `/mnt/share/l30064810/mla_read_dedup_19571/`：

- `scripts/bench_mla_dedup.py`：主基准（支持 `--exchange-bytes`、`--post-put-sleep`、`--warmup/--iters`、`--get-only`、`--verify-bytes`、`--write-finish`）
- `scripts/bench_hccl.py`、`scripts/run_hccl.sh`：原始 HCCL/status 微基准
- `scripts/run_mla.sh`、`scripts/env_a5.sh`、`scripts/start_meta.sh`、`scripts/stop_pool.sh`
- `logs/mla_tp8_steady1.log` + `mla_tp8_steady1.rank*.json`：TP8 稳态性能主数据
- `logs/mla_tp8_bytes2.log` + `.rank*.json`：TP8 全字节验证
- `logs/hccl_tp8.rank0.json` + `hccl_tp8_run.log`：TP8 HCCL/status 本底
- `logs/mla_tp8_hbm1.*`、`logs/mla_tp8_clean1.*`、`logs/mla_tp8_chunk32.*`：调参过程数据（warmup 不足/池配置迭代）
- `logs/diag_iter.log`：首次访问延迟逐迭代证据
- `config/mmc-meta.conf`、`config/mmc-local.conf`（HBM+DRAM 版本）、`config/mmc-local.conf.bak`（修改前备份）

## 10. 附录：早期 TP4/TP2 Memcache GET 曲线（非最终口径，仅趋势参考）

> 以下数据采集于最终 HBM+DRAM 池、分片 PUT 和 warmup=5 修正之前（当时为 4GB 纯 DRAM 池、全 rank 全量 PUT、warmup=1/iters=5），存在首次访问/配置偏差，**不作为最终结论**，仅保留作 TP4/TP2 与 TP8 的趋势对照。

| tokens | TP4 legacy | TP4 分片 GET | TP4 节省 | TP2 legacy | TP2 分片 GET | TP2 节省 |
|---:|---:|---:|---:|---:|---:|---:|
| 4096 | 2.737 | 2.117 | 0.620 | 2.423 | 2.226 | 0.197 |
| 8192 | 2.941 | 2.901 | 0.040 | 2.801 | 2.441 | 0.361 |
| 16384 | 4.632 | 3.290 | 1.343 | 4.594 | 2.935 | 1.659 |
| 32768 | 5.401 | 3.325 | 2.076 | 5.123 | 4.000 | 1.124 |
| 65536 | 8.237 | 4.503 | 3.734 | 6.304 | 4.685 | 1.620 |
| 131072 | 15.512 | 5.595 | 9.917 | 9.852 | 6.071 | 3.781 |
| 262144 | 27.382 | 9.303 | 18.079 | 18.706 | 10.264 | 8.442 |

早期另有：TP4/TP2 32MB `broadcast` 可用（约 1.2ms / 1.38ms），P2P 因各 rank 调用顺序不一致未完成（需环形配对实现）；这些为后续绕过 `AllGatherConcur` 提供候选路径。
