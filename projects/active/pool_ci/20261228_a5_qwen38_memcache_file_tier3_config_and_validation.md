# A5 Qwen3.8-27B MemCache 文件后端三级池化配置与验证结论

- 日期：2026-12-28
- PR：[vllm-project/vllm-ascend#24033](https://github.com/vllm-project/vllm-ascend/pull/24033)（head `9e23837db`）
- 范围：A5 单卡 TP1，`Qwen3.8-27B-w8a8-mxfp8`，MemCache 后端 + UBSIO UnderFS 本地目录文件后端（三级池化）

## 1. 结论摘要

1. Qwen3.8-27B 在 A5 单卡（a5-2 路由）使用 MemCache `device_urma` 数据面调试成功，精度、命中与 A/B 性能通过。
2. 文件后端三级池化已验证成功：
   - **能存**：DRAM 淘汰/异步刷盘的数据写入 UBSIO UnderFS 本地目录，`flush_bytes`、`flush_blobs` 与目录实际文件数与字节数均增长；
   - **能取**：清本地 prefix cache 后 readback 可以从 L3 通过 SSD→DRAM rewarm 恢复，命中 token、答案和 rewarm 指标全部通过，`rewarm_failed_total == 0`。
3. e2e 已有实测通过记录（run 52112562888，job 161146501884）：`1 passed in 915.65s`。
4. nightly 新增 `memcache tier3 store/readback + eviction` 用例，额外断言 `memcache_evict_operations_total` 增量 > 0，尚未完成 nightly CI 验证。
5. PR 范围已收敛为仅 Qwen3.8-27B：删除 DeepSeek 用例/P7 专属改动；e2e 一个、nightly 一个，均使用 MemCache 三级池化后端。

## 2. 三级池化架构

```
HBM KV Cache (vLLM)
        │  AscendStoreConnector / memcache backend / GVA layerwise
        ▼
MemCache DRAM Tier (L2, 16GB)
        │  async flush / DRAM 淘汰
        ▼
UBSIO 内存缓冲 (10GB)
        │  UBSIO UnderFS local file backend
        ▼
UnderFS 本地目录文件 (L3, 可读写目录)
```

- 不依赖块设备；L3 通过 `ubsio.underfs.file_system_type=local` + `ubsio.underfs.root_path` 指到本地目录（测试中为 `tmp_path/underfs`）。
- 淘汰是 DRAM→L3 方向；UnderFS 本地文件后端当前没有按容量的 L3 自动淘汰，因此 nightly 的“三级池化淘汰”断言落在 `memcache_evict_operations_total`（DRAM→L3 淘汰发生）。

## 3. 具体配置

### 3.1 Connector / 调度器

文件：`tests/e2e/pull_request/four_card_a5/pool/test_qwen38_27b_w8a8_mxfp8_memcache_pool.py`

```python
POOL_KV_TRANSFER_CONFIG = {
    "kv_connector": "AscendStoreConnector",
    "kv_role": "kv_both",
    "kv_load_failure_policy": "fail",
    "kv_connector_extra_config": {
        "backend": "memcache",
        "lookup_rpc_port": "1",
        "use_layerwise": True,
        "use_scheduler_lookup": True,
    },
}
```

同时 runner 显式设置：

```python
"tensor_parallel_size": 1,
"distributed_executor_backend": "mp",
```

原因：`use_scheduler_lookup=True` + `mp` executor 让 `MemCacheLayerwiseKVPoolScheduler._wait_for_ssd_prefetch` 生效。请求在 SSD-only key 完成 SSD→DRAM 回温前由调度器挂起等待，避免 worker 拿到不可读 key 导致 `Memcache load preparation failed`。

### 3.2 MemCache MetaService

```python
"meta": {
    "ock.mmc.log_level": "info",
    "ock.mmc.meta_service.metrics_url": f"http://127.0.0.1:{METRICS_PORT}",
    "ock.mmc.storage.prefetch.enabled": True,       # 允许 SSD->DRAM 预取/回温
    "ock.mmc.storage.pending_wait.timeout": 30000,  # 等待回温完成超时 30s
}
```

### 3.3 MemCache LocalService / UBSIO

```python
"local": {
    "ock.mmc.log_level": "info",
    "ock.mmc.local_service.world_size": 256,
    "ock.mmc.local_service.protocol": "device_urma",   # A5 UB 数据面；A3 才是 device_sdma
    "ock.mmc.local_service.dram.size": "16GB",         # L2 DRAM 缓存
    "ock.mmc.local_service.storage.enabled": True,     # 开启 L3
    "ubsio.mem.size_in_gb": 10,                        # UBSIO 内存缓冲 10GB
    "ubsio.underfs.file_system_type": "local",         # 文件后端：本地目录
    "ubsio.underfs.root_path": underfs_root,           # tmp_path/underfs
}
```

### 3.4 环境变量与 CI 预置

- worker 环境（`SingleNodeMemcacheManager.server_envs`）：
  - `MMC_LOCAL_CONFIG_PATH`：`mmc-local.conf`
  - `MMC_META_CONFIG_PATH`：`mmc-meta.conf`，worker 侧 `memcache_meta_prefetch_configured()` 靠它读取 `prefetch.enabled`
- 测试环境：
  - `VLLM_WORKER_MULTIPROC_METHOD=spawn`
  - `ASCEND_LOCAL_COMM_RES={"version":"1.3"}`
  - `TEST_MF_TRANSPORT_FULL_MESH=1`
  - `MF_HYBM_ENABLE_4K_PAGE=1`
  - `PYTORCH_NPU_ALLOC_CONF=expandable_segments:True`
- CI 侧：
  - `tests/e2e/conftest.py`：session autouse fixture 在容器内创建 `/.dockerenv`（同 #28814 / issue #27342）
  - `run_selected_tests.sh`：
    - `ensure_a5_hybm_kernel()`：缺失时 `mfcli kernel install --soc-version A5 --install-for-all` 安装 `libcann_hybm_kernel.json`
    - `ensure_a5_ubsio_runtime()`：在 `/tmp/ubsio-openssl.XXXXXX` 创建 `libcrypto.so` / `libssl.so` symlink 并前置 `LD_LIBRARY_PATH`（放在 `/tmp` 而非 `/__w/_temp`，避免 runner 回收 `/__w/_temp` 失败）
- nightly 用例内自愈：nightly single-node workflow 直接运行 pytest，不经过 `run_selected_tests.sh`，因此 nightly 用例内执行同样三项准备：`/.dockerenv`、`/tmp` libcrypto shim、HYBM kernel 安装。

## 4. 验证设计

### 4.1 e2e：能存能取

文件：`tests/e2e/pull_request/four_card_a5/pool/test_qwen38_27b_w8a8_mxfp8_memcache_pool.py`

1. accuracy 冷写 6K 专用 readback prompt。
2. perf 64K prompt 8×16 压力将旧数据淘汰/刷盘到 UnderFS。
3. 断言能存：`memcache_flush_bytes_total > 0`、`memcache_flush_blobs_total > 0`、UnderFS `files > 0`、`bytes > 0`。
4. 等 `memcache_evict_running == 0`，清本地 prefix cache。
5. readback 断言：`readback_hits` 达到期望（5376）、`answer=8`、`memcache_rewarm_total > 0`、`memcache_rewarm_bytes_total > 0`、`memcache_rewarm_failed_total == 0`。

### 4.2 nightly：能存能取 + 三级池化淘汰

文件：`tests/SIT/cases/features/kv_pool/test_qwen38_27b_w8a8_mxfp8_memcache_a5.py`  
注册：`nightly_config.yaml` → `kv-pool-qwen38-27b-w8a8-mxfp8-memcache-a5`（`linux-a5-1`）

- workload 前记录 `memcache_evict_operations_total`、`memcache_flush_bytes_total` 基线。
- 断言 `memcache_evict_operations_total` 增量 > 0 且 `flush_bytes` 增量 > 0；其余 flush/UnderFS/readback/rewarm 断言同 e2e。
- 原因：MemCache put 后即异步刷盘，仅 `UnderFS bytes > 0` 不能证明淘汰发生。

### 4.3 6K readback prompt 原因

- 64K prompt 回温约 7.2GB，超出 16GB DRAM headroom，产生临时分配失败重试（`rewarm_fail+159`）。
- 6K prompt 约 660MB，可一次装入 headroom，`rewarm_fail+0`。

### 4.4 strict token identity

按 #25595 默认：`run_pool_ab(token_identity=False)`、`run_pool_hit_sequence(check_output=False)`。Qwen memcache e2e 与 mooncake A5 Qwen e2e/nightly 均不显式开启，仅保留答案、命中、rewarm/flush/evict 指标及性能/接受率门禁。

## 5. 实测结果

### 5.1 e2e（MemCache Qwen3.8，a5-2）

- Run：[52112562888](https://github.com/vllm-project/vllm-ascend/actions/runs/52112562888)
- a5-2 job：[161146501884](https://github.com/vllm-project/vllm-ascend/actions/runs/52112562888/job/161146501884) → `success`
- pytest：`1 passed in 915.65s`
- 关键输出：

```text
[kv_pool_acc] case=qwen38_27b_tp1_memcache_file_a5 secret answer=8 tier3 answer=8
[kv_pool_tier3] case=qwen38_27b_tp1_memcache_file_a5 flush_bytes=123994046464 flush_blobs=2255 evictions=2345 files=2257 bytes=124046516224
[kv_pool_tier3] case=qwen38_27b_tp1_memcache_file_a5 readback answer='8' rewarm+12 rewarm_bytes+660209664 ssd_hits+0 dram_hits+0 rewarm_fail+0
[kv_pool_tier3] case=qwen38_27b_tp1_memcache_file_a5 readback_hits=5376 rewarm+12 rewarm_bytes+660209664 ssd_hits+0 answer=8
[kv_pool_ab] leg=A ... throughput=36545.0 delta_throughput=-0.0127 verdict=PASS label=PASS
[kv_pool_ab] leg=B ... throughput=37016.5 delta_throughput=-0.0127 verdict=PASS label=PASS
```

### 5.2 当前 head 状态

- 当前 PR head `9e23837db` 的 e2e run 52207959136 在 `unit-test (vllm@v0.35.0)` 阶段失败，e2e job 被跳过；该失败与本次测试文件变更无直接关系，需 rerun 后补 e2e 结果。
- nightly 新用例待 `/ci nightly kv-pool-qwen38-27b-w8a8-mxfp8-memcache-a5` 验证。

## 6. 关键问题与修复记录

| 问题 | 根因 | 修复 |
|---|---|---|
| worker 初始化死锁 | 容器缺 `/.dockerenv`，DCMI/HIXL fork+exec 卡住（#28814 / #27342） | `tests/e2e/conftest.py` session fixture 补 `/.dockerenv`；nightly 用例内自愈 |
| a5-2 启动报 HYBM kernel 缺失 | 容器缺 `libcann_hybm_kernel.json` | `ensure_a5_hybm_kernel()` / nightly 自愈调用 `mfcli kernel install --soc-version A5` |
| UBSIO `InitUbsIo` 失败（ret 301） | Ubuntu 只有 `libcrypto.so.3`，UBSIO dlopen `libcrypto.so` | `/tmp/ubsio-openssl.*` 建 symlink 并前置 `LD_LIBRARY_PATH` |
| readback load preparation failed | 未开启 prefetch / 调度器没等待 SSD-only key 回温 | 开 `ock.mmc.storage.prefetch.enabled=True`、`pending_wait.timeout=30000`、worker 传 `MMC_META_CONFIG_PATH`、启用 `use_scheduler_lookup=True` + `mp` |
| 64K readback `rewarm_fail=159` | 7.2GB 回温超出 16GB DRAM headroom，临时分配失败重试 | 使用 6K 专用 readback prompt（约 660MB），`rewarm_fail=0` |
| CI job 收尾失败 | symlink 目录建在 `/__w/_temp`，runner 回收 `/__w/_temp` 失败 | symlink 目录改到 `/tmp/ubsio-openssl.XXXXXX` |
