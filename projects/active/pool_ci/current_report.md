# vLLM-Ascend KV Cache 池化看护进展

> 更新时间：2026-12-31 ｜ 范围：A2、A3、A5

## 整体目标

A2/A3/A5 三平台池化看护落地：A2 设置 PR 层看护，A3/A5 设置 PR 层合入门禁与 Nightly 回归；Nightly 按各平台自身看护缺口独立规划。覆盖 memcache/mooncake、bulk/layerwise、DRAM/SSD、单机/PD、多前缀，以及精度/命中/性能三类断言。

## 一句话进展

- **A2**：共 4 条 PR 用例。P12/P13 已随 #21844 于 11.28 合入；P14/P15 由 #29437 承载（A2 双卡 1P1D mooncake：bulk tier2 / layerwise tier3，P/D 关闭本地 prefix cache），CI 验证通过，计划 0104 合入。
- **A3**：PR 7 条 + Nightly 5 条，共 12 条，已全部合入。PR（#22849：P1/P5/P6；#23589，11.30：P3/P10/P11；#24503，12.09：P16）e2e 全 PASS，P10/P11 各有 1 个 lcm block 尾块缺口，属已知正常现象（`[kv_pool_gap]`）；Nightly：#22099（12.03）合入 N3/N7/N12 单机首版，#25289（12.29）合入 N2（GLM-5.3 双节点 128K PD + Mooncake SSD tier3），#28467（12.31）合入 N1（DSV4.1-Flash-w4a8 双节点 PD memcache，layerwise + SSD tier3）。
- **A5**：N16（DSV4.1-Flash DP8×TP1 DSpark mooncake）为 Nightly：tier2 性能用例已随 #29247 合入（`kv-pool-dsv41-flash-mooncake-perf-a5`，12.31）；tier3 SSD 用例由 #29573 承载（`kv-pool-dsv41-flash-dp8-mooncake-ssd-a5`，draft，待合入），SSD 用例 PR 套件已验证通过。两条 Qwen3.8-27B 用例（P9 e2e、N15 nightly）：单卡 TP1 + mooncake 三级池化（HBM→DRAM→SSD），由 #28218 承载：CI e2e 与 nightly 均已通过，tier3 落盘/读回与 MTP 接受率 A/B 校验通过，已合入（12.25）。Nightly 侧：#29170 承载 N5（DSV4.1-Flash 双机 1P1D + mooncake 池，proxy 路径 R1–R4 CI 验证通过）、#29237 承载 N10、#29216 承载 N14，三条待合入；N11 为 Qwen3.8-27B 单卡 TP1 memcache file-tier3 nightly，已随 #24033 于 12.29 合入；Nightly-A5 已接入 nightly harness。

## 关键风险

1. A2：P14/P15（#29437）CI 验证通过，计划 0104 合入；1P1D 使用双卡 a2-2 分区（路由配置随 PR 合入后生效）。
2. A3：N3/N7/N12 已合入单机首版，待首次 nightly 验证，其 layerwise/SSD/MTP/offload 目标口径需后续补齐。
3. A5：HCCL 对 4/2 rank 子组的 dual-link `all_gather` 建链缺陷仍阻塞 mooncake TP2/TP4；Qwen3.8 两条用例为单卡 TP1，不受 2-rank 缺陷阻塞。
4. A5：双机参数面可用；die0 出框 CLOS 不通，默认传输选路需绕过：memcache 用 full-mesh、mooncake 用 HIXL `PEER2PEER`。新 nightly 用例绕开 4/2 rank 缺陷（8 rank 组 DP8×TP1/EP8 或 TP8，或单卡 TP1）。

## 详细进展

### A2 用例

共 4 条，均为 PR 用例：

| 编号    | 层级      | 用例 / 条目                                      | 具体事项                                                                | 验证 / 最新进展                                                                                             | 承载 PR / Issue   | 计划闭环        | 是否合入 |
| ----- | ------- | -------------------------------------------- | ------------------------------------------------------------------- | ----------------------------------------------------------------------------------------------------- | --------------- | ----------- | ---- |
| P12 | PR | `mooncake_bulk_tier2` | Qwen3.8-27B W8A8 / A2 TP2 / mooncake / bulk / tier2 DRAM | 本地：命中 16128；TTFT 1.16x；吞吐 0.86x；PASS。线上：大页穿刺成功，已验证通过 | #21844（已合） | 11.28 | √ |
| P13 | PR | `mooncake_layerwise_tier3` | Qwen3.8-27B W8A8 / A2 TP2 / mooncake / layerwise / tier3（SSD armed） | 本地：命中 16128；TTFT 1.17x；吞吐 0.86x；PASS。线上：大页穿刺成功，已验证通过 | #21844（已合） | 11.28 | √ |
| P14 | PR | `mooncake_1p1d_bulk_tier2` | Qwen3.8-27B W8A8 / A2 双卡 1P1D（TP1+TP1，a2-2）/ mooncake / bulk / tier2 DRAM；P/D 关闭本地 prefix cache | CI 验证通过（#29437） | #29437（待合入） | 0104 | X |
| P15 | PR | `mooncake_1p1d_layerwise_tier3` | Qwen3.8-27B W8A8 / A2 双卡 1P1D（TP1+TP1，a2-2）/ mooncake / layerwise / tier3（SSD 落盘/读回）；P/D 关闭本地 prefix cache | CI 验证通过（#29437） | #29437（待合入） | 0104 | X |

**合入计划**：P12/P13 已由 #21844 于 11.28 合入；P14/P15 由 #29437 承载（A2 双卡 1P1D mooncake：P14 bulk tier2、P15 layerwise tier3），CI 验证通过，计划 0104 合入。

> 本地 TTFT/吞吐均为相对本地 prefix-cache 对照腿的倍数；命中数为 R2/R3 每轮池化命中 token 数。

### A3 用例

共 12 条（PR 7 + Nightly 5）：

| 编号  | 层级      | 用例 / 条目                         | 具体事项                                                             | 验证 / 最新进展                                                                                                                                                                          | 承载 PR / Issue       | 计划闭环     | 是否合入 |
| --- | ------- | ------------------------------- | ---------------------------------------------------------------- | ---------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- | ------------------- | -------- | ---- |
| P1  | PR      | TP4 mooncake layerwise          | DSV4-Flash TP4+EP / MTP1 / mooncake block-key layerwise          | CI E2E 通过，已合入                                                                                                                                                                      | #22849（已合）          | 11.23    | √    |
| P5  | PR      | PP2×TP2 DSpark mooncake         | DSV4-Flash DSpark / PP2×TP2 / mooncake 非 layerwise               | CI E2E 通过，已合入                                                                                                                                                                      | #22849（已合）          | 11.23    | √    |
| P6  | PR      | TP2×PCP2 memcache               | DSV4-Flash DSA-PCP MTP / TP2×PCP2+EP / memcache 非 layerwise      | CI E2E 通过，已合入                                                                                                                                                                      | #22849（已合）          | 11.23    | √    |
| P3  | PR      | DP2×TP2 memcache                | DSV4-Flash DP2×TP2 + DSpark / memcache 非 layerwise               | CI E2E 通过：A/B 命中 32,768/32,768（2 副本 × 16,384），精度/性能 PASS，A/B +24.42%；已随 #23589 合入（11.30） | #23589（已合） | 11.30（已合） | √ |
| P10 | PR      | Qwen3.8-27B PP2×TP2 hybrid      | Qwen3.8-27B PP2×TP2 + MTP / memcache 非 layerwise / align         | CI E2E 通过：hit 15,232（池 checkpoint），本地 16,128，差 1 个 lcm block（已知正常现象，`[kv_pool_gap]` 记录）；纯池 A/B -5.1%~-6.2% | #23589（已合） | 11.30（已合） | √ |
| P11 | PR      | GLM-5.3-Flash dummy TP4         | GLM-5.3-Flash dummy TP4+EP / memcache 非 layerwise / hybrid       | CI E2E 通过：池命中 14,976/16,388=91.4%，本地 16,128，差 1 个 1152 lcm block（`[kv_pool_gap]` 记录）；dummy A/B +240.9%（不作门禁）；test_glm5_3_flash 9 passed | #23589（已合） | 11.30（已合） | √ |
| P16 | PR      | Qwen3.8-27B W8A8 单机 PD pool A/B | Qwen3.8-27B W8A8 / A3 四卡单机 PD 分离（P TP2 + D TP2）/ mooncake 池（MooncakeConnectorV2 layerwise + AscendStore）/ MTP3 / 16K 精度 + 8.9K 性能 | CI E2E 通过并在 a3-4 分组实际执行（`test_qwen38_w8a8_pd_mooncake_pool_ab`，该 part 约 30 min）；A/B 口径：两腿保留本地缓存、每请求 reset P 本地缓存 + D 两侧 reset，`perf_assert_equal_hits` 保证 A 只命中池、B 只命中本地 | #24503（已合，12.09） | 12.09（已合） | √ |
| N1  | Nightly | A3 / DSV4.1-Flash 双节点 PD-DSpark | memcache / layerwise；叠加 SSD；双节点 PD、DSpark、PCP4 | 已随 #28467 合入（12.31）（`test_dsv41_flash_pd_memcache_64k`，nightly job `DeepSeek-V4.1-Flash-w4a8-PD-memcache`：双节点 PD，P DP2×TP2×CP4 / D DP8×TP2，DSpark5，memcache layerwise + SSD tier3 落盘/读回） | #28467（已合，12.31） | 12.31（已合） | √ |
| N2  | Nightly | A3 / GLM-5.3-Flash 双节点 128k PD  | PD MooncakeConnectorV2 layerwise + Mooncake SSD tier3；双节点 PD、TP8/TP2 mismatch、128K、性能 | 已随 #25289 合入（12.29）（`test_glm53_flash_pd_mooncake_128k_ssd`：双节点 PD，P DP2×CP8 / D DP8×TP2；Mooncake SSD offload/prefetch、压力前缀及 tier3 落盘/读回校验；128K/90% prefix）；真实权重 H3 不可由 P11 dummy 替代 | #25289（已合，12.29） | 12.29（已合） | √ |
| N3  | Nightly | A3 / DSV4.1-Flash 单机 DP4×TP4    | memcache / layerwise；叠加 SSD；block-key、多前缀                        | 已随 #22099 合入单机首版（`dsv41-memcache-colocation-64k`：DP4×TP4、memcache 非 layerwise、64K），待首次 nightly 验证；layerwise/SSD/多前缀目标口径待补 | #22099（已合，12.03） | 12.03（首版） | √ |
| N7  | Nightly | A3 / Qwen3.8-27B                | memcache / layerwise；叠加 SSD；hybrid、MTP、align、性能                  | 已随 #22099 合入单机首版（`qwen38-27b-w8a8-memcache-align`：TP2、memcache layerwise、align、无 MTP、64K），待首次 nightly 验证；MTP/SSD 目标口径待补 | #22099（已合，12.03） | 12.03（首版） | √ |
| N12 | Nightly | A3 / DSV4-Flash 单机 DP4×TP4      | mooncake / layerwise；叠加 SSD；DP4×TP4、32K 多前缀、offload              | 已随 #22099 合入单机首版（`dsv4-0731-dp4-mooncake-64k`：DP4×TP4、mooncake 非 layerwise、64K/131K），待首次 nightly 验证；layerwise/offload/多前缀目标口径待补 | #22099（已合，12.03） | 12.03（首版） | √ |

**PR / Issue**：#22849 已合入（P1/P5/P6）；#23589 已合入（11.30，P3/P10/P11）；#24503 已合入（12.09，P16）；#22099 已合入（12.03，N3/N7/N12 单机 nightly 首版）；#25289 已合入（12.29，N2）；#28467 已合入（12.31，N1）。

**未合入原因**：无（A3 12 条已全部合入）；P10/P11 尾块为已知正常现象；N3/N7/N12 首版的 layerwise/SSD/MTP/offload 目标口径待补。

**合入计划**：A3 12 条已全部合入（PR 7 + Nightly 5），闭环。

### A3 Nightly 用例落地记录

- #22099（已合，12.03）：`dsv41-memcache-colocation-64k`（N3）、`dsv4-0731-dp4-mooncake-64k`（N12）、`qwen38-27b-w8a8-memcache-align`（N7）；均待首次 nightly 验证。
- #25289（已合，12.29）：`test_glm53_flash_pd_mooncake_128k_ssd`（N2：GLM-5.3 双节点 PD + Mooncake SSD tier3 + 128K/90% prefix）。
- #28467（已合，12.31）：`test_dsv41_flash_pd_memcache_64k`（N1：DSV4.1-Flash-w4a8 双节点 PD memcache + layerwise/SSD tier3）。

说明：合入版本以当前可跑口径为准（单机 DSV4/DSV4.1 非 layerwise、Qwen 无 MTP、GLM-5.3 双节点 PD + Mooncake SSD tier3）；N3/N7/N12 等首版的 layerwise/SSD/MTP/offload 目标口径按上表另行补齐。

### A5 用例

共 9 条（PR 2 + Nightly 7）：

| 编号  | 层级      | 用例 / 条目                      | 具体事项                                                                                                              | 验证 / 最新进展                                                                                                              | 承载 PR / Issue  | 计划闭环  | 是否合入 |
| --- | ------- | ---------------------------- | ----------------------------------------------------------------------------------------------------------------- | ---------------------------------------------------------------------------------------------------------------------- | -------------- | ----- | ---- |
| P8  | PR      | Qwen3.8-27B 单卡 TP1 memcache file-tier3 | Qwen3.8-27B W8A8-MXFP8 / A5 `a5-2` 单卡 TP1 / memcache（`device_urma`、layerwise、scheduler lookup）+ UBSIO 本地目录文件后端 tier3；`test_qwen38_27b_w8a8_mxfp8_memcache_pool.py` | CI E2E PASS（#24033，run 52112562888）：answer=8、A/B 吞吐 -1.27% PASS（门禁 0.85）；tier3 flush 2257 个 UnderFS 文件、readback answer=8（rewarm +12、failed 0）；已合入（#24033，12.29） | #24033（已合，12.29） | 已合入 | √    |
| P9  | PR      | Qwen3.8-27B 单卡 TP1 mooncake tier3 | Qwen3.8-27B W8A8-MXFP8 / TP1 单卡 / mooncake 三级池化（DRAM 16GB + SSD 96GiB）/ a5-2 runner（2 die = 单卡，TP1 1 rank）；e2e 基线 | CI E2E PASS（#28218，cedc50b84）：tier3 `ssd_bytes=74728823160`、readback 65408 命中/answer=8，吞吐 -2.49% PASS；已合入（#28218，12.25） | #28218（已合，12.25） | 已合入 | √    |
| N5  | Nightly | DSV4.1-Flash 双机 1P1D 池命中 | DSV4.1-Flash-1017 / 双机 1P1D（P/D 各 DP8×TP1）/ mooncake 池（MooncakeHybrid + AscendStore）/ 关闭本地 prefix cache | R1 冷写通过（secret=7391）；R2/R3 hits=16384/16384、load_keys=128、首轮命中；R4 不相交 prompt hits=0；CI（26/27）验证通过（12-06，关闭本地 prefix cache） | #29170（待合入） | 待合入 | X |
| N10 | Nightly | DSV4.1 mooncake 性能           | DSV4.1-Flash-1017 / 8 rank 组 / mooncake；性能 | CI（26/27）验证通过 | #29237（待合入） | 待合入 | X |
| N11 | Nightly | Qwen3.8-27B 单卡 TP1 memcache file-tier3 | Qwen3.8-27B W8A8-MXFP8 / A5 单卡 TP1 / memcache（`device_urma`、layerwise、scheduler lookup）+ UBSIO 本地目录文件后端 tier3；`test_qwen38_27b_w8a8_mxfp8_memcache_a5.py`（`linux-a5-1`） | 已合入（#24033，12.29） | #24033（已合，12.29） | 已合入 | √ |
| N14 | Nightly | GLM-5.3-Flash 单机 TP8         | memcache layerwise + SSD；130K prefix100                                                                         | 池化 memcache layerwise 0/1 通过（full-mesh），mooncake 默认失败、配置 HIXL `PEER2PEER` 后 layerwise 0/1 通过；CI 验证通过 | #29216（待合入） | 待合入 | X |
| N15 | Nightly | Qwen3.8-27B 单卡 TP1 layerwise/MTP | Qwen3.8-27B W8A8-MXFP8 / TP1 单卡 / mooncake 三级池化；layerwise 与 MTP 两变体；a5-2 runner（2 die = 单卡，TP1 1 rank） | #28218 nightly 2 passed（run 51704769754）：layerwise/MTP tier3 `ssd_bytes` 65.5GB/84.7GB、readback 65408、answer=8，吞吐 -0.64%/-1.54% PASS；MTP 接受率 A/B 一致 ratios=[1.0, 1.0, 1.0]（ratio=0.65, bad=0）；已合入（#28218，12.25） | #28218（已合，12.25） | 已合入 | √    |
| N16 | Nightly | DSV4.1 DSpark mooncake       | DSV4.1-Flash-1017 FP8 / DP8×TP1 / DSpark5 / mooncake 非 layerwise / a5-8；tier2 性能 + tier3 SSD（DRAM→SSD 溢出/读回） | tier2 已随 #29247 合入（`kv-pool-dsv41-flash-mooncake-perf-a5`，12.31）；tier3 由 #29573 承载（`kv-pool-dsv41-flash-dp8-mooncake-ssd-a5`，`linux-a5-8`；512MB DRAM/rank，offload-on-evict，25% 水位溢出至本地 SSD，读回由 SSD file-cache 命中且 pool 命中≥半、答案正确）；SSD 用例 PR 套件已验证通过（12-28/12-30），nightly 待验证；#29573 仍 draft，待合入 | #29247（已合，12.31，tier2）；#29573（draft，tier3 补充） | 已合入 | √ |
| N17 | Nightly | GLM-5.3-Flash W8A8 MXFP8 Memcache TP8 | GLM-5.3-Flash-w8a8-mxfp8 / A5 单机 TP8 / MTP5 / memcache 非 layerwise / full-mesh；64K，block 128，cache alignment 1152 | 已随 #29247 合入（12.31）（`test_glm53_flash_w8a8_mxfp8_memcache_a5.py`，job `kv-pool-glm53-flash-w8a8-mxfp8-memcache-a5`，`linux-a5-wlcb-8`）：A/B 精度 answer=7391、R1 冷 miss/R2–R3 命中/R4 隔离、吞吐门限 0.90 均作门禁；nightly 待首次验证 | #29247（已合，12.31） | 12.31（已合） | √ |

**PR / Issue**：#24033 已合入（12.29，P8/N11）；#28218 已合入（12.25，P9/N15）；#29247 已合入（12.31，N16 tier2 + N17）；#29573 承载 N16 tier3 补充（DSV4.1-Flash DP8×TP1 DSpark mooncake SSD nightly，draft）；#29170/#29237/#29216 分别承载 N5/N10/N14。

**未合入原因**：N5/N10/N14 待合入；N16 tier3 补充（#29573）仍为 draft。

**合入计划**：N16 已合入（#29247），tier3 补充（#29573）待合入；N5/N10/N14（#29170/#29237/#29216）待合入；其余 5 条（P8/P9/N11/N15/N17）已合入。