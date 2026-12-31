# vLLM-Ascend KV Cache 池化看护进展

> 更新时间：2026-12-31 ｜ 范围：A2、A3、A5

## 整体目标

A2/A3/A5 三平台池化看护落地：A2 设置 PR 层看护，A3/A5 设置 PR 层合入门禁与 Nightly 回归；Nightly 按各平台自身看护缺口独立规划。覆盖 memcache/mooncake、bulk/layerwise、DRAM/SSD、单机/PD、多前缀，以及精度/命中/性能三类断言。

## 一句话进展

- **A2**：共 4 条 PR 用例。P12/P13 已随 #21844 于 11.28 合入；P14/P15 由 #29437 承载（A2 双卡 1P1D mooncake：bulk tier2 / layerwise tier3，P/D 关闭本地 prefix cache），待 CI 验证，预计 0108 合入。
- **A3**：7 条 PR 用例已全部合入（#22849：P1/P5/P6；#23589，11.30：P3/P10/P11；#24503，12.09：P16），e2e 全 PASS；P10/P11 各有 1 个 lcm block 尾块缺口，属已知正常现象（`[kv_pool_gap]`），详见用例表；Nightly-A3 共 6 条（N1/N2/N3/N7/N12/N13）：#22099 已于 12.03 合入 3 条单机 nightly（N3/N7/N12）；N2 由 #25289 承载（GLM-5.3 双节点 128K PD + Mooncake SSD tier3），预计 12.29 合入；#23069 仍承载 N1/N13 两条双节点 PD 128K nightly，待合入。A3 共 13 条，已合入 10/13。
- **A5**：P2（DSV4.1-Flash DP8×TP1 DSpark mooncake）由 #25579（xiapeih628-bit）单独跟踪，a5-8 CI 已 2 passed（pool watch + SSD offload readback），PR 仍为 draft/DIRTY、待合入。两条 Qwen3.8-27B 用例（P9 e2e、N15 nightly）：单卡 TP1 + mooncake 三级池化（HBM→DRAM→SSD），由 #28218 承载：CI e2e 与 nightly 均已通过，tier3 落盘/读回与 MTP 接受率 A/B 校验通过，已合入（12.25）。Nightly 侧：#29170 承载 N5（DSV4.1-Flash 双机 1P1D + mooncake 池，proxy 路径 R1–R4 CI 验证通过）、#29237 承载 N10、#29216 承载 N14，三条待合入；N11 为 Qwen3.8-27B 单卡 TP1 memcache file-tier3 nightly，已随 #24033 于 12.29 合入；Nightly-A5 已接入 nightly harness。

## 关键风险

1. A2：P14/P15（#29437）待 CI 验证；1P1D 使用双卡 a2-2 分区（路由配置随 PR 合入后生效）。
2. A3 Nightly 6 条中，N3/N7/N12 已随 #22099 合入首版，尚无 nightly 结果；N2 由 #25289 承载，目标为 GLM-5.3 双节点 PD + Mooncake SSD tier3，预计 12.29 合入；N1/N13 随 #23069 待合入；N3/N7/N12 的 layerwise/SSD/MTP/offload 等目标口径仍需后续补齐。
3. A5：HCCL 对 4/2 rank 子组的 dual-link `all_gather` 建链缺陷仍阻塞 mooncake TP2/TP4；Qwen3.8 两条用例为单卡 TP1，不受 2-rank 缺陷阻塞。
4. A5：双机参数面可用；但 die0 的出框 CLOS（超平面）不通，默认传输选路仍需绕过：memcache 用 full-mesh、mooncake 用 HIXL `PEER2PEER`。两个旧症状各有独立根因——mooncake `-800` 是容器内 `hccn_tool` 不可用（runbook 4.1），memcache `register_buffer` 挂起是 MetaService rank 域污染 / `device_urma` 单机选路不成立（runbook 8.8），不是"超平面不通"。新 nightly 用例绕开 4/2 rank 缺陷（8 rank 组 DP8×TP1/EP8 或 TP8，或单卡 TP1）。

## 详细进展

### A2 用例

共 4 条，均为 PR 用例：

| 编号    | 层级      | 用例 / 条目                                      | 具体事项                                                                | 验证 / 最新进展                                                                                             | 承载 PR / Issue   | 计划闭环        | 是否合入 |
| ----- | ------- | -------------------------------------------- | ------------------------------------------------------------------- | ----------------------------------------------------------------------------------------------------- | --------------- | ----------- | ---- |
| P12 | PR | `mooncake_bulk_tier2` | Qwen3.8-27B W8A8 / A2 TP2 / mooncake / bulk / tier2 DRAM | 本地：命中 16128；TTFT 1.16x；吞吐 0.86x；PASS。线上：大页穿刺成功，已验证通过 | #21844（已合） | 11.28 | √ |
| P13 | PR | `mooncake_layerwise_tier3` | Qwen3.8-27B W8A8 / A2 TP2 / mooncake / layerwise / tier3（SSD armed） | 本地：命中 16128；TTFT 1.17x；吞吐 0.86x；PASS。线上：大页穿刺成功，已验证通过 | #21844（已合） | 11.28 | √ |
| P14 | PR | `mooncake_1p1d_bulk_tier2` | Qwen3.8-27B W8A8 / A2 双卡 1P1D（TP1+TP1，a2-2）/ mooncake / bulk / tier2 DRAM；P/D 关闭本地 prefix cache | CI：待验证（#29437） | #29437（待合入） | 0108 | X |
| P15 | PR | `mooncake_1p1d_layerwise_tier3` | Qwen3.8-27B W8A8 / A2 双卡 1P1D（TP1+TP1，a2-2）/ mooncake / layerwise / tier3（SSD 落盘/读回）；P/D 关闭本地 prefix cache | CI：待验证（#29437） | #29437（待合入） | 0108 | X |

**合入计划**：P12/P13 已由 #21844 于 11.28 合入；P14/P15 由 #29437 承载（A2 双卡 1P1D mooncake：P14 bulk tier2、P15 layerwise tier3），待 CI 验证后合入。

> 本地 TTFT/吞吐均为相对本地 prefix-cache 对照腿的倍数；命中数为 R2/R3 每轮池化命中 token 数。

### A3 用例

共 13 条（PR 7 + Nightly 6）：

| 编号  | 层级      | 用例 / 条目                         | 具体事项                                                             | 验证 / 最新进展                                                                                                                                                                          | 承载 PR / Issue       | 计划闭环     | 是否合入 |
| --- | ------- | ------------------------------- | ---------------------------------------------------------------- | ---------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- | ------------------- | -------- | ---- |
| P1  | PR      | TP4 mooncake layerwise          | DSV4-Flash TP4+EP / MTP1 / mooncake block-key layerwise          | CI E2E 通过，已合入                                                                                                                                                                      | #22849（已合）          | 11.23    | √    |
| P5  | PR      | PP2×TP2 DSpark mooncake         | DSV4-Flash DSpark / PP2×TP2 / mooncake 非 layerwise               | CI E2E 通过，已合入                                                                                                                                                                      | #22849（已合）          | 11.23    | √    |
| P6  | PR      | TP2×PCP2 memcache               | DSV4-Flash DSA-PCP MTP / TP2×PCP2+EP / memcache 非 layerwise      | CI E2E 通过，已合入                                                                                                                                                                      | #22849（已合）          | 11.23    | √    |
| P3  | PR      | DP2×TP2 memcache                | DSV4-Flash DP2×TP2 + DSpark / memcache 非 layerwise               | CI E2E 通过：A/B 命中 32,768/32,768（2 副本 × 16,384），精度/性能 PASS，A/B +24.42%；已随 #23589 合入（11.30） | #23589（已合） | 11.30（已合） | √ |
| P10 | PR      | Qwen3.8-27B PP2×TP2 hybrid      | Qwen3.8-27B PP2×TP2 + MTP / memcache 非 layerwise / align         | CI E2E 通过：hit 15,232（池 checkpoint），本地 16,128，差 1 个 lcm block（已知正常现象，`[kv_pool_gap]` 记录）；纯池 A/B -5.1%~-6.2%（计时两波 external 均 129,024），旧 0.9763 为混合口径作废 | #23589（已合） | 11.30（已合）；尾块为已知正常现象 | √ |
| P11 | PR      | GLM-5.3-Flash dummy TP4         | GLM-5.3-Flash dummy TP4+EP / memcache 非 layerwise / hybrid       | CI E2E 通过：池命中 14,976/16,388=91.4%，本地 16,128，差 1 个 1152 lcm block（`[kv_pool_gap]` 记录）；dummy A/B +240.9%（计时两波 external 均 165,888，不作门禁），旧 +2.401 为混合口径作废；test_glm5_3_flash 9 passed | #23589（已合） | 11.30（已合） | √ |
| P16 | PR      | Qwen3.8-27B W8A8 单机 PD pool A/B | Qwen3.8-27B W8A8 / A3 四卡单机 PD 分离（P TP2 + D TP2）/ mooncake 池（MooncakeConnectorV2 layerwise + AscendStore）/ MTP3 / 16K 精度 + 8.9K 性能 | CI E2E 通过并在 a3-4 分组实际执行（`test_qwen38_w8a8_pd_mooncake_pool_ab`，该 part 约 30 min）；A/B 口径：两腿保留本地缓存、每请求 reset P 本地缓存 + D 两侧 reset，`perf_assert_equal_hits` 保证 A 只命中池、B 只命中本地 | #24503（已合，12.09） | 12.09（已合） | √ |
| N1  | Nightly | A3 / DSV4.1-Flash 双节点 PD-DSpark | memcache / layerwise；叠加 SSD；双节点 PD、DSpark、PCP4（当前见证为非 layerwise） | 已随 #23069 提交（`dsv41-pd-memcache-128k`：P DP4×CP4 / D DP16、DSpark、memcache、128K），待 CI/合入；此前 #23112 已取得非 layerwise 见证：P 侧 CP4 池写读、HIXL 与 P 侧复用，D 侧不加载；layerwise 口径待补 | #23069（已提交，待合入）；前置 #23112（已合） | 12.07 | X    |
| N2  | Nightly | A3 / GLM-5.3-Flash 双节点 128k PD  | PD MooncakeConnectorV2 layerwise + Mooncake SSD tier3；双节点 PD、TP8/TP2 mismatch、128K、性能 | 已随 #25289 提交（`test_glm53_flash_pd_mooncake_128k_ssd`：双节点 PD，P DP2×CP8 / D DP8×TP2；Mooncake SSD offload/prefetch、压力前缀及 tier3 落盘/读回校验；128K/90% prefix），待合入；真实权重 H3 不可由 P11 dummy 替代 | #25289（已提交，待合入） | 12.29 | X |
| N3  | Nightly | A3 / DSV4.1-Flash 单机 DP4×TP4    | memcache / layerwise；叠加 SSD；block-key、多前缀                        | 已随 #22099 合入单机首版（`dsv41-memcache-colocation-64k`：DP4×TP4、memcache 非 layerwise、64K），待首次 nightly 验证；layerwise/SSD/多前缀目标口径待补 | #22099（已合，12.03） | 12.03（首版） | √ |
| N7  | Nightly | A3 / Qwen3.8-27B                | memcache / layerwise；叠加 SSD；hybrid、MTP、align、性能                  | 已随 #22099 合入单机首版（`qwen38-27b-w8a8-memcache-align`：TP2、memcache layerwise、align、无 MTP、64K），待首次 nightly 验证；MTP/SSD 目标口径待补 | #22099（已合，12.03） | 12.03（首版） | √ |
| N12 | Nightly | A3 / DSV4-Flash 单机 DP4×TP4      | mooncake / layerwise；叠加 SSD；DP4×TP4、32K 多前缀、offload              | 已随 #22099 合入单机首版（`dsv4-0731-dp4-mooncake-64k`：DP4×TP4、mooncake 非 layerwise、64K/131K），待首次 nightly 验证；layerwise/offload/多前缀目标口径待补 | #22099（已合，12.03） | 12.03（首版） | √ |
| N13 | Nightly | A3 / DSV4.1-Flash 双节点 PD        | mooncake / layerwise；叠加 SSD；双节点 PD、PCP4/TP2、HIXL                 | 已随 #23069 提交（`dsv41-pd-mooncake-128k`：双节点 PD、mooncake、128K），待 CI/合入；HIXL 跨节点传输、P 侧复用、D 侧不加载、lcm 精确命中与 H3/R4 均按目标口径验证 | #23069（已提交，待合入） | 12.07 | X    |

**PR / Issue**：#22849 已合入（P1/P5/P6）；#23589 已合入（11.30，P3/P10/P11）；#24503 已合入（12.09，P16）；#22099 已合入（12.03，N3/N7/N12 单机 nightly 首版）；#25289 已提交（N2，GLM-5.3 双节点 PD + Mooncake SSD tier3），预计 12.29 合入；#23069 已提交（N1/N13 双节点 PD 128K nightly），待合入；#23112 仍为 N1 前置（已合入）。

**未合入原因**：A3 PR 7 条已全部合入；P10/P11 尾块为已知正常现象。N2 随 #25289 待合入，预计 12.29 合入；N1/N13 随 #23069 待合入；N3/N7/N12 已合入首版，layerwise/SSD/MTP/offload 目标口径待补。

**合入计划**：A3 共 13 条（PR 7 + Nightly 6）。截至 2026-12-26 已合入 10/13（PR 7 + #22099 单机 3）；N2 由 #25289 承载，预计 12.29 合入；N1/N13 随 #23069 待合入，达成 13/13 即可闭环，不降低判据。

### A3 Nightly 用例落地记录

- #22099（已合，12.03）：`dsv41-memcache-colocation-64k`（N3）、`dsv4-0731-dp4-mooncake-64k`（N12）、`qwen38-27b-w8a8-memcache-align`（N7）；均待首次 nightly 验证。
- #23069（已提交，11.24；待合入）：`dsv41-pd-memcache-128k`（N1）、`dsv41-pd-mooncake-128k`（N13）。
- #25289（已提交，预计 12.29 合入）：`test_glm53_flash_pd_mooncake_128k_ssd`（N2：GLM-5.3 双节点 PD + Mooncake SSD tier3 + 128K/90% prefix）。

说明：合入/提交版本以当前可跑口径为准（单机 DSV4/DSV4.1 非 layerwise、Qwen 无 MTP、DSV4.1 双节点 mooncake store 非 layerwise、GLM-5.3 双节点 PD + Mooncake SSD tier3）；N3/N7/N12 等首版的 layerwise/SSD/MTP/offload 目标口径按上表另行补齐。

### A5 用例

共 9 条（PR 3 + Nightly 6）：

| 编号  | 层级      | 用例 / 条目                      | 具体事项                                                                                                              | 验证 / 最新进展                                                                                                              | 承载 PR / Issue  | 计划闭环  | 是否合入 |
| --- | ------- | ---------------------------- | ----------------------------------------------------------------------------------------------------------------- | ---------------------------------------------------------------------------------------------------------------------- | -------------- | ----- | ---- |
| P2  | PR      | DSV4.1 DSpark mooncake       | DSV4.1-Flash-1017 FP8 / DP8×TP1 / DSpark5 / mooncake 非 layerwise / a5-8；含 SSD offload readback（tier3） | #25579（xiapeih628-bit）a5-8 CI run 51593300343（12-24）2 passed：`test_deepseek_v4_1_flash_dp8_tp1_dspark_pool_watch` acc=1、R2/R3 hit_tokens=131072、吞吐 824903.5 vs 970020.0 tok/s（-14.96%，PASS）；`..._ssd_offload_readback` ssd_tree_bytes≈2.25GiB、file_cache_hit_nums_ +1024（+136MB）；PR 仍 draft/DIRTY，待合入 | #25579（draft，待合入） | CI 已通过，待合入 | X    |
| P8  | PR      | Qwen3.8-27B 单卡 TP1 memcache file-tier3 | Qwen3.8-27B W8A8-MXFP8 / A5 `a5-2` 单卡 TP1 / memcache（`device_urma`、layerwise、scheduler lookup）+ UBSIO 本地目录文件后端 tier3；`test_qwen38_27b_w8a8_mxfp8_memcache_pool.py` | CI E2E PASS（#24033，run 52112562888）：answer=8、A/B 吞吐 -1.27% PASS（门禁 0.85）；tier3 flush 2257 个 UnderFS 文件、readback answer=8（rewarm +12、failed 0）；已合入（#24033，12.29） | #24033（已合，12.29） | 已合入 | √    |
| P9  | PR      | Qwen3.8-27B 单卡 TP1 mooncake tier3 | Qwen3.8-27B W8A8-MXFP8 / TP1 单卡 / mooncake 三级池化（DRAM 16GB + SSD 96GiB）/ a5-2 runner（2 die = 单卡，TP1 1 rank）；e2e 基线 | CI E2E PASS（#28218，cedc50b84）：tier3 `ssd_bytes=74728823160`、readback 65408 命中/answer=8，吞吐 -2.49% PASS；已合入（#28218，12.25） | #28218（已合，12.25） | 已合入 | √    |
| N4  | Nightly | DSV4-Flash 4 卡 GVA layerwise | memcache GVA layerwise + SSD tier；A5 4 卡                                                                          | A5-129（11.08）预验证 H1/H2/R4/H3 12/12，SSD tier 有 evict/rewarm/UBSIO 证据；尚未接入 nightly harness                               | —              | 待接入   | X    |
| N5  | Nightly | DSV4.1-Flash 双机 1P1D 池命中 | DSV4.1-Flash-1017 / 双机 1P1D（P/D 各 DP8×TP1）/ mooncake 池（MooncakeHybrid + AscendStore）/ 关闭本地 prefix cache | R1 冷写通过（secret=7391）；R2/R3 hits=16384/16384、load_keys=128、首轮命中；R4 不相交 prompt hits=0；CI（26/27）验证通过（12-06，关闭本地 prefix cache） | #29170（待合入） | 待合入 | X |
| N10 | Nightly | DSV4.1 mooncake 性能           | DSV4.1-Flash-1017 / 8 rank 组 / mooncake；性能 | CI（26/27）验证通过 | #29237（待合入） | 待合入 | X |
| N11 | Nightly | Qwen3.8-27B 单卡 TP1 memcache file-tier3 | Qwen3.8-27B W8A8-MXFP8 / A5 单卡 TP1 / memcache（`device_urma`、layerwise、scheduler lookup）+ UBSIO 本地目录文件后端 tier3；`test_qwen38_27b_w8a8_mxfp8_memcache_a5.py`（`linux-a5-1`） | 已合入（#24033，12.29） | #24033（已合，12.29） | 已合入 | √ |
| N14 | Nightly | GLM-5.3-Flash 单机 TP8         | memcache layerwise + SSD；130K prefix100                                                                         | 已复测：纯推理 TP8 通过；池化 memcache layerwise 0/1 通过（full-mesh），mooncake 默认失败、配置 HIXL `PEER2PEER` 后 layerwise 0/1 通过；CI 验证通过 | #29216（待合入） | 待合入 | X |
| N15 | Nightly | Qwen3.8-27B 单卡 TP1 layerwise/MTP | Qwen3.8-27B W8A8-MXFP8 / TP1 单卡 / mooncake 三级池化；layerwise 与 MTP 两变体；a5-2 runner（2 die = 单卡，TP1 1 rank） | #28218 nightly 2 passed（run 51704769754）：layerwise/MTP tier3 `ssd_bytes` 65.5GB/84.7GB、readback 65408、answer=8，吞吐 -0.64%/-1.54% PASS；MTP 接受率 A/B 一致 ratios=[1.0, 1.0, 1.0]（ratio=0.65, bad=0）；已合入（#28218，12.25） | #28218（已合，12.25） | 已合入 | √    |

**PR / Issue**：#24033 承载 P8/N11（Qwen3.8-27B 单卡 TP1 memcache file-tier3 e2e + nightly，已合入 12.29）；#25579 承载 P2（DSV4.1-Flash DP8×TP1 DSpark mooncake，CI 2 passed，待合入）；#28218 承载 P9/N15（Qwen3.8-27B 单卡 TP1 mooncake 三级池化 e2e + nightly，已合入 12.25）；#29170/#29237/#29216 分别承载 N5/N10/N14，Nightly-A5 已接入 nightly harness；N4 另排期。

**未合入原因**：P2 已由 #25579 在 a5-8 CI 跑通（2 passed），但 PR 仍 draft/DIRTY 待收尾；P9/N15 已随 #28218 于 12.25 合入；N4 待排期。

**合入计划**：CI 的 nightly 机器于 2026-12-10 接入线上，12.11 起 nightly 用例 PR 逐步合入；#28218 的 P9/N15 两条 Qwen3.8-27B 单卡用例已通过 CI/nightly 并于 12.25 合入；P2 需按单卡/双卡重设计；#29170/#29237/#29216 的 N5/N10/N14 三条待合入，N4 另排期。