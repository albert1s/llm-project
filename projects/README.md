# Projects

这里保存项目任务的全过程：需求与方案、开发与 PR、复现脚本、环境与操作、逐次验证记录、证据和归档。任务材料随所属任务内聚保存，不再拆分到独立的资产镜像目录。

## 进行中与待归档

`active/` 包含正在维护，以及已结束但尚未完成归档的任务。

| 目录 | 内容 | 当前状态 |
|------|------|----------|
| [dts](active/dts/) | DTS 相关止血代码与方案记录 | 未单独标记 |
| [inference_validation](active/inference_validation/) | 推理验证流程与场景文档 | 资料整理 |
| [issue_14140](active/issue_14140/) | MLA read dedup 分析、设计与 PR 验证 | 问题分析与验证 |
| [layerwise_lookup](active/layerwise_lookup/) | Layerwise 池化查询耗时分析与开发方案 | 方案与分析 |
| [pd_pool_deepseekv41](active/pd_pool_deepseekv41/) | DSV4.1-Flash 双机 1P1D + Mooncake 池化复验 | 已结束，待归档 |
| [pool_ci](active/pool_ci/) | A2/A3/A5 KV Cache 池化 CI 看护 | 持续看护 |
| [pool_nightly](active/pool_nightly/) | Nightly 池化看护方案与验证 | 持续看护 |
| [pool_watch](active/pool_watch/) | KV Pool 可观测性审计与建设方案 | 方案与分析 |
| [profiling](active/profiling/) | Qwen3.8 单机 TP8 Profiling 记录与复用脚本 | 采集记录与脚本 |
| [vllm_api_compat](active/vllm_api_compat/) | vLLM-Ascend 全量参数兼容性验收与修复 | 验收与修复记录 |

## 已归档

| 目录 | 内容 |
|------|------|
| [a3_hccs_test](archive/a3_hccs_test/) | A3 560T 双机 HCCS PD 分离与 KV 池化验证 |
| [dongguan](archive/dongguan/) | 东莞专项历史资料 |
| [issue_14148](archive/issue_14148/) | `block_hash_to_str` 相关 UT 与 diff 记录 |
| [kv_pool_layerwise_save](archive/kv_pool_layerwise_save/) | KV 池逐层保存专项归档 |
| [kv_pool_prefill_throughput_ab](archive/kv_pool_prefill_throughput_ab/) | Prefill 吞吐 A/B 专项归档 |
| [layerwise_pooling_optimization](archive/layerwise_pooling_optimization/) | Layerwise 池化优化历史专项与配套材料 |
| [pool_requirement](archive/pool_requirement/) | 池化需求历史资料 |
| [pr_15832_test](archive/pr_15832_test/) | PR #15832 性能验证报告 |
| [transfer_data](archive/transfer_data/) | 历史重构、PR、E2E 验证脚本与证据 |
| [vllm_observability](archive/vllm_observability/) | vLLM Observability 历史专项与配套材料 |

## 任务组织规范

- 新任务按 [任务文档规范](../templates/08_task_docs/README.md) 建立任务入口和五个主题工作目录。
- 脚本与配置放任务 `03_verification_scripts/`，逐次运行证据放 `05_verification_process_and_results/runs/`。
- 临时探针和中间尝试放任务 `_scratch/`；重要证据在归档时整理到任务 `archive/evidence/`。
- 任务当前状态以任务根 README 为准。完成归档后从 `active/` 移入 `archive/`，并同步更新本索引。
- 可复用的方法回写到 `templates/`，稳定技术结论按需提炼到 `knowledge/`；原始研究过程可保留在 `research/`。
- 新增任务目录统一使用小写 `snake_case`。
