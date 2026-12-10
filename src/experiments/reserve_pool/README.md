# 离线储备候选池(跨会话可用的单一真源)

`chan_eval.json` = 27 个通道在 SParC dev 全量(1203 轮)上的**同口径**结果:
每个通道一条记录 `{"sql": {轮号: SQL}, "ts": {轮号: 是否 test-suite 正确}}`,
SQL 已过 R1(JOIN 修复)+ R2(取值修复),正确性用官方 test-suite 判定。
轮号 = `src/experiments/e081_contrastive/cache.jsonl` 的行号(含 dialog_id / turn_id / db_id / question)。

**新增通道**:`python chan_eval.py src/runs/<run_name> [...]` —— 增量并入本文件,已有键会被覆盖。

## 通道清单(单链 QM-TS,当前环境·纯本地)

| 键 | 说明 | 单链 |
|---|---|---:|
| `e125a_bare_think` | **真·裸基线:仅 Qwen3-8B(think)**,无示例/值快照/投影约定/检索/结构程式 | **63.01** |
| `e125b_bare_nothink` | 同上,关闭 think | 56.11 |
| `e123b_base_plain` | plain 提示 + 示例 + 值快照 + 投影约定 + think(基线 B0) | 64.51 |
| `e123a_base_think` | 结构化示例 + think,无检索(基线 B1) | 65.50 |
| `e115c_e055_local` / `e115g_e054_local` / `e115h_e056_local` / `e115i_e057_local` | 四个转移检索通道(词面 k6/k4/k8、向量 k6) | 65.84 / 65.92 / 65.00 / 66.25 |
| `e115b_first_pool_form` / `e115d_e054_fp` / `e115e_e056_fp` / `e120_e057_fp_embed` | 同上 + 首轮池检索 | 67.33 / 66.25 / 66.92 / **67.91** |
| `e121b_e020_local` / `e121a_e020_fp` | e020 同构 k2(原版 / 首轮池版) | 66.92 / 65.75 |
| `e121c_e005_local` / `e121d_e007_local` / `e121e_nl_local` | e005 无示例 / e007 多重性 / NL 仅问句历史 | 61.43 / 61.68 / 63.51 |
| `e117a_linkprune` | 链接前置·只剪枝 | 62.09 |
| `e117b_edit` / `e119a_edit_think` | 编辑式(不展开 / 加展开推理) | 52.54 / 63.51 |
| `e118a_plan2` / `e118b_rewrite` / `e119b_rewrite_fp` | 两步规划 / 问题展开 / 问题展开+首轮池 | 63.92 / 59.93 / 59.60 |
| `e118c_exechist` / `e118d_compedit` | 执行结果历史 / 编辑词表(展开) | 63.51 / 60.85 |
| `e115a_first_pool` / `e115f_e057_fp` | 早期变体(无 form_bonus / 修 retrieve_first 之前) | — |

- 16 条储备池 oracle **85.70**;当前环境 17 条里任取 8 条的全量最优 **72.40**(见 e123,不出样本)。
- 部署池 = e055/e054/e056/e057/e005/e007/e020/NL 八条(配置 F′ 72.07,在旧环境测得;当前环境同配置 71.32)。
