# 冻结实验协议(2026-07-09 起生效,e008 及之后所有实验)

> 动机:e002/e004/e005/e006 的结论翻转全部源于设置漂移(样本量、few-shot 数、H2 有无、
> EX/TS 口径、模型方向)。自本文件起,以下条件**冻结**;任何实验只允许改动"被测机制"一个变量。
> 修改本协议须在此文件记录原因与日期。

| 维度 | 冻结值 |
|---|---|
| 主模型 | **Qwen3-8B**(本地 vllm :8017,`enable_thinking=False`) |
| 副模型(仅迁移性验证) | deepseek-v4-pro(不作为主结论依据) |
| 主数据集 | SParC dev **全量 422 对话**(60 对话仅作冒烟,不出结论) |
| 主指标 | **QM-TS / IM-TS**(testsuite 多库);EX 仅作参考并必须标注 |
| test-suite 版本 | `data/sparc/database-testsuite`(现版本,不更新) |
| few-shot | `structured_demos=true` 固定(2 个玩具示范,内容冻结) |
| 投影约定 | 固定内置于 structured SYSTEM(措辞冻结,不再改动) |
| value_snap | true 固定(已证无害) |
| multiplicity_rule | false 固定(e007 已证有害) |
| history policy | **predicted**(gold 永不入历史) |
| 推理预算 | 每轮 1 次调用 + 空响应重试;temperature=0;max_tokens=2000 |
| 对照基线 | **e005**(structured+demos+snap 全量:QM-TS 0.6151 / IM-TS 0.386 / 1.72s/turn) |
| SOTA 对标 | Rose-SQL@Qwen3-8B:**QM-TS 72.73 / IM-TS 55.21**(training-free 同基座) |
| 级联仪表 | 每 run 报 cascade ratio = P(错\|前轮错)/P(错\|前轮对)(e005 参照 ≈1.5) |

**成立标准(e008 系列)**:稳定 ↑IM-TS + cascade ratio 不回弹(≤~1.8)+ 速度保持(≤2.5s/turn)。
不要求立刻到 68-70;要求机制问题有稳定答案。
