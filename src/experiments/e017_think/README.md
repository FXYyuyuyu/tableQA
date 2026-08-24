# e017 — ★ think 模式(Qwen3 长链推理)= 全项目最大杠杆

- **目的**:早期为速度关掉的 thinking,是否压制了 base?直击 67% 解读核心(错列/错表)。
- **对象**:SParC 全量 / Qwen3-8B(vllm)。
- **方法**:e005 栈(structured+demos+snap)+ 解码启用 `enable_thinking=True`。对照 = e005(thinking OFF)。
- **模型输入(ICL 核心)** — 每轮喂给 Qwen3-8B 的信息**与 e005 完全相同**(structured system + 3 示范 +
  当前库 DDL+3内容行+PKFK + 前轮完整响应历史 + 当前问题)。**唯一差异不在输入,在解码**:启用
  Qwen3 长链推理(模型先产出 `<think>…</think>` 推理再输出结构化 plan;`structured_postprocess`
  剥离 think 块后解析 SQL:行);max_tokens 2000→4000。
- **时间**:2026-07-13,**12.3s/turn(~4h 全量)**,vs e005 1.7s/turn(慢 ~7x)。
- **预注册门**:QM-TS 明显 > e005 0.6151。
- **主要指标(六指标,官方 dev.txt)**:

  | | EM | EX(单库) | TS(多库) |
  |---|---|---|---|
  | QM | 0.558 | 0.708 | **0.651** |
  | IM | 0.346 | 0.495 | **0.422** |

  vs e005(thinking OFF)QM-TS 0.6151 = **+3.58pp**;IM-TS +3.6pp。**全项目最大单项增益。**
  **指标解读**:EM(0.558)≪ EX/TS(0.65-0.71)→ 大量"执行正确但结构≠gold"的等价 SQL,**真实错误是
  EX/TS 语义错,非 EM 结构错**(EM 低多为良性);EX-TS 差 3.7pp = 单库对/多库不鲁棒。
  错误审核:失败 463→420;schema_col -14 / schema_table -9(选对列/表)/ 投影 -27;
  logic_other +10(推理偶尔过度复杂化)。think 单独 ≈ 论文 Role-State 步(65.09≈65.37)。
- **结论**:**PASS,采纳为新 base/最佳**。**关键教训**:早期 `enable_thinking=False`(为速度/CoE格式)
  严重压制 base——**此前所有 Qwen3-8B 实验(structured/Rose-SQL/H2)结论都在被压制 base 上,须在
  think 上重审**。后续错误挖掘(见 EXPERIMENT_LOG 2026-07-13)证实:think 已解掉可推理部分,
  残余 76% = 硬解读 + gold 约定不一致,无确定性纠正机制超噪声。gap 到 SOTA 72.73 = -7.6pp。
- **产物**:`src/runs/e017_think_qwen/`;flag `think`(config)+ `LLMClient(think=)`。
