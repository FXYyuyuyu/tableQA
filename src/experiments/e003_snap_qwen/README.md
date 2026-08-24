# e003 — 确定性 value-snap 兜底(Qwen structured)

- **目的**:字面量大小写 snap('Jetblue'→'JetBlue')作为零成本输出侧兜底,能否净增 QM-TS?
- **对象**:SParC 首 60 对话 / Qwen3-8B(vllm) / structured 单次生成。
- **方法**:`src/mtsql/schema/value_index.py`(直读 sqlite 建 lower→exact 映射,case-only 不动 padding,
  忠实移植 legacy 语义)+ runner `value_snap` 开关,trace 记触发。对照 = e002q_structured_qwen。
- **时间**:2026-07-09。
- **预注册门**:净 QM-TS ≥ +0.3pp 且破坏 ≈ 0。
- **主要指标**:QM-TS 0.5646 / IM-TS 0.333 —— 与对照**逐字节相同,snap 触发 0/147**。
- **结论**:**不可判(样本量不够),机制保留**。value-case 错误基率 ~0.3%(旧审计 4/1195),
  147 turns 期望 0-1 次,零触发符合基率;触发 0 时零副作用(指标全同,顺带证明 vllm temp0 完全确定)。
  → `value_snap: true` 设为默认(零成本无害),但不是杠杆、不进论文主张。
  **顺带的真发现(TS-fail 分解,n=64)**:projection_only 25(39%!)> schema_col 15 > schema_table 12
  > logic 12 —— **8B 零样本跟不住 SYSTEM 里的投影规则**("what are all the airlines?"仍选具名列),
  与 H5 能力门控一致 → 弱模型缺示范不缺规则,定向出 e004(structured few-shot 示范)。
- **产物**:`src/runs/e003_snap_qwen/`。
