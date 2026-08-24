# e012 — Rose-SQL C1: Role-State(role-based 链接 + 10 维蓝图先行)

- **目的**:复现论文 Role-State 组件(base 61.68 → 65.37,+3.7),修 42% 结构错。
- **对象**:SParC 全量 / Qwen3-8B(vllm)。
- **方法**:新增 role-based 链接 + 声明 10 维 Role-State 蓝图,再写 SQL。对照 = e005。
- **模型输入(ICL 核心)** — 每轮喂给 Qwen3-8B 的完整信息:
  1. **system 指令**:role-based 推理格式(INTENT / **LINK:按 SQL 角色赋值** / **ROLE-STATE:10 维** / SQL)+ role 参考表 + 投影约定。
  2. **few-shot**:3 个玩具 schema 多轮示范(singer / concert-stadium join / singer-concert nin),LINK 写成角色赋值。
  3. **schema**:当前库全量 DDL + 3 内容示例行 + PK/FK(复用 legacy get_db_prompt)。
  4. **历史**:前轮**完整结构化响应**(含 INTENT/LINK/ROLE-STATE/SQL)作为 assistant 消息。
  5. **当前问题**。
  - **vs e005 唯一输入差异**:system 从 OPERATION/PROJECTION 格式 → **LINK 角色赋值 + ROLE-STATE 10 维**;few-shot 换成角色赋值版。schema/历史/内容行都相同。
- **时间**:2026-07-11,生成 26.3min(1.3s/turn)。
- **预注册门**:QM-TS 明显 > e005 0.6151,逼近 ~0.65。
- **主要指标**:QM-TS **0.5594(-5.6pp)**,IM-TS 0.341(-4.5pp)。分类:投影 156→131(-25✓)但
  **schema_table 103→160(+57)、schema_col 134→166(+32)**,net +67 失败。
- **结论**:**FAIL(-5.6pp,与论文 +3.7 反向)**。格式跟随 100% 完美,但**显式 role 链接放大弱模型
  链接错误**:先承诺具体表/join,承诺错则 SQL 忠实跟错;示范里的 join/子查询例子诱导多加 join
  (schema_table +57 是证据)。**机理与论文一致**:Role-State 的用途是给检索做**同构底座**,
  被检索到的同构轨迹**锚定链接**才有效;孤立加在已结构化的 base 上只是过约束 → C1 单独负是预期,
  真正 +4.25 在 C2(同构检查检索)。→ 不调 C1 prompt,直接建 C2。
- **产物**:`src/runs/e012_rolestate_qwen/`;输入 dump 见对话记录。
