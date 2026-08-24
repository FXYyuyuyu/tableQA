# e018 — 结构化 plan 必要性消融(think base)

- **目的**:think 内部已推理,外层结构化 plan(INTENT/OPERATION/LINK/PROJECTION)是否必要?
  (引:详细/长 CoT 易传播中间错误)
- **对象**:SParC 全量 / Qwen3-8B(vllm,think)。
- **方法**:去掉结构化 plan 输出格式,模型只输出 SQL。对照 = e017。
- **模型输入(ICL 核心)** — vs e017 **唯一差异 = 输出格式 + few-shot 形态**:
  1. system:极简(角色 + 投影约定文字),要求**只输出 SQL**(e017 是完整结构化格式指令);
  2. **few-shot:保留同样 3 个玩具对话,但 assistant = 纯 SQL**(e017 是 INTENT/OPERATION/.../SQL);
  3. schema(全量 DDL+3内容行+PKFK)/ 历史(前轮响应)/ **think 解码** / value_snap —— **全部同 e017**。
- **时间**:2026-07-13,10:58→14:33;gen **208.8min / 10.41s/turn**;wall 208.8min。
  (e017 结构化:246min / 12.29s/turn → plain **快 15%**,plan 输出更短。)
- **预注册门**:plain ≥ e017 → plan 冗余/有害可去;plain < e017 → plan 有用保留。
- **主要指标**:QM-TS **0.6392**(e017 0.6509,**-1.17pp**)/ IM-TS 0.412(-1.0pp)。
- **结论**:**结构化 plan 轻度有用(第三种情况)**——去掉掉 -1.17pp/-1.0pp,不冗余不有害;引用的
  "长 CoT 传播错误"未现,结构化反略好。代价:结构化慢 15%。**e017(structured)仍 Qwen3-8B 最佳;
  重速度可用 plain(快 15% / -1.17pp)。**
- **产物**:`src/runs/e018_plain_think_qwen/`;`gen/plain_prompt.py`,`prompt_mode='plain'`。
