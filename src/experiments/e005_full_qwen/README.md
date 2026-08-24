# e005 — 全量验证:structured+demos+snap(Qwen3-8B)

- **目的**:e004 的 60 对话增益(+3.4 QM/+10 IM)在全量 dev 上守不守?
- **对象**:SParC 全量 dev(422 对话/1203 turns)/ Qwen3-8B(vllm 本地)。
- **方法**:prompt_mode=structured + structured_demos + value_snap;对照 = 昨日 Qwen coe+H2 全量。
- **时间**:2026-07-09,生成总时长 34.6min(1.72s/turn,wall-clock 34.7min)。
- **预注册门**:全量 QM-TS ≥ 0.6193(Qwen coe+H2 全量)。
- **主要指标**(TS):

  | 配置 | QM-TS | IM-TS | s/turn |
  |---|---|---|---|
  | coe 裸 | 0.5977 | 0.3815 | ~3.0 |
  | coe+H2(门) | **0.6193** | 0.3934 | ~3.0 |
  | **e005** | 0.6151 | 0.386 | **1.72** |

- **结论**:**门 FAIL(-0.4pp,统计平局)**。60 对话的 +8.9pp 优势是样本偏差(首 60 对 CoE 特别难:
  coe+H2 首60=0.510 vs 全量 0.619;structured 两批稳定)。**第三次 pilot→全量缩水,规则写死:
  60 对话只能杀方案不能立方案**。修正定位:小模型上 structured = **同精度(比裸 coe +1.7pp,
  与 coe+H2 平)、快 ~42%、prompt 成本大幅低**——效率主张成立,准确率主张待 e007/e008。
- **产物**:`src/runs/e005_full_qwen/`。
