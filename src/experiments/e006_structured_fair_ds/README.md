# e006 — 强模型公平对照(structured+demos+snap vs coe+H2)

- **目的**:e002 的 deepseek structured 落败是否是 few-shot/snap 不公平所致?
- **对象**:SParC 首 60 对话 / deepseek-v4-pro(API)。
- **方法**:与 e004 完全同栈(structured + 2 玩具示范 + value_snap),对照 coe+H2 同 60 对话。
- **时间**:2026-07-09,28.8min(11.8s/turn,API 延迟主导)。
- **预注册门**:QM-TS ≥ 0.687 − 1pp = 0.677。
- **主要指标**(首 60,TS):

  | 配置 | QM-TS | IM-TS |
  |---|---|---|
  | structured 裸(e002) | 0.619 | 0.500 |
  | coe+H2 | 0.687 | 0.583 |
  | **e006** | **0.694** | 0.567 |

- **结论**:**PASS,反超 coe+H2 +0.7pp**。demos+snap 拉动 +7.5pp → **e002 "强模型结构化受损"
  结论作废(few-shot/snap 伪影)**。强弱模型统一:structured+demos+snap ≥ 最强 CoE 配置。
  依"pilot 只能杀不能立",deepseek 全量确认待跑(视 e007 多重性结果决定是否叠加后一次跑)。
- **产物**:`src/runs/e006_structured_fair_ds/`。
