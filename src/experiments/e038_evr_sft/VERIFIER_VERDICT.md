# e038 在线验证器验收(2026-07-23,Stage B 诊断)★ 定协议,冻结

用户门:fires≥30 ∧ precision≥0.95 ∧ Wilson-95%下界≥0.85 ∧ 正确SQL误触发≤5%。
在 train pool(6769 proposals,按 DB split held-out 验收,**从不碰 dev**)。

## 结构化 intent 子规则:全部 FAIL(无一达 95%)

| 规则 | fires | precision | wilson_lo |
|---|---|---|---|
| R_count(how many→无COUNT) | 191 | **43%** | 37% |
| R_min | 84 | 29% | 20% |
| R_distinct(different→无DISTINCT) | 102 | 16% | 10% |
| R_max | 44 | 30% | 18% |
| R_sum | 32 | 16% | 7% |
| R_avg | 2 | — | — |

**结论**:连最"明确"的结构触发在多轮 SParC 上也只有 16-43% 精确率。投影/意图**不存在**可在线用的
高精度证据。与 e022 的 12.5% 可计算面墙、e028 的自报证据继承误读完全一致。

## 执行类证据

| 组件 | fires | precision | wilson_lo | 决策 |
|---|---|---|---|---|
| **exec**(语法/运行时错) | 87 | **100%** | **96%** | **保留** |
| **fk**(非法FK) | 2 | 100% | 34% | 保留(面极小) |
| domain(值域) | 51 | 88% | 77% | **删**(收紧到68%更差,达不到95%) |

## 冻结的在线硬验证器 = **exec + fk only**
只有执行失败/非法 SQL 可 100% 精确在线判定。一切执行不可见的语义错误(投影/聚合/schema)
**无高精度在线信号** → 不走假 verify 轨迹,改**同状态 DPO**。

## 两路径训练(据此定,替代原 EVR-SFT 单路)
1. **Agentic Recovery SFT(可验证,小而精)**:仅 exec/fk。污染状态→propose(报错SQL)→
   observe(真错误)→verify FAIL→**expert correction=gold**→final。~90 states,100% 精确。
   表述:**expert-corrected recovery demonstration**(correct 是 gold label 非模型自然生成)。
2. **Same-State DPO(不可验证,主力)**:执行不可见错误。prompt=同一污染状态;chosen=gold SQL;
   rejected=该状态下模型真实错误 SQL。天然同状态偏好对,无需伪造 verify=FAIL。覆盖 697 投影 +
   其余语义错误 states。
3. **Clean T1 replay**:防遗忘,不承担投影恢复(B0/B1 已证仅加正确示范不够)。
