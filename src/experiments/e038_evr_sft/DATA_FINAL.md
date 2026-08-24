# e038 最终数据规范(冻结,2026-07-23)

## 设计收敛路径(用户三轮审计逐步收紧)
EVR-SFT 单路 → 两路径(recovery SFT + DPO)→ **单机制:Same-State DPO**(recovery 冗余被砍)。

## 唯一训练机制:Same-State DPO
| 错误类型 | 处理 | 训练? |
|---|---|---|
| 执行可见(exec/fk,202 states) | 推理时确定性 R 栈(已存在) | **否** |
| **执行不可见(3132 states,投影占半)** | **Same-State DPO** | **是=核心贡献** |
| gold-H 能力保持 | clean replay(4000) | 是(防遗忘) |

## 统一序列化(用户第7轮要求,已修致命bug)
**修前**:chosen=plan格式,rejected=各分支原始文本(state块/iso格式各异)→ DPO 会学"格式偏好"。
**修后**(`serialize.py`):历史 + chosen + rejected + clean **全部** render_plan 规范化
(INTENT/OPERATION/LINK/PROJECTION/SQL)。**3132/3132 chosen与rejected同模板,只差 SQL 内容**;
污染历史用分支 pred_sql 渲染成 B0 规范格式(= 推理时 B0 自身携带的历史格式)。
**多样性只在 SQL 内容(5分支不同错误 + 不同污染历史),模板零差异。**

## 数据规模(全5分支,unique states)
- DPO 3132(去重后);每分支均衡贡献(e024 735/e038a 810/e038c 762/e031 414/e038b 411);
- DPO 错误类:投影相关 ≈1400(近半)、WHERE 283、多子句 818、其余长尾;
- clean replay 4000;去重丢弃 6520;**误修丢弃 0**(exec/fk 100%精确)。

## 已查风险
- **长度偏置(温和)**:chosen 比 rejected 短占 59%(mean -6 token),对应真实"过度生成"模式
  (非伪信号)。**监控**:训后查模型输出是否只是普遍变短(纯长度)vs 准确率真升;若纯长度→
  换 length-normalized DPO(IPO/SimPO)。

## 训练线 = B0 暖启动 + Same-State DPO(reference=B0)
- 消融:B0 | B0+DPO | B0+DPO+replay,隔离 DPO 对级联税的净贡献;
- 预注册门(修订):pred-H 级联税 < e017 的 -6.15 **且** pred-H EX ≥ B0 68.83;
- gold-H 不塌(≥ B0 76.31 − 1pp),否则 DPO 破坏了 turn-level 能力。
