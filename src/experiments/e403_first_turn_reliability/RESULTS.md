# e403 首轮可靠性先验与推理期无监督可分性实证报告

## 一、 实验口径与数据分母声明

本报告所有数据严格遵循以下两套完整分母，不与抽样子集（`e400` 96 对话面板、`e401` 39/43 留出库）混淆：
1. **完整镜像训练集（Full Mirrored Train）**：SParC 420 段（1,233 轮，首轮 $N=420$）；CoSQL 600 段（2,058 轮，首轮 $N=600$）。
2. **完整冻结开发集（Frozen Fullstack Dev）**：SParC 422 段（1,203 轮，首轮 $N=422$）；CoSQL 293 段（1,007 轮，首轮 $N=293$）。
标签均由离线测试套件及执行缓存严格判定，未知错误（unknown）为 0。

---

## 二、 首轮各槽位单链可靠性结构与偏序推导

下表汇总了 7 个候选槽位在训练集与开发集不同轮次位置上的独立 TS 正确率（数据固化于 [slot_reliability.json](file:///data/fxy/workspace/text2sql-multiturn-GPT/src/experiments/e403_first_turn_reliability/slot_reliability.json)）：

| 槽位 | 链路机制 | SParC Train 首轮<br>($N=420$) | CoSQL Train 首轮<br>($N=600$) | 双训练集首轮均值 | 训练集首轮排名 | SParC Train 追问<br>($N=813$) | CoSQL Train 追问<br>($N=1458$) | SParC Dev 首轮<br>($N=422$) | CoSQL Dev 首轮<br>($N=293$) |
| :---: | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **0** | LessonFirst (Few-shot) | **82.62%** (347) | **75.67%** (454) | **79.15%** | **1** | 63.47% | 64.81% | 81.52% | 75.77% |
| **5** | OpFirst (Operation Planning) | **82.62%** (347) | 73.33% (440) | **77.97%** | **2** | 65.07% | 65.84% | 81.28% | 73.04% |
| **3** | ShapeFirst (Schema Shape) | 80.71% (339) | 73.67% (442) | **77.19%** | **3** | 63.84% | 64.81% | 79.86% | 73.72% |
| **6** | ChainRewrite (Multi-step) | 80.95% (340) | 72.17% (433) | **76.56%** | **4** | 64.21% | 63.03% | 79.62% | 72.35% |
| **1** | Plan2 (Decomposition) | 78.57% (330) | 73.33% (440) | **75.95%** | **5** | 63.96% | 63.85% | 78.44% | 73.38% |
| **4** | NoThink (Minimal Reasoning) | 73.57% (309) | 67.17% (403) | **70.37%** | **6** | 62.12% | 60.15% | 75.83% | 67.24% |
| **2** | MinimalEdit (Delta Editing) | 74.05% (311) | 59.50% (357) | **66.78%** | **7** | 47.85% | 43.21% | 74.17% | 59.39% |

### 排序推导结论
首轮槽位偏序 `[0, 5, 3, 6, 1, 4, 2]` 的数学来源为**双训练集首轮单链平均准确率的降序排列**。
该排序揭示了首轮的重要结构特性：
- **Slot 2（增量编辑链）在首轮发生断崖式下跌**（CoSQL 首轮仅 59.50%，低于 Slot 0 达 16.17 个百分点），因为首轮缺乏可供编辑的前序 SQL。
- 但基线平票规则 `-min(slot)`（$0 > 1 > 2 > 3 > 4 > 5 > 6$）在历史实现中将 Slot 2 置于第 3 优先，使劣质的 Slot 2 在平票时压制了质量更高的 Slot 3、5、6。

---

## 三、 多数票加权反转实验审计（Majority Override Audit）

为检验“能否通过提高高可靠性链（Slot 5 `opfirst`）权重以推翻多数票错误簇”，我们统计了首轮所有 Slot 5 与基线胜出簇产生分歧的样本（逐例记录见 [cases_reversal.json](file:///data/fxy/workspace/text2sql-multiturn-GPT/src/experiments/e403_first_turn_reliability/cases_reversal.json)，统计报表见 [reversal_report.json](file:///data/fxy/workspace/text2sql-multiturn-GPT/src/experiments/e403_first_turn_reliability/reversal_report.json)）：

| 数据集 | 首轮总分母 | Slot 5 与基线胜出簇分歧轮数 | 分歧比例 | Slot 5 赢（基线错） | 基线赢（Slot 5 错） | 双错轮数 | 净改选收益（赢-输） |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **SParC Train** | 420 | 28 | 6.67% | 3 | 8 | 17 | **-5 轮** |
| **CoSQL Train** | 600 | 66 | 11.00% | 6 | 18 | 42 | **-12 轮** |

### 机制结论
当 3 条或更多异质候选链达成一致时，其在训练集上的真实正确率超过 80%。虽然 Slot 5 在部分案例（如复杂外键补全）中具备先见之明，但如果通过静态加权强行赋予 Slot 5 逆转多数票的能力，每挽救 1 轮错误，就会同时破坏 2.5~3 轮原本正确的共识。**试图通过启发式静态加权掀翻多数票簇在统计上必然导致净损失**。

---

## 四、 不依赖 Gold 的无监督规则检验与端到端指标

在严格遵守推理期无监督（不接触 Gold SQL）约束下，测试了两种纯粹基于执行与先验的改进策略：
1. **策略 A（`slot_priority_tie_breaking`）**：仅在候选分簇出现最大票数平票时，使用训练集推导的 `[0, 5, 3, 6, 1, 4, 2]` 替代历史默认的 `-min(slot)`。
2. **策略 B（`simplicity_join_tie_breaking`）**：在平票时，优先选择 `JOIN` 数量较少的簇（Occam's razor）。

所有指标在完整训练集与开发集上运行，报告 10,000 次配对 Bootstrap 95% 置信区间（数据固化于 [distinguishability_eval.json](file:///data/fxy/workspace/text2sql-multiturn-GPT/src/experiments/e403_first_turn_reliability/distinguishability_eval.json)）：

| 策略 | 数据集 | 分母 (轮/段) | 基线 QM-TS | 改选后 QM-TS | ΔQM-TS [95% CI] | 基线 IM-TS | 改选后 IM-TS | ΔIM-TS [95% CI] | 轮 赢/输 | 段 赢/输 |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **策略 A**<br>(槽位先验平票) | SParC Train | 1233 / 420 | 74.53% | 74.61% | +0.081 [0.000, +0.243] | 54.05% | 54.29% | +0.238 [0.000, +0.714] | 1 / 0 | 1 / 0 |
| | CoSQL Train | 2058 / 600 | 70.80% | 70.75% | -0.049 [-0.146, 0.000] | 45.33% | 45.33% | +0.000 [0.000, 0.000] | 0 / 1 | 0 / 0 |
| | SParC Dev | 1203 / 422 | 74.56% | 74.56% | +0.000 [0.000, 0.000] | 54.74% | 54.74% | +0.000 [0.000, 0.000] | 0 / 0 | 0 / 0 |
| | CoSQL Dev | 1007 / 293 | 70.61% | 70.61% | +0.000 [-0.298, +0.298] | 40.27% | 40.27% | +0.000 [0.000, 0.000] | 1 / 1 | 0 / 0 |
| **策略 B**<br>(连接简约平票) | SParC Train | 1233 / 420 | 74.53% | 74.53% | +0.000 [0.000, 0.000] | 54.05% | 54.05% | +0.000 [0.000, 0.000] | 0 / 0 | 0 / 0 |
| | CoSQL Train | 2058 / 600 | 70.80% | 70.80% | +0.000 [0.000, 0.000] | 45.33% | 45.33% | +0.000 [0.000, 0.000] | 0 / 0 | 0 / 0 |
| | SParC Dev | 1203 / 422 | 74.56% | 74.48% | -0.083 [-0.249, 0.000] | 54.74% | 54.50% | -0.237 [-0.711, 0.000] | 0 / 1 | 0 / 1 |
| | CoSQL Dev | 1007 / 293 | 70.61% | 70.71% | +0.099 [0.000, +0.298] | 40.27% | 40.27% | +0.000 [0.000, 0.000] | 1 / 0 | 0 / 0 |

### 评测结论
- **策略 A** 虽然纠正了平票机制对 Slot 2 的无端偏好，并在 SParC Train 上取得微弱增益（+1 段），但在 CoSQL Train 上净少答对 1 轮，且在开发集双集上的 IM 增益严格为零（CI 均包含 0）。
- **策略 B** 在开发集 SParC 上甚至诱发了误伤（-1 段对话）。
- 两种无监督平票规则均未能达到预注册协议要求的“双集显著净增”晋升门槛。

---

## 五、 对“首轮 18 段可恢复”与评测天花板的根本澄清

### 1. 候选池覆盖率 $\neq$ 推理期可恢复收益
在开发集 SParC 的 38 段“仅首问错”对话中，虽然候选池在 18 段中含有正确 SQL（Oracle 覆盖），但根据 `e401/cases18.json` 与 `e401/CASES.md` 的逐例解剖：
- **10 段为 4 票以上的绝对多数票压制**（如 5 票 vs 2 票）；
- **6 段为 3 票的相对多数票压制**；
- **仅有 2 段为平票（DID 25 与 DID 114）**。

在无监督推理条件下，没有任何规则可以在不获取 Gold 的前提下，跨越 4~5 票的共识屏障去单独提取这 18 个正确候选，而不引发更严重的全局反向误伤。因此，**“理论存在 18 段覆盖”不能等同于“存在可部署的 2 段净增空间”**。

### 2. 双向标注二义性对后验改选的严格制约
在这 18 个目标病例中，有 **13 个（72%）是 `SELECT *` 与特定投影列（如 `Name`、`Airline`、`Language`）的粒度分歧**：
- 在 DID 63、89、113、114 中，多模型多数票（4~6 票）自然生成更具语义常识的 `SELECT Name`，而基准标注写了 `SELECT *`；
- 在 DID 31、32 中，多数票生成 `SELECT *`，而基准标注却写了 `SELECT Airline`；
- 在 DID 66 中，基准标注写了 `SELECT Language`，而其他问题又要求保留全列。

`e401` 的跨库 TF-IDF 证据模型（AUC 0.80）已经证实：在完全留出的独立数据库上，基于问题表述推断标注员偏好极度脆弱，其实际改选在留出集取得 0 赢 1 输。**这种双向对立的标注噪声构成了无监督后验选择器的数学下界：倾向于任何一方，都会在另一方产生等量的反向损失，数学期望增量恒为 0**。

---

## 六、 决策与归档索引

1. **部署决策**：由于策略 A、B 及多数票反转均无法在统计上突破 95% 置信区间零界，正文主结果继续冻结并保持 `e358`（SParC QM-TS 74.56%, IM-TS 54.74%；CoSQL QM-TS 70.61%, IM-TS 40.27%）。
2. **完整实验产物索引**：
   - 槽位可靠性与排名推导：[slot_reliability.json](file:///data/fxy/workspace/text2sql-multiturn-GPT/src/experiments/e403_first_turn_reliability/slot_reliability.json)
   - 多数票反转全量病例（含 28 轮 SParC / 66 轮 CoSQL 逐例 SQL 与正误）：[cases_reversal.json](file:///data/fxy/workspace/text2sql-multiturn-GPT/src/experiments/e403_first_turn_reliability/cases_reversal.json)
   - 多数票反转汇总报表：[reversal_report.json](file:///data/fxy/workspace/text2sql-multiturn-GPT/src/experiments/e403_first_turn_reliability/reversal_report.json)
   - 推理期无监督策略端到端评测与区间：[distinguishability_eval.json](file:///data/fxy/workspace/text2sql-multiturn-GPT/src/experiments/e403_first_turn_reliability/distinguishability_eval.json)
   - 预注册协议文档：[PROTOCOL.md](file:///data/fxy/workspace/text2sql-multiturn-GPT/src/experiments/e403_first_turn_reliability/PROTOCOL.md)
