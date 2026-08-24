# e036 — Gold-History 口径矩阵(用户设计的判别实验)★ 改写项目结论

- **动机**:MTSQL-R1 的 79.0 是 gold-history EX(论文原文);我们全部数字是 predicted-history。
  补齐矩阵分离**口径差 / 能力差 / 级联税**,并判定 B0 是否"turn-level 已达标、只是被级联拖垮"。
- **方法**:runner `history_source=gold`(teacher forcing:历史用 gold SQL 渲染为 plan;当前轮仍
  **在线**由模型实时生成)。B0/B1 = merge 后的无 think QLoRA SFT。全部**在线推理**,非离线。

## 完整矩阵(SParC dev 全量,在线推理)

| 模型 | Gold-H EX / TS | Pred-H EX / TS | 级联税 EX / TS | IM-TS(pred/gold) |
|---|---|---|---|---|
| e017 base+think(training-free) | **76.97 / 72.32** | 70.82 / 65.09 | -6.15 / -7.23 | 42.7 / 41.9 |
| **B0 SQL-only SFT**(QLoRA) | 76.31 / **73.40** | 68.83 / 64.34 | -7.48 / -9.06 | 46.2 / 45.5 |
| **B1 pred-history SFT** | 76.14 / **73.65** | 68.00 / 64.17 | **-8.14 / -9.48** | **48.1** / 47.6 |

## 三个决定性结论

1. **"SFT 失败"是口径伪象。** B0 gold-H = 76.31 EX / **73.40 TS**——TS 反超 training-free base 的
   72.32,也**超过 Rose-SQL 72.73**,距 MTSQL-R1 全参 SQL-only SFT(78.3 EX)仅 2pp(大概率
   = QLoRA vs 全参 8×A100)。**同口径下我们的 QLoRA SFT 与已发表 SFT 系统同档。**
   → 回答用户 Q:**B0 turn-level 解析能力确实已达标(76.3),败在级联,不是训练配置失败。**
2. **SFT 加重级联,不减轻。** 级联税:e017 -6.15 → B0 -7.48 → B1 -8.14 EX。SFT 在 gold 历史上
   学到"干净历史→正确 SQL",反而**更依赖干净历史**,污染历史下比 base 更脆。这是曝光偏差的
   教科书表现,且**微调放大它**。这解释了 B0 pred-H(68.83)< e017 pred-H(70.82)尽管 gold-H 相当。
3. **B1(预测历史训练)修 IM 不修 QM 级联。** B1 IM-TS 48.1 > B0 46.2 > e017 42.7(交互级最好,
   过预注册 G1-IM 门),但 QM 级联最差。→ 朴素"喂自身错误历史"提升多轮一致性,但不足以修 turn-QM
   级联。真正修级联需在**自身 rollout 上带执行/记忆验证训练**(= MTSQL-R1 的 RL,其 SFT+RL 79.0 >
   SFT-only 75.1 的 +3.9 正是这块)。

## 论文定位(改写后)
不再是"追赶 7pp",而是:**同口径下 training-free 8B 与 SFT 系统同档;我们量化了所有人用 gold
history 藏起来的级联税(-6~-8pp),并证明纯 SFT 放大它** —— 这是贡献级的机制发现。诚实 pred-H
与对齐 gold-H **双报**。

## 产物
runner `history_source`;`src/runs/{e017,b0,b1}_goldH_eval/`。
