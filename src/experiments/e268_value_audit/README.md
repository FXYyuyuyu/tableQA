# e268 取值审计 + R2 匹配优先级修正(用户第 3 点)—— ✓ 六指标不降,5/0
## 现状(回答"取值不匹配是否已解决")
- 生成时:`value_snap`(runner,8 链均开)把只差大小写的字面值统一成库中原样(`schema/value_index.py::snap_literals`)。
- 部署栈:R2(e022 `repair_value`,`chan_eval` 对每个候选施加)把值域外字面值换成唯一的库中近似值(包含匹配 > difflib ≥0.75),用库中原样大小写。
  例:'North Carolina'→'NorthCarolina'、'Timothy'→'Timmothy'、'engineering'→'engineer' 在部署提交里都已改对(这几轮答错是投影)。
## 审计(`audit.py`,现役答错 300 轮)
只差取值 8 轮:'Anguila'→'Ila'(1)与 'amc hornet sporabout (sw)'→'amc hornet'(4,同一段)是 R2 误配 —— 唯一包含匹配先于拼写相似,
短库值被包含在字面值里就被选中;'germany'(库存小写,gold 写 'Germany')/ 'Distric'(gold 拼错)/ 90000(gold 写错)= 标注问题。
## 修正(`repair.py` 开关 `R2_PREC=1`,默认关)
值域外字面值先找拼写高度相似的库值(difflib ≥0.85,领先第二名 >0.05),没有再走原规则(保留 'Florida'→'FL'、'Monterey County'→'Monterey' 等缩写匹配,train 上 8 个候选轮靠它)。
J5(`j5.py`,`USE_FLAG=1`):train e247t5 8 链全部轮与现役逐字相同(0 处不同);dev 8 链候选 32 处不同,改对 31 / 改错 0。
(表感知值域 + 只允许"库值更长"的包含匹配的 v2 版本在 train 上改错 8 处,已放弃;问句对照截断规则两划分零开火,已删除。)
## 部署(`run.sh` → `stack_r2p.sh`,候选缓存 `chan_eval_r2p.json`)
| | QM-EM | QM-TS | QM-EX | IM-EM | IM-TS | IM-EX |
|---|---|---|---|---|---|---|
| 现役 e241 | 67.58 | 75.06 | 79.14 | 46.40 | 54.50 | 60.70 |
| **e268** | 67.58 | 75.48 | 79.55 | 46.40 | 54.70 | 60.90 |
提交改变 9 轮,赢/输 5/0;G1–G3 PASS,G4 P=88%(样本小)。QM-TS 首次超过 Rose gpt-oss-20b(75.30)。
