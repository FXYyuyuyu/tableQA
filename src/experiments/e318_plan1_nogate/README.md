# e318 新配置:plan2 两步一次调用 + 去首轮经验 + 去 A7 门控(用户 2026-10-26)

## 动机
- 用户指出:plan2 一直要求"计划与 SQL 分两步、但在一次调用中完成"。实现(e103 起)却是两次调用:
  - 第 1 次带推理,只出五行计划;
  - 第 2 次无推理,只看计划写 SQL。
- 现加开关 `plan_single_call`(`src/mtsql/config.py`、`src/mtsql/gen/paradigms.py`,备份 `.bak_e318`;默认关 = 原行为逐字不变)。
  - 同一回复先写 INTENT / TABLES / FILTERS / OPERATIONS / PROJECTION,再写 SQL 行。
- 首轮经验:train IM −0.71、CoSQL −0.79 / −1.71,去掉。
- A7 门控:用户要求去掉,由共识纠偏承担。
- 形状 / 取值提示保留(SParC 两划分为正,CoSQL −0.40 / −0.34)。

## 池(其余槽同 e316 重建基线,当前代码 + 干净引擎)
| 槽 | SParC dev | train 镜像 | CoSQL |
|---|---|---|---|
| 0 无经验六行 | e312d_p0 | e312t_p0 | e316c_p0 |
| 1 plan2 一次调用 | **e318d_plan1** | **e318t_plan1** | **e318c_plan1** |
| 2 edit | e316r_e139_edit | e147_edit | e316c_edit |
| 3 e170 + 形状 / 取值 | e316r_e224d_e170_fix | e170_shapefirst_vhfollow | e316c_e170fix |
| 4 e005 | e316r_e139_e005 | e147_e005 | e316c_e005 |
| 5 先定操作(无门控,保留链内形状修正) | e313d_p5 | **e318t_a7ng** | **e318c_a7ng** |
| 6 chainrw | e316r_e142_chainrw_bankv2 | e147_chainrw_v2 | e316c_chainrw |
| 7 compedit | e312d_p7 | e147_compedit | e316c_compedit |

## 流程与评估
`run.sh`(等 e316 P4 恢复 8B 且引擎一致):
1. 冒烟 2 段;
2. 5 条新运行;
3. 三处同步 τ = 5;
4. `eval.sh` / `eval_rep.py`,对照如下:
   - SParC dev 对重建冻结(e316rbs),同步 vs 不同步,分层与区间;
   - CoSQL 对冻结(e316cfz)与纯范式(e316cps),分层与区间;
   - train 复刻栈;
   - 单链一次 vs 两次调用。

重点:CoSQL QM-TS 与 IM 能否改善。日志 `run.log`,结果 `result_dev.log`、`result_cosql.log`、`result_rep.log`。

## 结果(2026-10-27;dev 同步首次日志为空、10-27 补跑;正式栈 = R1/R2/R4 + 投票 + e286 + 写法改写 + H1b,dev 含否定轮路由)
| 正式栈 | QM-EM | QM-TS | QM-EX | IM-EM | IM-TS | IM-EX |
|---|---|---|---|---|---|---|
| SParC dev 重建冻结(同步) | 69.49 | 74.81 | 78.89 | 48.60 | 54.50 | 60.70 |
| SParC dev e318(同步) | 67.83 | 72.49 | 77.89 | 47.40 | 52.10 | 59.70 |
| SParC dev e318(不同步) | 68.08 | 72.82 | 78.05 | 48.10 | 52.80 | 60.20 |
| CoSQL 冻结(同步) | 61.47 | 68.72 | 76.17 | 30.40 | 37.20 | 49.10 |
| CoSQL e318(同步) | 61.57 | 68.92 | 76.46 | 31.10 | 37.90 | 50.20 |
| CoSQL e318(不同步) | 61.67 | 69.02 | 76.56 | 31.40 | 38.60 | 50.90 |
| CoSQL 纯范式(同步,参照) | 62.36 | 69.12 | 76.66 | 31.70 | 38.60 | 50.50 |
- SParC dev 对重建冻结 −2.33 QM-TS / −2.40 IM-TS(轮 23/51,P=0.7%)⇒ QM-TS 72.49 < Rose 72.73;CoSQL 对冻结 +0.20 / +0.70,但仍低于纯范式。
- train 镜像(复刻栈):冻结 73.56/51.43 → e318 73.64/52.38(同步 = 不同步)。
- 单链 plan2 一次 vs 两次调用(复刻栈):train 68.78 vs 66.50、SParC dev 66.17 vs 67.00(首轮 73.70 vs 76.07)、CoSQL 65.24 vs 63.26。
- 拆解(另一会话,复刻栈不同步,对重建池):去首轮经验 −0.75/−1.42、plan1 −0.75/+0.24(全在首轮)、去门控 −0.25/−0.24。
- ⇒ 附加物在 SParC 上是 QM 领先的来源、在 CoSQL 上为负;不存在一套在两数据集都超 Rose QM 的统一配置。
