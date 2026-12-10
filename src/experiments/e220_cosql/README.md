# e220 CoSQL dev 跨数据集验证(2026-10-12)
SParC 上的部署栈原样移植到 CoSQL dev(293 段 / 1007 轮;20 个库与 SParC dev 逐字节相同)。
- 生成:8 条池链 + A7 + e055fp 首轮经验链,配置同 SParC(`cfg/*.yaml`,运行名 `e220c_*`);转移检索与首轮检索索引用 CoSQL train 重建(`build_first_emb_cosql.py`)。
- 跨数据集资源(来自 SParC train,未在 CoSQL 上重做):经验库(e212 bank_full)、A7 操作目录、链式改写示例库、R1 连接支持、剪枝/偏好规则。
- 部署栈:`multiswap_det.py`(DS=cosql、CACHE=cache_cosql.jsonl),**否定轮路由关闭**(它需两遍生成)。SParC 回归:改造后复现 e215 74.15,0 轮改变(`regress_sparc.log`)。
- **评测口径坑**:`data/cosql/database-testsuite` 每库只有原库一个文件 ⇒ 官方 TS ≡ EX(第一次跑出 QM-TS 76.07 = QM-EX)。改用 SParC 扩充库评 TS(同 20 库),
  `multiswap_det.py` / `compare_h1.py` / `stack_portable.py` 已改;`im_boot.py`(first_error.ts 本就用 SParC 扩充库)与官方 IM-TS 一致(39.59 vs 39.60)。

## 单链(TS,R1/R2 后,`chan_eval_cosql.json`)
| 链 | 首轮 | 追问 | 全量 |
|---|---|---|---|
| A7 | 69.97 | 64.57 | **66.14** |
| e055fp | 68.60 | 63.59 | 65.04 |
| e170 | 69.97 | 62.89 | 64.95 |
| e055fp + 首轮经验 | 70.99 | 61.62 | 64.35 |
| plan2 | 68.60 | 60.36 | 62.76 |
| chainrw | 67.92 | 59.80 | 62.16 |
| e005 / e007 | 64.51 / 64.16 | 59.94 / 59.24 | 61.27 / 60.68 |
| compedit | 69.28 | 56.16 | 59.98 |
| edit | 58.70 | 45.80 | 49.55 |
Rose-SQL 表 1 的 Qwen3-8B base CoSQL QM-TS 60.66。

## 完整栈(官方六指标)
| 池 | QM-EM | QM-EX | QM-TS | IM-EM | IM-EX | IM-TS |
|---|---|---|---|---|---|---|
| e170 | 57.80 | 76.07 | **68.82** | 29.40 | 49.50 | **39.60** |
| T1(A7 换 e007) | 58.09 | 76.27 | 68.82 | 29.00 | 50.20 | 38.90 |
| e215(T1 + 首轮经验) | 56.50 | 76.46 | 68.52 | 27.30 | 49.80 | 37.50 |
| Rose-SQL(8B) | 63.16 | 74.48 | 68.62 | 36.18 | 50.85 | 41.30 |
- e170 对 Rose:QM-TS +0.20、QM-EX +1.59;IM-TS −1.70、IM-EX −1.35、QM-EM −5.36、IM-EM −6.78。
- T1 对 e170:9/9,IM 整段 3/5;e215 对 T1:13/16,IM 整段 3/7(P(ΔIM>0)=6.8%)。SParC 上的两次增益在 CoSQL 都不迁移。
- 经验链在 CoSQL:首轮 +2.39(17/10,与 SParC +1.19 同向),追问 −1.96(SParC +1.15)⇒ 首轮经验的方向迁移,但改变后的首轮作为历史在 CoSQL 追问上反伤。
脚本:`stack_cosql.sh`、`compare_cosql.sh`(日志 `stack_cosql.log` / `compare_cosql.log`)。
