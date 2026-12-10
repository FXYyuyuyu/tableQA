# e345：e344 与官方候选预处理的完整 dev 确认（2026-11-08）

已完成，最终缓存复用核查通过；没有新模型调用。**CoSQL 出现相对冻结七链六指标均不降的新实测配置，但没有同一方案在两集六项全面超越。** 保留冻结比较基线，不自动变更部署默认值。用户明确授权本次 dev；e344 旧 train 门仍记 FAIL，不能改写为预登记成功。

固定 SParC 1203 轮/422 段、CoSQL 1007 轮/293 段；七链各自预测历史不变，运行完整核心选择、e286、H1b 与 W 提交改写。指标单位 %，差值单位百分点。精确 IM 按完整对话数计算；历史报告先将比例舍入到三位小数，例如 CoSQL 39.9 对应精确 39.9317，这不是新收益。

## 预定处理

- `signature`：共识及代表选择执行取证时用官方 `remove_distinct(postprocess(SQL))`；保留候选/提交 SQL，原本执行不合法的候选仍拒绝。
- `candidate`：既有候选修复后、选择前，候选也替换成官方预处理 SQL；重新执行完整选择栈。
- `repair_coverage`：基线复刻时发现正式核心与 e286 的 R4 覆盖不一致，在任何新成绩产生前另登记此工程消融；统一使用完整既有 R1/R2/R4/UNCAST 候选。

所有处理统一作用全体样本，不扫描槽位/阈值或按库开关；评测器、gold 和样本不变。合法预处理收益全部按系统收益计入。

## 正式 dev 六指标

SParC：

| 方案 | QM-EM | QM-TS | QM-EX | IM-EM | IM-TS | IM-EX |
|---|---:|---:|---:|---:|---:|---:|
| 冻结七链基线 | 69.6592 | 74.5636 | 78.8030 | 49.5261 | 54.7393 | 60.4265 |
| signature：取证时预处理 | 69.8254 | 74.4805 | 78.6367 | 50.4739 | 54.5024 | 59.9526 |
| candidate：候选预处理 | 69.6592 | 74.5636 | 78.6367 | 49.5261 | 54.7393 | 59.9526 |
| repair_coverage：补齐既有修复 | 69.6592 | 74.5636 | 78.8030 | 49.5261 | 54.7393 | 60.4265 |

CoSQL：

| 方案 | QM-EM | QM-TS | QM-EX | IM-EM | IM-TS | IM-EX |
|---|---:|---:|---:|---:|---:|---:|
| 冻结七链基线 | 63.2572 | 70.5065 | 77.3585 | 33.1058 | 39.9317 | 50.8532 |
| signature：取证时预处理 | 63.2572 | 70.5065 | 77.3585 | 33.1058 | 40.6143 | 51.5358 |
| candidate：候选预处理 | 63.6544 | 70.8044 | 77.3585 | 32.7645 | 41.2969 | 51.5358 |
| repair_coverage：补齐既有修复 | 63.2572 | 70.5065 | 77.3585 | 33.1058 | 39.9317 | 50.8532 |

CoSQL `signature`：IM-TS 与 IM-EX 各 +0.6826（各新增 2 段，0 段损失），其余四项持平。TS 逐轮 2 胜/2 负，说明整段增益来自错误分布改变，不能用 QM 持平抹去。TS 整段精确双侧配对 p=0.5，对话 bootstrap 95% CI [0,1.7065]，按数据库 bootstrap [0,1.6043]。

CoSQL `candidate`：QM-TS +0.2979、IM-TS +1.3652（4 段新增、0 段损失），但 IM-EM −0.3413；是 TS 优先的观察最优点，不能称六项全面提升。TS 逐轮 5 胜/2 负，整段精确双侧配对 p=0.125（单侧 0.0625），对话 bootstrap [0.3413,2.7304]、按数据库 bootstrap [0.3268,2.6667]。小样本且探索性 dev，不宣称显著 SOTA。

SParC `signature` 的 IM-EM +0.9479，但 IM-TS −0.2370、IM-EX −0.4739；`candidate` 的 EM/TS 持平、EX 下降。`repair_coverage` 两集六项均持平。不能事后拼接“SParC 基线 + CoSQL 新方式”并称其为预选统一算法。

## 基线复刻与执行保护

首次简化代理与正式 SParC 核心有 11 轮不符，即停止且未报告成绩。最终 `formal_candidates()` 复刻原脚本的 channel R1/R2 缓存和旧池/API 路由 R4 覆盖，再分别重建 e286 的 fresh prepare 候选。核心逐轮对齐现役 `_S.sql`；受干预轮 e286 对齐 `_X.sql`；全量提交对齐 `_em.sql`。

CoSQL 两条字面终止聊天输入 `* I have left the chat *`（索引 120/690）的当前缓存与既有提交不一致。所有处理统一固定既有 `SELECT *` 响应，仍保留在评测全集中；触发只看输入，不看 gold。此兼容处理不产生新收益。

e286 推理取证仅用候选字面值与数据库构建 8 个副本（seed `infer-{qi}-{k}`），不用 gold。仅当核心 SQL、代表 SQL、胜出成员及成员列证据均完全相同时，才复用既有 e286 结果；字面值池不同则分开构建副本。`recheck.py` 顺序复核 e345/e348，最终预测哈希、数据哈希与引擎哈希见 report.verification，初版结果留在 `before_final_reuse_check/`。

单一复用的 8 工人进程池；进程地址空间增量 1GiB、SQLite 10 秒进度上限（推理副本 5 秒）、任务 180 秒上限。官方标签函数不变，仅包只读连接与超时保护。超时/内存不足是 unknown，禁止产生成绩；最终 e345 缓存 12551 项、错误 0。原有核心签名执行最多取 20000 行，保持与冻结选择器相同的实现；不是等价证明。官方 TS/EX 标签走完整官方比较函数。

## 分轮与后续

SParC 两预处理方式首轮 TS 均为 1 胜/1 负，未解决首轮差距。CoSQL `candidate` 的第二轮 3 胜/0 负，第一轮 1/1、第三轮 1/1、第四轮及以后 0/0；本次增益不能归因于深轮继承已解决。

冻结 train 的六类筛选/继承审计见 [e346](../e346_evidence_filter/README.md)，有作用面的二元集合修复见 [e347](../e347_binary_set/README.md)，组合完整 dev 见 [e348](../e348_binary_fullstack/README.md)。当前冻结比较基线与观察最优点分开记于 [BEST_RESULTS](../../../docs/BEST_RESULTS.md)。

## 复现与产物

环境 `/home/fxy/software/miniconda3/envs/CoE-SQL/bin/python`，仓库根目录：

```sh
PYTHONPATH=src OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 python src/experiments/e345_dev_fullstack/run.py
PYTHONPATH=src python src/experiments/e345_dev_fullstack/analyze.py
```

`run.py` 为完整复刻/评测引擎；`analyze.py` 从预测文件及逐 SQL 官方标签重新聚合分轮、配对检验与按库 CI；`report.json` 为完整数字，`flags_*.json` 为逐轮标签，`pred_*.sql` 为按对话分段提交，`events.jsonl` 为变化证据，`PREREG.md` 保留事前定义与工程补记。
