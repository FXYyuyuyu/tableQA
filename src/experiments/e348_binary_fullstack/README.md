# e348：二元修复 + 执行签名对齐的完整 dev（2026-11-08）

已完成，最终基线/缓存复用复核通过。事前仅选择通过 e347 双 train 的 `signature+repair`；不按新 dev 错误放宽规则。**两集六项得分均与 e345 的 signature 完全相同，单一修复的额外增益为零。**

| 数据/方案 | QM-EM | QM-TS | QM-EX | IM-EM | IM-TS | IM-EX |
|---|---:|---:|---:|---:|---:|---:|
| SParC binary_signature | 69.8254 | 74.4805 | 78.6367 | 50.4739 | 54.5024 | 59.9526 |
| CoSQL binary_signature | 63.2572 | 70.5065 | 77.3585 | 33.1058 | 40.6143 | 51.5358 |

CoSQL 相对冻结七链的 IM-TS/EX 各 +0.6826 来自 signature 已有增益，不能重复归给二元修复。SParC 仍有 TS/EX 损失，统一双集六项门 FAIL。

## 候选层验收

SParC dev 无触发；CoSQL 只有一轮（did103、tid0、concert_singer），4 个不同槽位候选触发。核心和 e286 代表池各记录这 4 个，8 条 proof 记录不能计成 8 个独立候选。

4 个候选原库与 8 个推理副本都满足局部等价门，但**原 TS 全错，修复后仍全错**；EX 原/新均对，新增 TS 正确数 0、破坏数 0。不能声称“修好了4个语义错误，只是选择器没选上”，也不能据此断言 gold 错。实体键交集只保持原候选意图，不自动解决输出粒度等其他分量。

作用面标签见 `scope_audit.json`（仅评估，gold 不进入触发）；`proof_cases.jsonl` 保存推理侧证据。后续规则若从该 dev 错例派生，必须明确 dev 依赖并用独立样本验证，不能回填为本次 train 预选。

## 全栈复现

同 e345 引擎、固定七链、独立预测历史、全部提交改写及终止聊天输入兼容处理。新 SQL 改变字面值池时单独构建 e286 副本。最终缓存 12736 项、错误 0；预测/数据/引擎哈希见 report.verification。report.protocol 为共用引擎 e345，实验身份由本目录及 `PREREG.md` 确定。

```sh
EXPERIMENT_OUT=src/experiments/e348_binary_fullstack EXPERIMENT_MODES=baseline,binary_signature PYTHONPATH=src OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 python src/experiments/e345_dev_fullstack/run.py
PYTHONPATH=src python src/experiments/e345_dev_fullstack/analyze.py src/experiments/e348_binary_fullstack
PYTHONPATH=src python src/experiments/e348_binary_fullstack/scope_audit.py
```

`PREREG.md`、`report.json`、`pred_*.sql`、`flags_*.json`、`events.jsonl`、`run.log` 全量保留；最终复核由 e345/recheck.py 顺序运行，初版归档 `before_final_reuse_check/`。不变更全局部署默认值。
