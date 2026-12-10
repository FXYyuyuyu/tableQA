# 固定模型回复的历史解析兼容性回放

对 e396 独立历史 8B 的两套完整开发集逐轮重放已记录的 response 字段。每个候选一律调用 e363 归档的 structured_postprocess，同样采用当前的 scoped 取值策略、原槽配置的形状修正和 e396 正式选择与提交。原对话历史固定为实际生成时的历史。生成日志中的 response 可能已经包含原槽写回的输出列修正。该实验衡量在既有轨迹上恢复旧解析流程能找回多少分，包含连接、投影、提取和尾部截断等旧行为。它不单独识别某条规则的作用，也不评估未来轮次读取兼容解析输出后的表现。

对照为原 e396 independent，另以原始冻结输入核验 e358。报告双集所有六指标、逐轮和逐段的 TS 赢输与按对话配对区间。此次分析由已观察到的开发集版本差异引出，作为事后敏感性实验。全开发集使用同一解析器。复现命令从仓库根目录运行。

```sh
PYTHONPATH=src:. PYTHONHASHSEED=0 MTSQL_PARSER_POLICY=fk MTSQL_VALUE_SNAP_POLICY=scoped /data/fxy/envs/CoE-SQL/bin/python src/experiments/e396_dev_history/parser_replay/check_control.py
PYTHONPATH=src:. PYTHONHASHSEED=0 MTSQL_VALUE_SNAP_POLICY=scoped /data/fxy/envs/CoE-SQL/bin/python src/experiments/e396_dev_history/evaluate.py parser_replay
/data/fxy/envs/CoE-SQL/bin/python src/experiments/e396_dev_history/parser_replay/summarize_replay.py
```
