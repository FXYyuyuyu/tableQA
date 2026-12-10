固定 e396 Qwen3-8B 两开发集独立轨迹为对照。只在上一轮本链无 SQL 或原库执行状态非 ok 且原库胜组至少四票时，把胜组代表的 SQL 临时写入该链的上一轮记录，再生成本轮；成功执行的空结果不触发。保留已有历史文本，仅替换末尾 SQL 字段，无字段则附加。后续按本臂输出递推。复用与对照相同历史的槽；不变的整段原样复用。固定原解析 FK/scoped、温度、七链和选择提交算法。报告全开发集 QM/IM、覆盖、配对区间以及实际干预规模。Rose-SQL 仅比较公开点估计。

从仓库根目录设置 PYTHONPATH=src:. 和 PYTHONHASHSEED=0，在 CoE-SQL 环境下依次运行 rescue_generate.py sparc 与 rescue_generate.py cosql，再运行 evaluate.py rescue 和 rescue/report_rescue.py（均相对 e396_dev_history 目录）。组内执行签名、选择及正式标签沿用 e396。对照 SQL 不变的前缀直接沿用原库胜者；改变 SQL 后以本臂重新计票。按输入历史摘要复用相同链的回复。所报告区间按对话配对，含 10,000 次重采样。
