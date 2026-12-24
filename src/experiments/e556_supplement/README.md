# e556 | PRESS-SQL 开发集补充实验

[统计报告](REPORT.md) · [案例及 SQL](CASES.md) · [分层图](breakdown.pdf) · [论文表格](breakdown.tex)

复现依赖仓库现有的 e273、e393–396、e474–475、e548b、e552、e553、e555 轨迹和评测库。在仓库根目录执行。以下读取本机实验归档，数据集、模型和中间缓存未打包。

```sh
. src/experiments/e552_scale/env.sh
h=src/experiments/e556_supplement
python "$h/devrows.py"
python "$h/prefix.py"
python "$h/tables.py"
/data/fxy/envs/gpu_env1/bin/python "$h/plot.py"
python "$h/meter.py"
python "$h/cost.py"
python "$h/timing.py"
python "$h/cases.py"
python "$h/details.py"
python "$h/casebook.py"
python "$h/verify.py"
python "$h/summary.py"
```

- devrows.py 核验 e555 与 e548b 后导出逐轮记录、分档题数和正确数。prefix.py 为独立的固定对话集合分析。
- meter.py 重建 SC 提示并重分词，按种子并行并可复用逐槽 CSV。cost.py 读取服务端私链复跑和正式公共链的请求记录。timing.py 另行计时，不用测试套件充当推理过程。verify.py 从 e548b 的实际扰动缓存复核 SParC 160。
- 六槽历史实验由 history.py sparc、history.py cosql 在 8017 上复用相同前缀并在线生成其余位置。两集完整后运行 score.py history 0。输出在 qhistory_0。
- 跨家族实验由 base.py 计算模型自己的单采样基线，score.py all 0 生成六链结果和触发位置。incremental.py llama 0 验证增量选择与完整六链在所有触发对话上的一致性。run_llama.py 会临时切换本机 8018 的空闲服务并在退出时恢复。它按 public.py 与 score.py llama STEP 迭代，只有 verified.json 为空列表才接受结果。公共历史发生变化时重做对应生成。summary.py 只在这些在线实验完成后输出对应表。

跨家族完成后执行 validate_llama.py、summary.py、package.py，得到逐轮配对标签、配对效应与汇总压缩包。压缩包内 scripts/ 的脚本按原仓库的 src/experiments/e556_supplement/ 相对目录使用。paired_labels.csv 中 six 和 witness 是 Qwen3 正式主表两臂，sixprivate 和 sixshared 是另行配对的历史干预，sixllama 和 publlama 是 Llama 的六链与完整方法。后缀 hits 和 K 分别表示通过 TS 的候选数和当轮实际池大小。paired_effects.csv 中 wins 与 losses 均按 after 相对 before 统计。仅对整段做双侧精确符号检验，避免把同段多轮当成独立样本。
