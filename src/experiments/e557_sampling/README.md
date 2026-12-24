# e557 · SC@6 与配对 IM-TS 验证

工作区内从仓库根目录执行。依赖 Qwen3-8B 的 e394 运行清单、原始 traces、官方测试库和 e396、e475、e547、e548b–d、e552、e555 的历史记录，不发起新模型请求。

```sh
. src/experiments/e552_scale/env.sh
h=src/experiments/e557_sampling
python "$h/sampling.py"
python "$h/resultvote.py"
python "$h/full.py"
python "$h/infer.py"
python "$h/exact.py"
python "$h/paper.py"
(cd "$h" && pdflatex -halt-on-error preview.tex)
```

- sampling.py 按同一提示的固定种子顺序取前 k 个样本，部署时每个样本保留自己的历史。以 SQL 文本众数选出候选，平票取最早出现者。与 e555 逐轮核对首样本及六条多样化链的提交和 TS。重复采样与 SC@6 是同一系列，后者指六次采样经一致性投票提交。不同 k 之间是嵌套样本，不能当成独立实验。
- resultvote.py 在两个原始池上按原库结果行多重集和列数聚类。空结果按列名区分，最多取 20,000 行，失败不投票，平票或选代表按槽序，均保留相同的提交保护。full.py 通过 e552 复用实际修复器、双视图选择、扰动验证和最终保护，并逐项检查六个采样槽的 TS。所有原始轨迹以数据库、对话、轮次和问句对齐。
- coverage.csv 的 mean_subset_cov 是同一池内所有大小为 k 的子集的平均覆盖率，prefix_cov 是取前 k 个的覆盖率。每题有 m 个正确槽时，平均覆盖贡献为 1−C(6−m,k)/C(6,k)。scores.csv 的 QM/IM 按固定前缀提交计算。turns.csv 记录提交 TS。
- paired_im.csv 的 after 减 before 为 IM 百分点。每个数据集对完整对话做 100,000 次配对百分位 bootstrap，固定 NumPy 随机种子 557。合并结果在两个切分内各自抽取 422、293 段，以 715 段为分母，按对话数加权。db_low、db_high 是从共同的 20 个库有放回抽 20 次，两集同步抽相同库及其全部对话并重算分母的稳健性分析。exact_bootstrap.csv 另以单段贡献 −1、0、1 的经验概率卷积验证对话 bootstrap 百分位，不受模拟次数影响。exact_p 是对整段不一致对的双侧精确符号检验，未校正多重比较。分布离散时两种推断的边界可能不同。
- 六链底座与公共仲裁的比较衡量整套机制，包含额外调用。同位置只读问句对照固定调用量，仍同时改变消息、模板与检索。e548d 只去掉第四例的结构匹配分，保留分歧维度判断。不可把这些对照解释成分别识别了公共历史、横向证据与检索的独立贡献。
- 复用同一开发集所得区间只量化样本组成变化，不包含重新生成的随机性、调参和方法筛选的不确定性。两个切分的合并结果为探索性汇总。
