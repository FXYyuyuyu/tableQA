# e384 SParC train 首轮筛查

完整420首轮；QM为首轮准确率。IM未计算，尚未完整生成对话。原始模型历史无追问输入。

|类别|方式|QM-EM|QM-TS|QM-EX|
|---|---|---:|---:|---:|
|single|p6_control|72.3810|80.9524|84.2857|
|single|rewrite|72.3810|79.5238|82.3810|
|single|scope|70.2381|79.2857|82.6190|
|pool|baseline|78.8095|85.0000|86.9048|
|pool|copy_p6|78.5714|84.7619|86.6667|
|pool|p6_control|78.5714|84.7619|86.6667|
|pool|rewrite|78.8095|85.0000|86.9048|
|pool|scope|78.5714|84.5238|86.4286|

新增覆盖和实际选中：
{"p6_control": {"new_covered": [], "selected": []}, "rewrite": {"new_covered": [], "selected": []}, "scope": {"new_covered": [], "selected": []}}

TS通过的新覆盖须语义审核，不能自动宣称新候选已验收。完整明细见report.json。
