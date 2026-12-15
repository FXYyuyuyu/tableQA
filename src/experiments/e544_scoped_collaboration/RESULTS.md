# e544 双供体局部语义变更

原生三次调用，模型只生成完整 SQL。保护、双源和选择核验均单列。
自然面板从未用于 e543 的储备 按固定哈希抽取。此前讨论过的示例已排除并按同一排序替换。触发诊断单列。

| 面板 | 数据集 | 段／轮 | native | text | fact | protected_text | protected_fact | guard_only | p7 | p1 | concat | aligned | public |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| holdout | sparc | 32/108 | 75/13/86 | 75/13/86 | 75/13/86 | 75/13/86 | 75/13/86 | 75/13/86 | 75/13/86 | 75/13/86 | 75/13/86 | 75/13/86 | 75/13/86 |
| holdout | cosql | 32/112 | 86/16/93 | 86/16/93 | 86/16/93 | 86/16/93 | 86/16/93 | 86/16/93 | 86/16/93 | 86/16/93 | 86/16/93 | 86/16/93 | 86/16/93 |
| targeted | sparc | 6/18 | 17/5/17 | 17/5/17 | 17/5/17 | 17/5/17 | 17/5/17 | 17/5/17 | 17/5/17 | 17/5/17 | 17/5/17 | 17/5/17 | 17/5/17 |
| targeted | cosql | 11/41 | 33/6/36 | 33/6/36 | 33/6/36 | 33/6/36 | 33/6/36 | 33/6/36 | 33/6/36 | 33/6/36 | 33/6/36 | 33/6/36 | 33/6/36 |

分数单元依次是 QM 正确轮／IM 正确段／候选覆盖轮。

| 面板 | 数据集 | 对照 | P6 赢／输 | QM 赢／输 | IM 赢／输 | IM 差的 95% 区间 pp | 覆盖赢／输 |
|---|---|---|---:|---:|---:|---:|---:|
| holdout | sparc | protected_fact-fact | 2/0 | 0/0 | 0/0 | [+0.00, +0.00] | 0/0 |
| holdout | sparc | protected_fact-protected_text | 0/0 | 0/0 | 0/0 | [+0.00, +0.00] | 0/0 |
| holdout | sparc | protected_fact-guard_only | 0/0 | 0/0 | 0/0 | [+0.00, +0.00] | 0/0 |
| holdout | sparc | protected_fact-native | 1/0 | 0/0 | 0/0 | [+0.00, +0.00] | 0/0 |
| holdout | sparc | aligned-concat | 0/0 | 0/0 | 0/0 | [+0.00, +0.00] | 0/0 |
| holdout | sparc | aligned-public | 1/0 | 0/0 | 0/0 | [+0.00, +0.00] | 0/0 |
| holdout | sparc | aligned-p1 | 0/0 | 0/0 | 0/0 | [+0.00, +0.00] | 0/0 |
| holdout | sparc | aligned-p7 | 1/0 | 0/0 | 0/0 | [+0.00, +0.00] | 0/0 |
| holdout | sparc | aligned-native | 1/1 | 0/0 | 0/0 | [+0.00, +0.00] | 0/0 |
| holdout | cosql | protected_fact-fact | 0/0 | 0/0 | 0/0 | [+0.00, +0.00] | 0/0 |
| holdout | cosql | protected_fact-protected_text | 0/0 | 0/0 | 0/0 | [+0.00, +0.00] | 0/0 |
| holdout | cosql | protected_fact-guard_only | 0/0 | 0/0 | 0/0 | [+0.00, +0.00] | 0/0 |
| holdout | cosql | protected_fact-native | 0/0 | 0/0 | 0/0 | [+0.00, +0.00] | 0/0 |
| holdout | cosql | aligned-concat | 0/0 | 0/0 | 0/0 | [+0.00, +0.00] | 0/0 |
| holdout | cosql | aligned-public | 0/0 | 0/0 | 0/0 | [+0.00, +0.00] | 0/0 |
| holdout | cosql | aligned-p1 | 0/0 | 0/0 | 0/0 | [+0.00, +0.00] | 0/0 |
| holdout | cosql | aligned-p7 | 0/0 | 0/0 | 0/0 | [+0.00, +0.00] | 0/0 |
| holdout | cosql | aligned-native | 0/0 | 0/0 | 0/0 | [+0.00, +0.00] | 0/0 |
| targeted | sparc | protected_fact-fact | 0/0 | 0/0 | 0/0 | [+0.00, +0.00] | 0/0 |
| targeted | sparc | protected_fact-protected_text | 0/1 | 0/0 | 0/0 | [+0.00, +0.00] | 0/0 |
| targeted | sparc | protected_fact-guard_only | 0/1 | 0/0 | 0/0 | [+0.00, +0.00] | 0/0 |
| targeted | sparc | protected_fact-native | 0/1 | 0/0 | 0/0 | [+0.00, +0.00] | 0/0 |
| targeted | sparc | aligned-concat | 0/0 | 0/0 | 0/0 | [+0.00, +0.00] | 0/0 |
| targeted | sparc | aligned-public | 0/1 | 0/0 | 0/0 | [+0.00, +0.00] | 0/0 |
| targeted | sparc | aligned-p1 | 0/1 | 0/0 | 0/0 | [+0.00, +0.00] | 0/0 |
| targeted | sparc | aligned-p7 | 0/0 | 0/0 | 0/0 | [+0.00, +0.00] | 0/0 |
| targeted | sparc | aligned-native | 0/1 | 0/0 | 0/0 | [+0.00, +0.00] | 0/0 |
| targeted | cosql | protected_fact-fact | 0/1 | 0/0 | 0/0 | [+0.00, +0.00] | 0/0 |
| targeted | cosql | protected_fact-protected_text | 0/1 | 0/0 | 0/0 | [+0.00, +0.00] | 0/0 |
| targeted | cosql | protected_fact-guard_only | 0/0 | 0/0 | 0/0 | [+0.00, +0.00] | 0/0 |
| targeted | cosql | protected_fact-native | 0/1 | 0/0 | 0/0 | [+0.00, +0.00] | 0/0 |
| targeted | cosql | aligned-concat | 0/0 | 0/0 | 0/0 | [+0.00, +0.00] | 0/0 |
| targeted | cosql | aligned-public | 0/0 | 0/0 | 0/0 | [+0.00, +0.00] | 0/0 |
| targeted | cosql | aligned-p1 | 0/0 | 0/0 | 0/0 | [+0.00, +0.00] | 0/0 |
| targeted | cosql | aligned-p7 | 0/0 | 0/0 | 0/0 | [+0.00, +0.00] | 0/0 |
| targeted | cosql | aligned-native | 0/1 | 0/0 | 0/0 | [+0.00, +0.00] | 0/0 |

| 面板 | 数据集 | 保护可发轮／先于或等于首错段 | 双源轮／先于或等于首错段 | 两源绑定不同 | 选择核验改选 |
|---|---|---:|---:|---:|---:|
| holdout | sparc | 10/1 | 5/0 | 0 | 0 |
| holdout | cosql | 2/1 | 1/1 | 0 | 0 |
| targeted | sparc | 8/1 | 8/1 | 0 | 0 |
| targeted | cosql | 12/3 | 11/3 | 0 | 0 |

| 评估集合 | 数据集 | 同前缀位点 | 原生 P6 | 公共等长 | P7 | P1 | 拼接 | 对齐 | 对齐独有新增池覆盖 |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| targeted | sparc | 6 | 5 | 5 | 5 | 5 | 5 | 5 | 0 |
| natural | sparc | 5 | 2 | 3 | 2 | 3 | 3 | 3 | 0 |
| targeted | cosql | 11 | 7 | 7 | 7 | 7 | 7 | 7 | 0 |
| natural | cosql | 1 | 1 | 1 | 1 | 1 | 1 | 1 | 0 |

固定历史的各配对位点完全共用前缀。公共等长版的提示长度由服务端 token 用量核对。

| 面板 | 数据集 | 臂 | 逻辑调用 | 实跑 P6 | 已归档输入 | 新输入／输出 | P6 壁钟中位数秒 |
|---|---|---|---:|---:|---:|---:|---:|
| holdout | sparc | native | 324 | 19 | 555834 | 47212/13741 | 19.68 |
| holdout | sparc | protected_fact | 324 | 19 | 555834 | 48747/11471 | 20.00 |
| holdout | sparc | aligned | 324 | 9 | 578747 | 25488/7184 | 18.97 |
| holdout | cosql | native | 336 | 5 | 662043 | 16130/2769 | 20.88 |
| holdout | cosql | protected_fact | 336 | 5 | 662043 | 16476/3280 | 22.71 |
| holdout | cosql | aligned | 336 | 2 | 673192 | 5244/869 | 19.81 |
| targeted | sparc | native | 54 | 12 | 112991 | 41249/9329 | 10.19 |
| targeted | sparc | protected_fact | 54 | 12 | 112991 | 42446/9722 | 25.16 |
| targeted | sparc | aligned | 54 | 12 | 112991 | 43168/9273 | 9.52 |
| targeted | cosql | native | 123 | 18 | 224341 | 53144/12574 | 1.23 |
| targeted | cosql | protected_fact | 123 | 18 | 224341 | 55055/12168 | 23.36 |
| targeted | cosql | aligned | 123 | 18 | 224341 | 55808/11734 | 0.10 |

sparc 原自然及触发面板共 125 轮，程序提取用时 0.47 秒，执行缓存未命中 158 次，值探查未命中 29 次。全训练镜像强互补审计 813 轮，双异质组件通过 0 轮。

cosql 原自然及触发面板共 157 轮，程序提取用时 0.94 秒，执行缓存未命中 199 次，值探查未命中 42 次。全训练镜像强互补审计 1458 轮，双异质组件通过 0 轮。

## 开发回归与结论

- SParC 117 的保护原话、保护同伴和通用历史提醒均保留 `Price < 50` 与新绑定 `County = 'Monterey'`，通过 TS。两个无保护卡均漏掉价格条件。原生 P6 本来也通过。作用域核对确实能对准该失例，这里没有同伴来源独有的效果。
- CoSQL 435 的第一轮 P6 SQL 相同。固定此前用户问题及该 SQL，下一轮正确性随上一轮进入模型的 OPS 文本切换。再下一轮保持 OPS 交叉，正确性改为随上一轮 SQL 切换。该反事实检验只涉及提交到提示中的可见状态。
- 保护事实在 SParC 留出集相对无保护事实净修复 P6 两轮，并与带保护原话卡、通用历史提醒取得相同 P6 正确总数。所有自然对话的最终逐轮和整段对照均无翻转。共用选择核验在两种面板均无改选。
- 同源共同对象为双源包提供了可核验的联系，不过所有进入实验的双源卡都相当于两条链已经使用同一局部绑定。删除、并列、对齐与等长公共对照没有产生联合独有覆盖。此实验主要排除重复证据的组合收益。
- 同轮更严格的异质成分筛选额外查看了完整镜像。它同时要求 P7 独有投影或运算、P1 独有范围值、相同物理表和明确修改词，在 SParC 的 813 和 CoSQL 的 1,458 个追问上均为零。这是当前可验证生产规则的覆盖结果。后续若继续，先用不同组件间的键和作用域关系识别可合并的部分，并作无需 TS 的触达率审计。只有发现确实独有的两段信息后，才有必要比较对齐与拼接。
