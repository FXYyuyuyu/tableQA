# e358：保留候选池的契约选择，统一双dev

已完成。两集使用完全相同的新增选择规则，原七链候选SQL/票数均不变；e357原冻双train过门后只确认此一个新臂。相对冻结e336/e335ng，双集六项非下降且有IM正增，验收PASS。

| 数据/方案 | QM-EM | QM-TS | QM-EX | IM-EM | IM-TS | IM-EX |
|---|---:|---:|---:|---:|---:|---:|
| SParC 基线 / typed_select | 69.6592 | 74.5636 | 78.8030 | 49.5261 | 54.7393 | 60.4265 |
| CoSQL 基线 | 63.2572 | 70.5065 | 77.3585 | 33.1058 | 39.9317 | 50.8532 |
| CoSQL typed_select | 63.2572 | **70.6058** | 77.3585 | 33.1058 | **40.2730** | 50.8532 |

CoSQL TS新增1轮/1段正确、0损失（270 museum_visit第2轮），其余四项持平；SParC六项全持平。该轮在原池已有与完整范围契约相容的槽0/5/6，选其中已有答案，不覆盖LIMIT候选。e286仍按原池索引取得成员、依据新代表执行取证后继续既有写法多数与W/H1b；完整baseline预测逐字节一致，代码/输入/预测哈希见verification.json，unknown0。

得分与e356修复版相同；本版保留原SQL与候选标签，不发生e355中3个train/2个dev原候选被改错以及train覆盖丢失。完整原池仍可供其他选择证据使用。就当前统一增益点而言，优先保留这个选择版本；全局默认生成器与冻比较基线暂不更改，新链试验e350已按其事前冻结比较完成，主臂双位置FAIL、未进dev，不外推两者可加。

## 证据与边界

只有1段净增，精确配对双侧p=1.0，不宣称显著优势或SOTA；也没有超过CoSQL曾单独观察的IM-TS41.2969（该方式伤SParC EX，不能按数据集部署）。规则的指称部分受此前已知dev museum病例启发，最终收益也恰在该病例，因此是探索性开发验收，不能当独立盲测泛化证明。所有合法收益完整计入，评测器/gold/样本未改。

参考查询的完整结果匹配不等于完整NL语义证明。它仍保留原候选的其他条件，不能解决绝大多数关系/作用域分歧；train原C57同簇头寸只收回1轮。需要新的独立证据才能继续拓展。

模型历史没有被重生成；跨轮传递的是选择器契约。真实模型历史会否提高单链/入池QM/IM，[e350](../e350_normalized_history/REVIEW_2026-11-09.md)全量三臂现已完成：单链QM增而IM降，预选主臂入池双位置失败；不能用此处选择状态成绩代替真实历史实验。

## 复现

```sh
PYTHONPATH=src:. python src/experiments/e358_select_fullstack/run.py
PYTHONPATH=src:. python src/experiments/e345_dev_fullstack/analyze.py src/experiments/e358_select_fullstack
```

使用CoE-SQL环境。`run.py`仅注入e357选择器，core/proxy各自独立状态；原池SQL前后相等断言通过。`selection_events.jsonl`为推理证据，`report.json`包含六指标/逐轮段/按库CI，`flags_*`和`pred_*`为提交与逐SQL标签，`verification.json`核验基线和数据。e350的唯一标签池在本验收期间排队，已自动恢复。
