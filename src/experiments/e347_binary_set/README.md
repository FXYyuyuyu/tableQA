# e347：二元 both 集合修复与剔除对照（2026-11-08）

已完成冻结 train，`signature+repair` 通过原门，纯剔除未过；组合已在 [e348](../e348_binary_fullstack/README.md) 完整 dev 验收，未带来额外增益。

## 单一机制与证据

动机是既有 e344 **train C435**，不是 e345 新 dev。问句历史明确 both 与两个类别值；数据库该非 NULL 文本类别域恰为这两值；候选按单实体主键分组并用 `HAVING COUNT(DISTINCT category)=2`。拒绝其他聚合/条件层次/ORDER/LIMIT 等歧义结构。

保留 FROM/WHERE：分别限制 category=A 与 B，交集实体键，再投影实体属性。若原投影含主键可直接 INTERSECT；否则先交集主键再投影，以保留不同实体的相同日期/姓名。此重数保持扩展在读取修复 SQL 目标 TS 标签前记录，初始窄普查留在 `initial_census/`。

只有原库与 8 个候选字面值推理副本中原/修复真实结果均一致，且至少一副本出现官方规范化导致的分歧才触发；不使用 gold 或 ID 白名单。有限副本一致不是一般等价定理，修复也不保证其他 SQL 分量正确。

## 实际作用面

SParC 3 个候选、CoSQL 3 个候选均触发，原冻结 TS 全错。修复后 **SParC 0/3 正确，CoSQL 3/3 正确**，CoSQL 扩展 suite 也为 3/3。不能把“证据门成立”误报成全部六个 TS 修好。

`filter` 和 `repair` 分别作用同一个证据族；若剔除会清空原有可执行池，则保留原池（本次无保底触发）。仅改变输出分支，不改各链历史，无新增模型调用。

## 冻结 train 池级结果

以下均相对同一原执行口径基线，ΔQM-TS / ΔIM-TS，单位百分点；这是选择代理，不是完整正式部署六指标。

| 方式 | SParC 原冻结 suite | CoSQL 原冻结 suite | CoSQL 补全覆盖 suite |
|---|---:|---:|---:|
| 原选择 + filter | 0 / 0 | 0 / 0 | 0 / 0 |
| 原选择 + repair | 0 / 0 | 0 / 0 | 0 / 0 |
| signature（e344） | +0.3244 / +0.4762 | −0.0486 / −0.1667 | 0 / 0 |
| signature + filter | +0.3244 / +0.4762 | 0 / −0.1667 | +0.0486 / 0 |
| signature + repair | +0.3244 / +0.4762 | +0.0486 / 0 | +0.0972 / +0.1667 |

原冻结基线：S QM/IM 74.5337/54.0476，C 70.7969/45.3333；补全 C 为 70.1166/44.3333。原 suite 和 extra_v1 标签分别保留，不混写成绩。

按事前优先级只选 `signature+repair` 进一次 dev：双 train QM/IM 均不降且 S IM 正增。`signature+filter` 的 C 原冻结 IM 仍下降，未过门，未上 dev。结论仅针对本版本，不否定其他证据筛选机制。

## 对用户给定可收割头寸的核账

从原冻结标签与逐轮变化回算，并断言与池级 QM 聚合一致：

| 选择口径 | S 池有答案却选错 | C 池有答案却选错 | 修正原同簇代表头寸 S / C |
|---|---:|---:|---:|
| 原冻结基线 | 139 | 191 | — |
| signature | 135 | 192 | 5/37、0/57 |
| signature + filter | 135 | 191 | 5/37、0/57 |
| signature + repair | 135 | 190 | 5/37、0/57 |

这里“修正原同簇头寸”只指原37/57轮中最终变对的轮数，不代表新选择仍在同一个定义的簇中。S signature收回原池内正解6轮、误伤原正确2轮；C signature+repair收回2轮、误伤1轮。**CoSQL 的57个原同簇代表头寸，本版本仍一轮未收回**；有train净增也不能说该问题已解决。此表只对应冻结train代理，不能外推为正式dev逐段成绩。脚本 `headroom_audit.py` / 机器结果 `selection_headroom.json` 全部仅评估，不进入触发。

## 复现与产物

```sh
PYTHONPATH=src python src/experiments/e347_binary_set/census.py
PYTHONPATH=src python src/experiments/e347_binary_set/evaluate.py
python src/experiments/e347_binary_set/test_propose.py
python src/experiments/e347_binary_set/headroom_audit.py
```

`propose.py` 为单一规则，`cases.jsonl`/`census.json` 为全体触发与证据；`report.json` 全报 2 种选择口径×3 种处理与双 suite；`events.jsonl` 为变化。复用 e345 执行保护与单一 8 工人池，未知不记错。3 个测试涵盖相同属性不同实体的重数、直接键交集、缺少意图或非二元域时拒绝。
