# e135 改写步加"部件 KEEP/DROP 清单":定性有效,聚合效果落在噪声带内

日期 2026-09-20。针对 e133 诊断出的"链式改写丢限定"(C 把"African countries that are republics"写成"republic countries")。

## 做法(一次调用,`chainrw_checklist: true`)
用 sqlglot 把**上一轮 SQL** 拆成部件(每个 WHERE 条件 / 投影 / 分组 / 排序 / LIMIT),作为清单放进提示词,
要求模型先输出一行 `KEEP:` 对每个部件判 keep/drop(只有当前问题替换或取消时才能 drop),且每个 keep 的部件必须在自足问句里显式出现。

**定性验证**(直接调用,正是 C 失败的那一例):
```
KEEP: condition Continent = 'Africa' -> keep; condition GovernmentForm = 'Republic' -> keep; projection Name -> drop (replaced)
SELF-CONTAINED: What is the average life expectancy of African countries that are republics?
SQL: SELECT AVG(LifeExpectancy) FROM country WHERE Continent = 'Africa' AND GovernmentForm = 'Republic'
```
C 在这一轮丢了 "African",D 保住了。

## 全量结果(单链,同口径)

| 版本 | 全量 | 首轮 | 轮1 | 轮2 | 轮3+ | IM-TS | 条件保留率(轮3+) |
|---|---:|---:|---:|---:|---:|---:|---:|
| A 纯链式 | 64.84 | 75.83 | 64.93 | 53.33 | 47.19 | 40.76 | 71.5%(66.7%) |
| B 链式+上轮SQL | 65.09 | 76.54 | 64.69 | 52.59 | **50.56** | 42.89 | **89.1%(91.3%)** |
| C B+首轮池示例 | **65.59** | **77.25** | **65.40** | 54.81 | 43.82 | 42.42 | 85.6%(84.6%) |
| **D B+KEEP 清单** | 65.25 | 76.78 | 64.45 | **55.19** | 44.94 | **43.60** | 85.6%(84.0%) |

- D 在轮2 与 IM-TS 上是链式家族最好,但**轮3+ 仍不及 B**,条件保留率也没超过 B(85.6% vs 89.1%)。
- **关键限制**:A/B/C/D 四者两两差距 ≤0.75,而同配置复跑的标准差就是 **0.99**(e134)。
  ⇒ **这一族的排序在单次运行下不可分辨**;要定序必须用确定性解码(`VLLM_BATCH_INVARIANT`,需重启服务)或每版复跑 ≥3 次。

## 裁决
- 清单机制**定性正确**(修好了诊断出的具体失败模式),但**聚合增益未超噪声**,不进池。
- 链式家族整体仍低于最强检索路线(67.33~67.91),差距 2~3 分,超出噪声,是真实差距。

## 文件
`e135a.yaml` / `gen_a.log` / `drift.log`;实现见 `src/mtsql/gen/paradigms.py::chainrw` 与 `_sql_parts`
