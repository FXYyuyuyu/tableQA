# e324 结果指称 / 结构错误 / EX-TS 差距(10-29,零 GPU,复刻栈 sel.select 不剪枝无路由;冻结池 SParC e313b、CoSQL e316cfz)

用户提议：CoSQL 追问加一条"结果指称解析 + 关系式改写"链替换现有一条;并从 SQL 结构入手造新链。目标 CoSQL IM-TS +3~4(Rose 41.30,正式栈 37.90)。

## 1. 子句级错误(`clause_diag.py`)
追问投票错：SParC 222 / CoSQL 244。CoSQL:集合 36.1%、投影+集合 21.7%、投影 11.9%、复合 11.1%、集合+排序 6.1%…
票型 CoSQL:池无正解 106、8 链全同错 66、正解差 1 票内 36、差 ≥2 票 36(SParC 103/43/33/43)。只错 1 轮且错在追问的段 CoSQL 74(每段 0.34pp):无正解 24、全同错 23、差≤1 15、差≥2 12。
- 集合错且上一轮对(`setdiag.py`):CoSQL 90 = 新条件不同 42、漏继承上一轮条件 20、表不同 15、分组 8、多继承 3。抽样多为标注任意(network_1 gold 答非所问、"and after 1955" gold 用 OR)。
- 投影错且上一轮对(`projdiag.py`):CoSQL 漏带旧列 12 / 多带旧列 7 / 聚合口径 14 / 列数 10 / 换列 9 ⇒ 双向，是习惯不是系统性缺失。
- 8 链全同错抽 16 例(`unanimous.py`):几乎全是 gold 问题或标注任意(问名字 gold 给 count、问 Aruba gold 写 Angola、"car 39" gold 写 ORDER BY…)⇒ 任何新链都修不了。

## 2. 结果指称(`refval.py`、`literal_ref.py`)
追问句出现上一轮 gold 结果(≤20 行)里的值：CoSQL 6.3–6.4%、SParC 2.7%(CoSQL 用户看过结果)。
**但 gold 写字面值 92%**(CoSQL train 299/326、dev 40/46;SParC 97%)。dev 胜者写字面值 42/46,只在 2 轮 gold 关系式时错 ⇒ 关系式改写与标注相反，最多救 2 轮，会伤 40 轮。✗
胜者硬编码历史字面值且错：CoSQL 29 轮(池有解 9)。

## 3. 单槽替换上限(`ceiling.py`)
目标 = 用户假设类(上一轮对、本轮 漏继承 / 漏带旧列 / 硬编码历史字面值,CoSQL 36 轮),新链在目标轮全对、其余轮保留原候选：
CoSQL IM +1.02~+1.71、SParC +1.18~+1.66(按换哪槽)。新链在**全部追问**全对：CoSQL +5.12~+7.85、SParC +1.66~+3.55。
⇒ 单链换一票拿 +3.4 需要近半个 oracle;方案不过合理性门。

## 4. EX 对 TS 错(`ex_ts_gap.py`)—— 差距的另一半
对 Rose CoSQL:QM-EX +1.69 但 QM-TS +0.10;IM-EX −1.75 但 IM-TS −3.4 ⇒ IM-TS 差距约一半是"原库对、扰动库错"。
复刻栈胜者 EX 对 TS 错：CoSQL 首轮 17 + 追问 63(SParC 6 + 49);其中同簇(原库同结果)内有 TS 对的候选 CoSQL 32 / SParC 22。
上限：换簇内代表 CoSQL QM +3.18 / IM +6.14(SParC +1.83/+3.79);全部改对 CoSQL +7.94/+11.95。
原因粗分(CoSQL 80):JOIN/IN 去重 21、DISTINCT 16、硬编码字面值 7、LIKE vs = 4、其他 31。
既往：e280 用推理时副本选簇内最大子簇 SParC train 18/9 → dev 5/13;e278 归因 集合 vs 多重集、按名 vs 按键、LIMIT 并列(gold 习惯)。**CoSQL 上从未测**;正式栈已含 e286 稳健子簇(TS 1/1),上限须在正式栈输出上重算。
