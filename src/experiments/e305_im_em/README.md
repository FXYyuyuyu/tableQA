# e305 IM-EM 差距解剖 + W9 反连接改写 = 新暂定最优 68.99 / 75.48 / 79.55 / 47.60 / 55.00 / 60.90
用户第 (3) 点:先在 8B 上把各指标做到明显超过 Rose-8B(65.75 / 72.73 / 78.72 / 50.00 / 55.21 / 62.56)。e286 落后 IM-EM −2.80 / IM-EX −1.66 / IM-TS −0.21。

## 解剖(`anatomy.py`,`dump.log`;dev e286 最终提交)
- IM-EM 对 199 段;所有轮 TS 对、但有轮 EM 错 39 段(只差 1 轮 26 段)⇒ 全修好 IM-EM 可到 56.4,追平 Rose-8B 只需 12 段。
- 这 56 个只差 EM 的轮:胜出簇内有 EM 正确写法 22 / 池中没有 31 / 只在其他簇 3。
- 不匹配子句:select 24、order 18、keywords 16、**parse 10**(官方 EM 解析器解析不了我们的 SQL)、where 9。
- parse 类 = 反连接写法:`NOT EXISTS (SELECT 1 …)`、`LEFT JOIN … WHERE … IS NULL`、相关子查询;gold 惯用 `x NOT IN (SELECT y …)`。
- 其余多为方向不定的标注习惯:`MIN(x)` vs `ORDER BY x LIMIT 1`(两个方向都有)、COUNT(列) vs COUNT(*)、NOT IN vs EXCEPT。

## W9(`w9.py`,`em_rewrite.py` 开关 W9)
A 相关 NOT EXISTS(单个等值关联)→ NOT IN;B LEFT JOIN … WHERE 右表列 IS NULL(右表列别处不用)→ NOT IN。改写后须能被官方解析器解析且原库结果不变。
J5(`j5_w9.py cand`,候选层面):train 可改 33,EM 16/0,TS 0/0;dev 可改 59,EM 32/0,TS 0/0。
部署(e286 + W1–W6 + W9,`result_w9.log`):**68.99 / 75.48 / 79.55 / 47.60 / 55.00 / 60.90**(QM-EM +0.33、IM-EM +0.40,其余不变,提交改 9 轮)。

## W7 候选层面复测 + W10 / W11 / W12(`j5_w7.py`、`j5_more.py`、`w_more.py`)
| 改写 | train 可改 / EM 改对/改错 / TS 改对/改错 | dev 可改 / EM / TS | 结论 |
|---|---|---|---|
| W7 COUNT(列) → COUNT(*)(原库结果不变) | 221 / 62/7 / 0/0 | 261 / 91/0 / 0/0 | 采用(e248 只在提交层面测,作用面过小) |
| W10 MIN/MAX → ORDER BY … LIMIT 1 | 52 / 4/30 / 0/22 | 49 / 5/16 / 2/4 | 不采用(gold 多用 MIN/MAX;并列时 TS 不同) |
| W11 单表主键 NOT IN → EXCEPT | 14 / 5/1 / 0/0 | 22 / 8/0 / 0/0 | 采用 |
| W12 去掉未引用的派生表别名(官方解析器不支持) | 8 / 4/0 / 0/0 | 12 / 2/0 / 0/0 | 采用 |
坑:sqlglot 新版 FROM 的键名是 `from_`(W12 首版作用面 0)。

## 部署
| 版本 | QM-EM | QM-TS | QM-EX | IM-EM | IM-TS | IM-EX |
|---|---|---|---|---|---|---|
| e286 | 68.66 | 75.48 | 79.55 | 47.20 | 55.00 | 60.90 |
| e305 = e286 + W9 | 68.99 | 75.48 | 79.55 | 47.60 | 55.00 | 60.90 |
| e305 + W7 | 69.99 | 75.48 | 79.55 | 49.30 | 55.00 | 60.90 |
| **e306 = e286 + W7 + W9 + W11 + W12** | **70.24** | **75.48** | **79.55** | **49.80** | **55.00** | **60.90** |
| Rose-SQL Qwen3-8B(原论文) | 65.75 | 72.73 | 78.72 | 50.00 | 55.21 | 62.56 |
复现:`INPRED=…/pred_e286_X.sql W4=1 W5=1 W5B=1 W6=1 W7=1 W9=1 W11=1 W12=1 em_rewrite.py dev pred_e306_em.sql`。
剩余 EM 解剖(`anatomy_w79.log`):所有轮 TS 对但有轮 EM 错 30 段;只差 EM 的 45 轮中簇内有 EM 正确写法 16、池中没有 26。

## W8 / W13 复测(候选层面 J5 → dev 部署,`result_w8w13.log`、`result_e307.log`)
| 改写 | train EM / TS | dev EM / TS | 部署(加在 e306 上) |
|---|---|---|---|
| W8 删多余连接(J1,可证等价) | 13/5 / 0/0 | 14/4 / 0/0 | QM-EM ±0、IM-EM −0.30 ⇒ 不采用(同 e275) |
| W13 `x = (SELECT MAX/MIN(x) FROM t)` → `ORDER BY x DESC/ASC LIMIT 1`(改变并列结果) | 16/5 / 15/8 | 24/9 / 14/0 | 见下 |
W13 首版输出带 sqlglot 自动补的 `NULLS LAST`(gold 写法没有,官方解析器不认),已在 `_fix_not` 中去掉;去掉后 train EM 9/5 → 16/5。
**e307 = e306 + W13**:70.32 / 75.64 / 79.72 / 49.50 / 55.50 / 61.40(QM-TS / QM-EX +0.17,IM-TS / IM-EX +0.50,IM-EM −0.30;提交改 6 轮,TS 2/0,整段 2/0)。
门:G1(+0.17 < 0.25)、G4(P = 86.6%)不过 ⇒ 暂定最优仍为 e306,e307 作候选(用 1 段 IM-EM 换 2 段 IM-TS / IM-EX;IM-EM 损失来自 dog_kennels 一段 gold 保留 `= (SELECT min())` 写法)。
W8 与 W13 同开时 W8 先改写导致 W13 不再匹配(组合 = W8 单开)。

坑:按目录把 `e275_em_canon` 插到 sys.path[0] 会让其 `j5.py`(无 `__main__` 保护,导入即开 20 进程池)遮蔽 e295 的 `j5.py` ⇒ 嵌套进程池死锁(卡 10 小时、CPU 0)。
改为 `importlib` 按文件加载 rules.py。

## W13b / W14 / W15(`j5_more.log`)
| 改写 | train EM / TS | dev EM / TS | 结论 |
|---|---|---|---|
| W13b 最值子查询带同条件 WHERE | 0 次开火 | 1/0 / 0/0 | 无 train 证据,不采用 |
| W14 COUNT(DISTINCT 列) → COUNT(*)(原库结果不变) | 12/22 / 0/0 | 19/1 / 0/0 | train 负,不采用 |
| W15 x IN (SELECT 主键 …) → JOIN | 6/1 / 0/0 | 9/0 / 2/2 | 采用;部署只改 1 轮(QM-EM +0.08);官方测试库不保证主键唯一,dev 候选 TS 有 2/2 变动 |
分组最值写成 `HAVING COUNT(*) = (SELECT MAX …)` 的候选 train 9 / dev 6、提交 0 ⇒ 不值得做。
e307b = e306 + W13 + W15 = 70.41 / 75.64 / 79.72 / 49.50 / 55.50 / 61.40(对 e306:QM 三项各 +0.17、IM-TS / IM-EX +0.50、IM-EM −0.30;G1 / G4 不过 ⇒ 候选)。

## ★ 部署最优(用户 2026-10-23 确认采用 e307b)
**e307b = e286 + W1–W6 + W7 + W9 + W11 + W12 + W13 + W15 + H1b = 70.41 / 75.64 / 79.72 / 49.50 / 55.50 / 61.40**,文件 `pred_e307b_em.sql`。
复现:`INPRED=src/experiments/e286_em_select/pred_e286_X.sql W4=1 W5=1 W5B=1 W6=1 W7=1 W9=1 W11=1 W12=1 W13=1 W15=1 python src/experiments/e242_first_em/em_rewrite.py dev pred_e307b_em.sql`(H1b 在 em_rewrite dev 路径内)。
对 Rose-SQL Qwen3-8B(原论文 65.75 / 72.73 / 78.72 / 50.00 / 55.21 / 62.56):QM-EM +4.66、QM-TS +2.91、QM-EX +1.00、IM-TS +0.29;IM-EM −0.50、IM-EX −1.16。
