# e326 CoSQL train 镜像 + 簇内代表的 TS 稳健选择(10-29/30)

用户 10-29:去 CAST 接正式栈;CoSQL 上找机制(生成端 / train 镜像作设计集),一切以指标与可写贡献为主;找到有用机制就执行。

## 1. 镜像池(`run.sh`、`build_cache.py`)
CoSQL train 随机 600 段(`dialog_ids_600.json`,seed 0)= 2058 轮 / 135 库;8 链 = CoSQL 现役配置(split=train、检索排除同库),e320 统一共识同步(sql 撤答)。
缓存 `e273_select_train/cache_train_e326ts.json`(原库口径)/ `cache_train_e326ts_TS.json`(e278 自造测试库口径;suite_train 缺的库退化为原库口径),`UNCAST=1`。
复刻栈(sel.select 不剪枝无路由):原库 75.51 / 51.50,TS 69.68 / 44.00。

## 2. 头寸诊断(四缓存:CoSQL train / SParC train / CoSQL dev / SParC dev)
- 只错一轮段(`single_err.py`):CoSQL train 168 段中 池无 TS 对 108(64%),dev 101 中 62(61%);EX 对 TS 错 train 42 / dev 27 段;胜簇有对仅代表错 train 12 / dev 15。
- 对 Rose:CoSQL IM-EX 50.50 ≈ Rose 50.85,IM-TS 差 3.1 ⇒ 差距主体是"原库对、扰动库错"的写法脆弱。各链 EX−TS 差 5–7.5 均匀(`chain_fragile.py`),不是某条链。
- 最小差异(`single_kind.py`):CoSQL dev "WHERE 换一个条件" 20%(train 6%、SParC 4%)= 库值空格 / gold 错 / 自加条件。
- ✗ 悬挂连表删除(`dangling.py`):gold 自身 6–12% 含悬挂表，四缓存全负(CoSQL dev −3.87/−3.07)。
- ✗ gold 写法偏好(ORDER BY…LIMIT 1 7.7% vs = (SELECT MAX) 0.9%)与我们一致，最值并列改写无方向。
- ✗ 否定"连接属性 != vs 反连接"每划分约 2 次(`neg_stat.py`);簇内 ORDER BY 分歧两向都有(`order_stat.py`);留一槽四缓存符号不一(`drop_slot.py`);U 作平票破平开火 ≤4(`ground_tie.py`)。

## 3. 机制:获胜执行簇内选代表(原库结果不变，只影响 TS/EM)
簇内成员原库结果相同，差别只在扰动库上 ⇒ 不是跨簇改选。键序:
1. **U(`ground_core.UG`,`UGROUND=1`)**:无依据字面值数少者优先。依据 = 本段至今全部问句文本(不用 gold、不用结果);字面值 = 字符串与数字(去 LIMIT/OFFSET),数字含数词 / 序数词。修的是模型自加条件(`LName='Smith'`、`IsOfficial='T'`、`Country='USA'`)和用库内编码替代问句取值(`Code='AFG'` vs `Name='Afghanistan'`)。
2. **INTERSECT(`IXPREF=1`)**:用 INTERSECT 者优先(gold "both/also" 几乎总写 INTERSECT,重数不同)。
3. 现役写法先验，**去掉"≥2 连接 +1"一项(`NOJ2=1`)**。

设计以两个 train 合并为准(`repr_scan.py`、`repr_scan2.py`、`ground_rep.py`;注意 U 的想法来自看 CoSQL dev 错例，dev 数偏乐观):
| 复刻栈 轮 赢/输(段) | CoSQL train | SParC train | CoSQL dev | SParC dev |
|---|---|---|---|---|
| 去 ≥2 连接先验 | 5/0 (2/0) | 4/1 (4/0) | 1/0 (1/0) | 1/1 (1/0) |
| U | 5/1 (2/1) | 1/1 (1/1) | 4/0 (3/0) | 0/0 |
| + INTERSECT(在 U+NOJ2 上) | 4/0 (2/0) | 3/0 (3/0) | 1/0 (1/0) | 2/1 (2/1) |
| 三项合计 QM/IM | 69.68/44.00 → 70.21/44.83 | 73.32/51.19 → 73.80/52.62 | 68.32/36.86 → 68.82/38.23 | 75.15/54.50 → 75.23/54.98 |

## 4. 正式栈(`deploy_noj2.sh`、`deploy_rep.sh`、`deploy_rep4.sh`;A = 去 CAST 现役:SParC e325s1、CoSQL e325cu1)
| | QM-EM | QM-TS | QM-EX | IM-EM | IM-TS | IM-EX | 门 |
|---|---|---|---|---|---|---|---|
| SParC A | 70.49 | 75.64 | 79.72 | 50.00 | 56.20 | 62.10 | |
| + NOJ2 | 70.66 | 75.73 | 79.72 | 50.20 | 56.40 | 62.10 | 段 1/0 |
| + U | ±0 | ±0 | ±0 | ±0 | ±0 | ±0 | 0/0 |
| **+ U + NOJ2 + INTERSECT** | **70.74** | **75.81** | **79.72** | **50.50** | **56.60** | **62.10** | 轮 3/1 段 3/1 |
| CoSQL A | 61.97 | 69.41 | 76.66 | 30.70 | 38.20 | 50.50 | |
| + NOJ2 | 61.97 | 69.41 | 76.56 | 31.10 | 38.60 | 50.50 | 段 1/0 |
| + U | 62.26 | 69.81 | 76.66 | 31.10 | 39.20 | 50.50 | 四门过 |
| **+ U + NOJ2 + INTERSECT** | **62.36** | **69.81** | **76.66** | **31.70** | **39.60** | **50.90** | 四门过,段 4/0,P 98% |
| Rose 8B CoSQL | 63.16 | 68.62 | 74.48 | 36.18 | 41.30 | 50.85 | |

CoSQL 对 Rose:QM-TS +1.19、QM-EX +2.18、IM-EX +0.05;IM-TS −1.70、QM-EM −0.80、IM-EM −4.48。SParC 六项全超 Rose。
部署配置:`UNCAST=1 UGROUND=1 NOJ2=1 IXPREF=1`(两数据集同一套)。

## 5. 替换链合理性门(`slot_ceiling.py`,复刻栈 + 三项簇内键)
单槽 oracle(新链在目标轮输出 gold,其余轮不变)最好槽 ΔIM:
| 目标 | CoSQL train | SParC train | CoSQL dev | SParC dev |
|---|---|---|---|---|
| 全部错轮 | +7.00 | +11.43 | +11.26 | +7.82 |
| 池无对 | +3.33 | +1.90 | +4.10 | +1.18 |
| 首轮 | +1.67 | +0.95 | +2.39 | +1.66 |
| 追问 | +4.67 | +9.52 | +7.17 | +5.21 |
| 正解簇差 ≤1 票 | +2.67 | +6.67 | +5.46 | +4.74 |
⇒ 替换链的价值主要在"有争议的追问轮多投对票";只攻池无对的轮靠平票，上限小。
- 生成端依据程式 J5 ✗(`ground_j5.py`):投票错轮中胜者带无依据字面值且 gold 无，CoSQL train 23/613、dev 16/314;gold 自身 5% 带无依据字面值。
- "自身错误对照示例"= 已有 e208/e212 失败反思经验库(槽 0 首轮在用);追问用法 e221–e223 dev ≤0,CoSQL 自建 e319 −1.02 ⇒ 不重复。
- 换槽筛选(`slot_swap.py`,投票层近似，替换链独立运行):SParC train 槽 2 edit ← plan1(e318t_plan1)单链 59.0→68.9,池 73.80/52.62 → 74.61/54.29(轮 17/7,段 12/5)。CoSQL train plan1 运行中(`run_plan1.sh`)。
  注意：池组成类改动 train→dev 已反转 8 次(e289、e302 等)。

## 6. EM 侧(`em_head.py`、`em_pref.py`、`em_pref_table.py`;开关 `EMPREF=1`,deploy_any)
复刻栈胜者 TS 对 EM 错:CoSQL train 258 / dev 127 轮，胜簇内有 EM 对成员 115 / 65(IM-EM 上限 +5.3 / +6.1)。
稳健子簇 EM 类选择，两 train 合并偏好表(连接少 71%、COUNT(*) 86%、嵌套少 87%、无 DISTINCT 89%):
| 整段 EM | CoSQL train | SParC train | CoSQL dev | SParC dev |
|---|---|---|---|---|
| e286 写法多数(现役) | 192 | 188 | 83 | 190 |
| 偏好表优先 0.75/≥15 | 191 | 186 | 86 | 195 |
| 多数优先 + 平票按偏好 0.8/≥10 | 193 | 188 | 84 | 191 |
正式栈(多数优先 + 平票按偏好):SParC 提交改 4 轮、六指标 ±0;CoSQL QM-EM +0.10,其余 ±0 ⇒ 写法改写 W 规则已统一同类写法，**不采用**。
另:SParC 改用 deploy_any(带依据上下文)与 e286 deploy.py 结果逐行相同(s5 = s4)。

## 7. 替换最弱槽(edit)的两个候选(`run_plan1.sh`、`run_editthink.sh`、`slot_swap.py`、`unique_right.py`)
| 槽 2 ← | SParC train 单链 / 池 Δ(轮,段) | CoSQL train 单链 / 池 Δ(轮,段) |
|---|---|---|
| plan1(一次调用规划) | 59.0→68.9 / +0.81/+1.67(17/7,12/5) | 51.4→66.6 / +0.05/−0.17(7/6,2/3)✗ |
| edit + think(e122) | 59.0→65.9 / +0.81/+1.67(14/4,9/2) | 51.4→60.3 / −0.29/−1.00(4/10,1/7)✗ |
CoSQL train 逐链(TS 口径):
| 链 | 单链 | 与其余链一致 | 池错 613 轮中本链对 | 本链错时与胜者同错 |
|---|---|---|---|---|
| edit(现役) | 51.4 | 64.6% | 57 | 40% |
| plan1 | 66.6 | 79.9% | 59 | 66% |
| edit + think | 60.3 | 73.4% | 56 | 48% |
| 现役其余 7 链 | 63.3–68.3 | 73.9–78.6% | 32–68 | 56–77% |
⇒ CoSQL 上 edit 的价值是错误分散(错时少随多数);更强的替换链新增的对答落在池已对的轮，错时更随多数 ⇒ 池不升。
两数据集符号相反(SParC 正、CoSQL 负),按"CoSQL 上找机制再回 SParC"不上 dev。
**新链门槛(CoSQL)**:池错轮上答对数须明显超过现有最好的 68/613(11%),同时错时随多数率不高于 ~50%;现有程式变体都达不到。
