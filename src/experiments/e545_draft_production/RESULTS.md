# e545 候选链草案生产审计

每个生产臂每轮三次请求。两集自然面板各 32 段，基线为同一面板上已实际生成的原生归档。
同质目标保留原生骨架差异，统一采用联合求解指令。草案结构指标为参考 SQL 严格匹配。

| 数据集 | 段／轮 | 臂 | QM／IM／覆盖 | 各槽正确轮 | 各槽独有正确 | 执行簇熵 |
|---|---:|---|---:|---:|---:|---:|
| sparc | 32/91 | native | 71/18/77 | 61/69/67 | 4/4/2 | 0.238 |
| sparc | 32/91 | hetero | 69/17/77 | 60/67/67 | 0/3/6 | 0.266 |
| sparc | 32/91 | homo | 68/19/77 | 63/63/67 | 3/3/6 | 0.259 |
| cosql | 32/110 | native | 87/18/89 | 85/73/79 | 5/0/4 | 0.169 |
| cosql | 32/110 | hetero | 84/16/90 | 75/78/74 | 3/5/2 | 0.170 |
| cosql | 32/110 | homo | 85/16/89 | 76/85/74 | 1/5/1 | 0.144 |

| 数据集 | 配对 | QM 赢／输 | IM 赢／输 | IM 95% 区间 pp | 覆盖增／失 |
|---|---|---:|---:|---:|---:|
| sparc | hetero-native | 5/7 | 3/4 | [-18.75, +12.50] | 1/1 |
| sparc | hetero-homo | 4/3 | 1/3 | [-18.75, +6.25] | 0/0 |
| sparc | homo-native | 6/9 | 5/4 | [-15.62, +21.88] | 1/1 |
| cosql | hetero-native | 4/7 | 2/4 | [-21.88, +9.38] | 3/2 |
| cosql | hetero-homo | 1/2 | 1/1 | [-9.38, +9.38] | 3/2 |
| cosql | homo-native | 3/5 | 1/3 | [-18.75, +6.25] | 4/4 |

| 数据集 | 槽 | 结构草案 | SQL 前草案或重述 | REL 匹配／可解析 | OPS 匹配／可解析 | 关系键已核验 | 联合结构匹配 | 变更匹配／可判 |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| sparc | r | 89 | 88 | 44/86 | 0/0 | 6 | 0 | 10/58 |
| sparc | o | 86 | 86 | 0/0 | 40/56 | 0 | 0 | 12/55 |
| sparc | j | 13 | 91 | 8/13 | 8/10 | 2 | 7 | 4/45 |
| sparc | j1 | 91 | 91 | 49/89 | 46/65 | 11 | 40 | 9/45 |
| sparc | j6 | 70 | 70 | 30/56 | 31/44 | 4 | 23 | 10/45 |
| cosql | r | 109 | 106 | 50/104 | 0/0 | 15 | 0 | 15/57 |
| cosql | o | 106 | 106 | 0/0 | 46/63 | 0 | 0 | 9/60 |
| cosql | j | 11 | 110 | 6/11 | 5/7 | 0 | 4 | 0/47 |
| cosql | j1 | 109 | 109 | 54/106 | 47/69 | 14 | 40 | 9/47 |
| cosql | j6 | 104 | 104 | 49/90 | 46/66 | 9 | 39 | 13/47 |

| 数据集 | 三链 | 关系匹配（槽序） | 运算匹配（槽序） | 单链独有正确 REL | 单链独有正确 OPS |
|---|---|---:|---:|---:|---:|
| sparc | native | 50 / 56 / 55 | 51 / 49 / 50 | 0 / 0 / 0 | 0 / 0 / 0 |
| sparc | hetero | 46 / 47 / 50 | 44 / 45 / 53 | 36 / 0 / 0 | 0 / 33 / 1 |
| sparc | homo | 49 / 50 / 50 | 46 / 49 / 53 | 17 / 4 / 0 | 12 / 2 / 0 |
| cosql | native | 58 / 55 / 59 | 55 / 45 / 52 | 0 / 0 / 0 | 0 / 0 / 0 |
| cosql | hetero | 54 / 62 / 57 | 50 / 51 / 49 | 45 / 0 / 1 | 0 / 43 / 2 |
| cosql | homo | 53 / 63 / 57 | 49 / 53 / 49 | 12 / 5 / 1 | 7 / 5 / 0 |

| 数据集 | 源组合 | 键接口可执行／TS 正确／新增覆盖 | 对象通过但键未核验，可执行／TS 正确／新增覆盖 |
|---|---|---:|---:|
| sparc | hetero/r+o | 4 / 3 / 0 | 45 / 35 / 0 |
| sparc | homo/j1+j6 | 6 / 4 / 0 | 39 / 24 / 1 |
| sparc | homo/j6+j1 | 3 / 3 / 0 | 39 / 25 / 0 |
| sparc | hetero/r+j | 0 / 0 / 0 | 10 / 9 / 0 |
| sparc | homo/j1+j | 0 / 0 / 0 | 8 / 7 / 0 |
| sparc | homo/j+j1 | 0 / 0 / 0 | 8 / 8 / 0 |
| sparc | hetero/j+o | 0 / 0 / 0 | 8 / 8 / 0 |
| sparc | homo/j6+j | 0 / 0 / 0 | 4 / 3 / 0 |
| sparc | homo/j+j6 | 0 / 0 / 0 | 4 / 4 / 0 |
| cosql | hetero/r+o | 7 / 6 / 0 | 60 / 42 / 0 |
| cosql | homo/j1+j6 | 9 / 8 / 0 | 69 / 54 / 0 |
| cosql | homo/j6+j1 | 8 / 7 / 0 | 72 / 58 / 0 |
| cosql | hetero/r+j | 1 / 1 / 0 | 8 / 5 / 0 |
| cosql | homo/j1+j | 1 / 1 / 0 | 7 / 5 / 0 |
| cosql | homo/j6+j | 0 / 0 / 0 | 10 / 8 / 0 |
| cosql | homo/j+j1 | 0 / 0 / 0 | 9 / 7 / 0 |
| cosql | homo/j+j6 | 0 / 0 / 0 | 9 / 8 / 0 |
| cosql | hetero/j+o | 0 / 0 / 0 | 7 / 6 / 0 |

| 数据集 | 臂 | 调用 | 输入／输出 token | 单槽记录时延中位秒 |
|---|---|---:|---:|---:|
| sparc | native | 273 | 608271/缺归档 | 22.67 |
| sparc | hetero | 273 | 649995/178437 | 28.91 |
| sparc | homo | 273 | 656640/176834 | 29.86 |
| cosql | native | 330 | 774374/缺归档 | 22.88 |
| cosql | hetero | 330 | 824546/235160 | 33.02 |
| cosql | homo | 330 | 844497/217915 | 32.18 |

sparc 的结构参考可解析 75/91 轮。
sparc 的 R+O 构造分解为 {'both_components_correct': 30, 'independently_missing': 0, 'independent_all_wrong': 0, 'object_only': 45, 'object_only_correct': 35, 'object_only_new_cover': 0, 'compatible': 4, 'correct': 3, 'all_wrong': 0, 'new_cover': 0, 'structural_complement': 0, 'strict_and_correct': 0}。
sparc 的整段覆盖机会为 {'hetero': {'failed': 15, 'first_error_new_coverage': 0, 'fully_recoverable_new_pool': 0, 'first_error_covered_after_composition': 7}, 'homo': {'failed': 13, 'first_error_new_coverage': 0, 'fully_recoverable_new_pool': 0, 'first_error_covered_after_composition': 6}}。
sparc native 的三对链错误相关系数均值 0.574，同错同簇对数 33。
sparc hetero 的三对链错误相关系数均值 0.507，同错同簇对数 25。
sparc homo 的三对链错误相关系数均值 0.542，同错同簇对数 30。

cosql 的结构参考可解析 81/110 轮。
cosql 的 R+O 构造分解为 {'both_components_correct': 33, 'independently_missing': 1, 'independent_all_wrong': 0, 'object_only': 60, 'object_only_correct': 42, 'object_only_new_cover': 0, 'compatible': 7, 'correct': 6, 'all_wrong': 0, 'new_cover': 0, 'structural_complement': 0, 'strict_and_correct': 0}。
cosql 的整段覆盖机会为 {'hetero': {'failed': 16, 'first_error_new_coverage': 0, 'fully_recoverable_new_pool': 0, 'first_error_covered_after_composition': 2}, 'homo': {'failed': 16, 'first_error_new_coverage': 0, 'fully_recoverable_new_pool': 0, 'first_error_covered_after_composition': 2}}。
cosql native 的三对链错误相关系数均值 0.700，同错同簇对数 45。
cosql hetero 的三对链错误相关系数均值 0.535，同错同簇对数 51。
cosql homo 的三对链错误相关系数均值 0.644，同错同簇对数 52。

## 固定前缀消费检查

| 数据集 | 样本 | 位点 | 私有 | REL | OPS | 并列 | 接口化 | 公共 | Oracle | 联合独有／新覆盖 |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| sparc | no_interface | 4 | 4 | 4 | 4 | 4 | 4 | 4 | 4 | 0/0 |
| sparc | already_correct | 4 | 4 | 4 | 4 | 4 | 4 | 4 | 4 | 0/0 |
| sparc | complement | 1 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0/0 |
| cosql | no_interface | 4 | 2 | 2 | 2 | 2 | 2 | 2 | 2 | 0/0 |
| cosql | complement | 1 | 1 | 1 | 1 | 1 | 1 | 1 | 1 | 0/0 |
| cosql | already_correct | 4 | 4 | 4 | 4 | 4 | 4 | 4 | 4 | 0/0 |

## 生产端简化与归因

| 数据集 | 固定前缀位点 | 旧 REL 按声明键可组合／TS | 旧 REL 补数据库主键可组合／TS | 简化 REL 补数据库主键可组合／TS | 旧 REL／简化 REL 正确范围 |
|---|---:|---:|---:|---:|---:|
| SParC | 12 | 0/0 | 3/3 | 1/1 | 5/2 |
| CoSQL | 12 | 3/2 | 7/4 | 5/2 | 4/2 |

- 异质池的独立覆盖相对原生为 SParC 1 赢 1 输、CoSQL 3 赢 2 输。该覆盖变化来自生成提示，当时各链完全独立。R+O 组合在两集的全错轮都没有增加 TS 覆盖，也没有新增首错或整段可救机会。
- R 的范围结构匹配数在两集是 44 和 50，低于同样 P1 骨架的联合草案的 49 和 54。O 在 SParC 相对同样 P6 骨架的联合草案多 9 个正确运算结构，CoSQL 均为 46。J 的结构化 REQ 分别只有 13 和 11 条，其中还有可用的原生自足重述。
- SParC 206 是联合目标组的一例。程序按共同对象重组真实草案，得到一个测试套件通过的候选。主键声明未通过核验。接收模型在真实草案臂和普通 oracle 臂均未兑现。CoSQL 381 的真实 R/O 分别提供关系和运算成分，但原生接收者已经正确。两个数据集已实际触发接口的位点均核对了公共臂和接口臂服务端输入 token 完全相同。
- 物理主键可以由程序绑定，模型的原声明仍能作为粒度提示。简化 REL 提示在这 24 个探索位点使正确范围从 9 降为 4。生产审计只在参考可解析的结构上判正，TS 覆盖评估仍覆盖自然面板所有轮次。

SParC 206 的事后消费复核把 projection、WHERE、GROUP BY 和 HAVING 的保留要求逐项展示。两次补测仍均未通过测试套件。真实草案复跑丢了 WHERE 中的成员范围与金额筛选。Oracle 复跑保住显示列与行筛选，却把分组后的计数条件改成成员存在和范围外计数，并耗尽 4,000 个输出 token。该检查支持保留运算作用域时使用可执行约束核验，单个失败病例无法给出 oracle 消费能力的总体上界。

阶段三的自然滚动共享条件未达到。异质 R+O 有可执行组合且有正确局部状态，但未在任何原池全错轮产生正确组合。实际固定前缀消息没有取得新的正确候选。生产阶段单链提案和各自完整 SQL 持续保留，后续应优先核验输入关系的粒度与运算承诺能否独立提出并准确落到 SQL。
