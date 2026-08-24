# Research Ledger — 死方向 / 活信号 / 可证伪假设(带止损门)

> 更新:2026-07-08。所有数字来自实测(见 `EXPERIMENT_LOG.md` 与 `scripts/`),无推测。
> 用途:防止在已证死的方向上重复投入;新想法先对照此表,再过止损门。

---

## 0. 基线真相(指标口径已定死)

`pred.sql` 双库重评(`scripts/reeval_ex_vs_ts.py`)确认:**base run 当年评的是单库 EX,不是 TS**。

**⚠️ 正确的 SOTA 对标(2026-07-09 用户修正):Rose-SQL 是 training-free,须按同基座比:**
- **Qwen3-8B track(我们的主战场,本地 vllm 小模型):Rose-SQL QM-TS 72.73 / IM-TS 55.21**
- gpt-oss-20b track:Rose-SQL 75.3 / 59.5(**不是** Qwen3-8B 的对标,之前误用)

| SParC dev(422 对话) | QM-TS | IM-TS | 备注 |
|---|---|---|---|
| CoE-SQL 论文(GPT-4) | 63.3 | 41.9 | |
| 我们复现(deepseek) | 66.4 | 44.5 | 单库 EX 曾误报 73.1 |
| 我们 +H2(deepseek) | 69.5 | 51.3 | |
| **Qwen3-8B base(coe,我们)** | **59.8** | **38.2** | 本地 vllm |
| **Qwen3-8B best(structured+demos,我们)** | **61.5** | **38.6** | e005 全量 |
| **Qwen3-8B SOTA(Rose-SQL,training-free)** | **72.73** | **55.21** | ← **要打的目标** |

**真实差距(Qwen3-8B track):我们 61.5 vs SOTA 72.73 = -11.2pp QM-TS / -16.6pp IM-TS。**
这比之前认知的大得多。**prompt 级约定(H2/structured/demos 各 +1~2pp)在 11pp 缺口面前是噪声**——
Rose-SQL 靠的是结构化状态追踪 + transition-pattern 检索,不是约定。→ 真正的杠杆是 e008
(状态继承核心),约定类实验(e007 已死)不再追加。CoSQL TS 待补。

---

## 1. 死方向账本(勿再投入;每条附处死证据)

| # | 方向 | 处死证据 | 出处 |
|---|---|---|---|
| D1 | LLM 开放式自检(有/无 exec 反馈) | recall 封顶 16-18%,同模型 6.7%;exec 反馈使 qwen 净增益反降 | self_verify 2×2 |
| D2 | LLM 二选一比较器(choice) | 分歧区 30% < 盲信qwen 51%;自我偏好(58% 选自家,自家仅23%对)+位置偏置 | g1_llm_comparator |
| D3 | LLM 分歧触发重写(repair) | 17%;双错 turn 修复 0/23;抄自家 45% | g1_repair |
| D4 | 手工势函数做选择/仲裁 | within-turn AUC≈0.5;仲裁 35%,推翻qwen 2胜13负(反向) | validate_potentials2, g1_arbiter |
| D5 | 预生成语言歧义触发器 | 硬错误覆盖 79-83% 但干净误触 73-80%,lift≈1;最好组合 lift 2.0 | g0_trigger_coverage |
| D6 | answer-type grounding(phi_ground) | 98% turn 上惰性(候选同值),set类(57%)设计上永零 | paper_core_analysis 9.6 |
| D7 | 跨轮 denotation 不变式做检测(phi_trans) | 可检验覆盖 10.6%,可检验 turn 上候选间方差=0(39/39) | paper_core_analysis 9.7 |
| D8 | 温度采样造多样性 | 11 候选 denotation 去重后 7.8%;4 生成器准确率差仅 3.2pp | pool_quality |
| D9 | 投票类选择(MBR/源上限)在分歧区 | 33%/35% < 51%;弱模型灌票(45% 错误簇单源主导) | g0'/9.5 |
| D10 | 单 pred 低成本错误检测 | 5 信号并集召回~30%;硬 linking(43%占比)77% 对全部信号隐形 | detect_repair_audit |
| D11 | 盲确定性修复当论文主张 | gold 定位后天花板 +3.0pp,真实净收益 ~+1pp | detect_repair_audit |
| D12 | FK-伪装提示重生成(H4) | 修3破31净-2.34pp;gold 常返回原始 code/id,"人类可读"是强加约定 | h4_fk_hint_regen |

**元结论(五次独立撞墙):解读类错误(硬 linking,43-47%)的判别信息不存在于
question/schema/execution 的任何组合中;LLM 判官被自我偏好腐蚀。**

## 2. 活信号清单(全部带数字)

| # | 信号 | 数字 | 已验证用途 / 未验证用途 |
|---|---|---|---|
| A1 | **S2 双推导执行分歧** | 触发 19%,精度 77%,lift 6.26(全项目最强) | ✅检测 ❌仲裁(G1);**未测:路由/弃权/级联阻断** |
| A2 | 投影约定 phi_proj | 候选池 +6/-0;post-hoc force-star 修 32/114 | ✅修复;**未测:生成侧 shot 对齐(打38.3%大类)** |
| A3 | value-snap(V2) | 适用 4 修 4(100%);CoSQL value 错误占比翻倍(7.1%) | ✅修复,CoSQL 更值钱 |
| A4 | AST 簇投票 > denotation 投票 | 71.7% vs 68.1%(旧池) | 未端到端验证 |
| A5 | exec_err / agg_bad | 精度 100%/64%,召回 2%/2% | 免费但小;做门不做主力 |
| A6 | FK-伪装检测器(H1,新) | 硬错误召回 9%,精度 37%,能抓经典陷阱 | 弱;仅配"带提示重生成" |
| A7 | 级联结构 | 硬错误 41% inherited,32/56 与上轮共享错误元素 | **未测:S2 触发时阻断污染历史** |
| A8 | 生成侧 headroom | 18.4% turn 全池无正确候选;TS 失败 33.6% | 提示词/shot/表示层未动过 |

## 3. 可证伪假设(问题/schema/SQL 三角度,每条带止损门)

### ✅ H2【问题角度|生成侧约定对齐】**已证实(2026-07-08),采纳**
system prompt 加 4 条 SELECT-投影约定规则(`--proj_conv`,默认 full)。
**全量 dev(1195 turns,TS):QM-TS 66.86→69.54(+2.68pp),IM-TS 44.87→51.31(+6.44pp),net +32。**
消融(`--proj_conv_mode conservative` 去 SELECT* 规则):增益砍 60%/70% → **SELECT* 规则因果主力**。
Caveat:churn 196/1195(prompt 扰动整体重排,对措辞敏感,非 surgical)。
**项目首个证实的正向组件**,pipeline 生成侧默认开启。待 H5 验证跨尺度。

### H3【SQL/状态角度|S2 级联阻断】
**假设**:S2 在 turn t 触发(77% 概率是错的)时,不把该 pred 带入 t+1 历史
(改带 qwen 版本或 [uncertain] 占位),可打断 41% 的 inherited 级联,IM 提升 ≥3pp。
**止损门**:60 对话 2x run,fired-turn 的下游 turn 准确率无 ≥3pp 提升 → 杀。
**预算**:60 对话 × 2 模型。**跨尺度**:分歧信号在弱模型上触发率更高,预期更有效(待 Qwen3-8B 验证)。

### ~~H4【schema 角度|FK-伪装带提示重生成】~~ **已处死(2026-07-08)**
实测修 3 破 31,净 **-2.34pp** → D12。教训:gold 常直接返回 code/id,
"返回人类可读列"是 benchmark 不遵守的强加约定;此类修复必被 EX 惩罚。

### ◑ H5【跨尺度复制】**部分证实(2026-07-08,Qwen3-8B)**
H2 在 8B 上:**QM-TS +2.16pp(跨尺度守住,vs dsv4 +2.68)**,但 IM-TS 仅 +1.18pp(vs +6.44),
proj_only 只降 2%(vs 26%)。→ **QM 增益非强模型特异;但"投影约定→多轮一致"机制能力依赖**
(8B 指令跟随弱,约定漏执行)。诚实主张:capability-gated,收益随基座能力增长。
未测:Qwen3-4B/14B 补单调性;S2 信号在 8B 上的精度(需 8B 双模型池)。

### H3 状态更新(2026-07-08):干预降级,诊断保留
预检:**级联系数 2.75x**(P错|上轮错53% vs |上轮对19%)——保留为论文特征化脊柱。
但 S2 可干预切片仅 ~10 net turns/150对话(上限),即时切换 +19 是 source-trust 非 H3 独有。
→ 不做独立在线 run;"S2 触发→改携带 qwen"作为 H2 pipeline 的搭车开关联合测。

### 自建 pipeline(仅由活组件装配,过门后才建)
```
生成(H2 约定对齐 prompt,已 gate PASS n=60,全量验证中)
  → S2 双推导核对(2x)
  → agree: 提交 + value-snap 门(A3;exec_err A5)
  → disagree: 信 qwen(source-trust)+ [搭车]改携带 qwen 阻断级联
```
**已死,不要放进 pipeline**:H4 提示重生成(D12)、确定性仲裁(D4)、LLM 比较/重写(D2/D3)。
现实预期(全量待定):唯一确认活的正向组件是 **H2**(n=60 时 QM-TS +4pp,全量大概率缩水);
S2 分歧路由的即时净 ≈ 全程 qwen(无独立增益)。**追平 SOTA 75.3 结构上依赖 H5:
证明 H2(+级联诊断)跨尺度后装配到更强开源基座**。不许诺超越,只交付可证伪路径 + 诚实负结果谱。
