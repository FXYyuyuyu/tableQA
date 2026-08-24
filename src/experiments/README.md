# Experiments Registry — 新方法实验索引

新方法实验全部在 `src/` 下,与根目录已完成的 `scripts/`+`log/` 旧实验区分开。

## 目录布局(data/ 留在根,其余新代码在 src/)
```
src/mtsql/        核心包(可复用库:data / llm / gen / state / execution / selection / pipeline / evaluation)
src/configs/      每实验一份 yaml(运行时快照进 run 目录)
src/experiments/  本索引 + 每实验一目录(eNNN_短名/README.md)
src/runs/         运行产物(gitignore:config.yaml + traces.jsonl + pred.sql + metrics.json)
src/tests/        单元冒烟
```
根目录冻结不动:`scripts/`+`log/`+`main.py`+`util/`+`t2sql/` = 已完成旧实验;`data/`+`eval/` 新旧共用。

## 维护规则
1. **一实验一编号目录** `eNNN_短名/README.md`,用下方模板;结论跑完立即回填。
2. 可复用逻辑沉入 `src/mtsql/`;一次性分析脚本留在该实验目录,**绝不进包**。
3. 实验只 `import mtsql`,不复制粘贴 loader/evaluator。
4. 每个实验**预注册止损门**(开跑前写死),跑完记 PASS/FAIL,不事后改门。
5. 结论同步三处:本索引表(一行) + 该实验 README(详情) + `docs/EXPERIMENT_LOG.md`(叙事)。
6. 近期(2026-08)机制综述与方法论纪律见 `SUMMARY_2026-08.md`;历史叙事仍在 `docs/EXPERIMENT_LOG.md`。
7. 统一入口:`PYTHONPATH=src:. python -m mtsql --config src/configs/eNNN_*.yaml`。
8. 指标一律双口径(TS=testsuite 多库=对标论文;EX=单库),**永远标口径**。

## 每个实验 README 模板
```
# eNNN — 短名
- 目的:一句话要回答的问题
- 对象:数据集 / 基座模型 / 输入池
- 方法:改了什么、怎么测(对照组)
- 时间:开始 → 结束(YYYY-MM-DD)
- 预注册门:开跑前写死的通过条件
- 主要指标:QM-TS / IM-TS(+ EX 参考),对照 baseline 的 Δ
- 结论:PASS/FAIL + 一句话去向
- 产物:src/runs/<run_name>/ ; 分析脚本:<路径>
```

## 索引表(按编号,时间倒序追加新行在上方)

| # | 时间 | 目的 | 对象 | 方法 | 主要指标(TS) | 结论 |
|---|---|---|---|---|---|---|
| 部署栈 | 2026-08-23 | 当前最优系统的完整刻画与无gold审计 | sparc全量 / Qwen3-8B单模型 | 8候选+R1/R2修复+执行一致性选择 | **QM-TS 70.49** / IM-TS 48.60(EX 75.39/54.50,EM 62.51/40.30);oracle 81.55 | **当前最优**;失败面=选择墙11.1pp+级联3.0pp+能力墙15.5pp;详见 deployment_stack/ |
| e080 | 2026-08-23 | 去-think历史能否在栈级存活(e078教训:单候选增益可被集成吸收) | sparc全量 / API口径 / 8候选 | 历史剥离`<think>`,保留结构化结论 | 全轮 +1.25(χ²=2.85 n.s.);**有历史轮 +2.18(χ²=4.45 p<0.05)** | **栈级PASS但API口径**;深度单调(0/+1.2/+2.2/+6.7);⚠交叉核对显示74%修复轮本地已答对,本地未验证 |
| e079 | 2026-08-20 | 推理草稿作为历史是否有害(think仅作辅助) | sparc全量 / API口径 / 单链因果 | 同上,单候选 | +1.66 QM / +3.31 IM(χ²=3.12 n.s.) | 方向一致、深度单调;与e008a有损摘要有本质区别;详见 e079_nothink/ |
| e076/e077 | 2026-08-18 | 级联传导强度的因果测量(修正此前A/B固定历史的设计盲区) | sparc全量 / API口径 | 因果式运行:各条件用自己前轮输出作历史 | 修正首轮→下游**+27.1pp**;破坏→**−40.9pp** | **传导真实存在**;首轮边际价值≈普通轮1.5倍;发现完整think历史导致混沌敏感→催生e079 |
| e054-e061 | 2026-08-17 | 轮间类比示例检索的效果与作用机理 | sparc全量 / Qwen3-8B | 训练集转移对检索,k/检索器/渲染多维消融 | 单候选 65.09→**66.33(+1.24)**;栈 68.00→**70.49** | **PASS**;机理=**词面类比非结构模仿**(12项结构导向改动全部≤0);详见 retrieval_mechanism/ |
| e009 | 排队 | 同模型 edit/scratch 双通道分歧能否当信号 | sparc / deepseek / b2池 | 零API离线预检分歧率×精度 | — | 预检 lift≥3 才上线 |
| e008 | 排队 | 状态继承 v2:SQLState 摘要历史 vs raw-CoT 历史(核心创新) | sparc / 双尺度 | REFINE 显式成分编辑 + 紧凑状态历史 | 门:IM-TS↑ 且 QM 不掉 | 待 e006f |
| e006f | 2026-07-09 | deepseek 全量确认(头条 run) | sparc全量 / deepseek | structured+demos+snap | 门:QM-TS ≥0.685(coe+H2 0.6954−1pp) | 运行中 |
| e007 | 2026-07-09 | 第二约定族(多重性(DISTINCT/IN-子查询 vs gold 保留重复行))全量 | sparc全量 / Qwen3-8B | +multiplicity_rule | QM-TS 0.6035 vs 0.6151 | **FAIL(-1.2pp)弱模型盲删DISTINCT;降级ds-only暂缓** |
| e006 | 2026-07-09 | 强模型公平对照 | sparc60 / deepseek | structured+demos+snap | QM-TS **0.694** vs coe+H2 0.687 | **PASS +0.7pp;e002 结论作废(伪影)** |
| e005 | 2026-07-09 | e004 增益全量守否 | sparc全量 / Qwen3-8B | structured+demos+snap 全量 | QM-TS 0.6151 vs 门 0.6193;1.72s/turn(快42%) | **FAIL(平局)**;60对话优势=样本偏差;定位改"同精度更快" |
| e004 | 2026-07-09 | 弱模型加结构化示范能否修弱点 | sparc60 / Qwen3-8B | structured + 2 示范 + snap | QM-TS 0.599(+3.4)/IM 0.433(+10);schema_col 15→5 | **真目标 PASS**(经 schema_col 非投影,坏代理同 H2) |
| e003 | 2026-07-09 | value-snap 兜底净增? | sparc60 / Qwen3-8B / structured | lower→exact case-snap | 触发 0/147,指标全同 | **不可判,保留为默认**;分解定向 e004(proj 39%) |
| e002 | 2026-07-09 | 结构化生成 vs CoE(强/弱模型 + 时长) | sparc60 / deepseek+Qwen3-8B | structured plan vs coe_wrap | 强:−6.8pp;**弱:+5.4pp 且快43%**;IM 均降 | **能力依赖反转**:弱模型用,强模型不用 |
| e001 | 2026-07-09 | 自有管线复现已测基线(验证管线非方法) | sparc / deepseek-v4-pro / — | coe_wrap(逐字节复用legacy prompt) | QM-TS 67.1 / IM-TS 43.8(base 66.4/44.5) | **PASS**(噪声内,历史携带正确) |

基线/SOTA 参照(SParC TS,Rose-SQL 是 training-free 须同基座比):
- deepseek 复现 66.4/44.5;+H2 69.5/51.3。
- **Qwen3-8B track（主战场）:我们 base 59.8、best 61.5；SOTA Rose-SQL@Qwen3-8B = 72.73 / 55.21 → 差 -11.2pp/-16.6pp。**
- gpt-oss-20b track:Rose-SQL 75.3/59.5(非 Qwen3-8B 对标)。
- **杠杆判断:约定类 prompt +1~2pp 是噪声,11pp 缺口靠 e008 状态追踪核心。**
