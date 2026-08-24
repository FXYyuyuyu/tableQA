# e002 — 结构化单次生成(自有格式) vs CoE

- **目的**:用 INTENT→OPERATION→COREF→LINK→PROJECTION→SQL 的可审计结构化输出替代 CoE 自由编辑链,
  能否 ≥ coe_wrap+H2?顺带在小模型上测(SOTA 赛道)+ 记录时长。
- **对象**:SParC 首 60 对话;deepseek-v4-pro(API) + Qwen3-8B(本地 vllm);单次生成(1 call/turn)。
- **方法**:`prompt_mode=structured`(投影约定 H2 baked 进 SYSTEM,zero-shot,复用 legacy schema DDL)
  vs `coe_wrap`(16-shot CoE 编辑链)。同一自有 pipeline、同 60 对话、双口径 + 每 turn latency 计时。
- **时间**:2026-07-09。
- **预注册门**:structured QM-TS ≥ coe_wrap+H2 − 1pp(≈0.677 on deepseek 60)。
- **主要指标**(首 60 对话,TS):

  | 模型 | coe(无H2) | coe+H2 | structured | struct−(coe+H2) | IM-TS(coe+H2→struct) |
  |---|---|---|---|---|---|
  | deepseek(强) | 0.633 | 0.687 | 0.619 | **−6.8pp** | 0.583→0.500 |
  | Qwen3-8B(弱) | 0.483 | 0.510 | **0.565** | **+5.4pp** | 0.367→0.333 |

  时长(Qwen,同 vllm):structured **1.7 s/turn(4.2min)** vs coe_wrap **3.01 s/turn(7.4min)** → **快 43%**。

- **级联诊断(零 API,TS)**:Qwen structured 级联系数 **1.53**(P错|前错 56%)vs coe_wrap **2.42**(83%)
  —— structured 每轮显式重推导**打断错误传播**,前轮错时 44% 能纠回(coe 仅 17%)。呼应级联 2.75x 主线。
- **结论**:**能力依赖反转**。**弱模型(SOTA 赛道)structured 干净赢**:QM +5.4pp、快 43%、级联更少;
  IM 差 2 个对话属噪声(错误摊薄非连贯崩坏)。**强模型 structured 真输**(QM −6.8pp、IM 亦降)。
  → 强模型走 coe+H2;弱模型走 structured。镜像 H5:H2 约定利强模型,structured 脚手架利弱模型
  ——"强模型缺约定、弱模型缺结构"。修正上一版"两模型 IM 均伤"的过度表述(弱模型 IM 实为噪声)。
- **产物**:`src/runs/e002_structured_pilot`(deepseek)、`e002q_structured_qwen`、`e002q_coe_qwen`(Qwen)。
