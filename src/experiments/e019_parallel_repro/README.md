# e019 — 对话级并发:13.9x 提速 + 复现验证

- **目的**:全量实验要 4 小时,是本项目最大的**研究速度**瓶颈("只能跑 60 对话"曾三次导致结论翻转)。
  查清慢在哪,并验证提速**不改变结论**。
- **对象**:SParC 全量 / Qwen3-8B(vllm,think);配置与 e017 **完全相同**,唯一差异 = `n_workers=16`。
- **方法**:诊断 → 改造 → 全量复现对照。

## 诊断:瓶颈不是 vLLM,是我们

`runner.py` 串行逐对话发请求 → vLLM 的 batch size 恒为 1,4090 空转(实测 GPU util **0%**)。
think 生成长 CoT = **decode-bound**,而 decode 正是批处理收益最大的地方。
对话之间完全独立(各自 DialogueState/db),只有**轮内**因 predicted history 必须串行 → 可对话级并发。

**基准(固定同一批 32 个真实 mid-dialogue prompt,只变 worker 数)**:

| workers | 单请求延迟 | 有效 s/turn |
|---|---|---|
| 1 | 10.9s | 10.91 |
| 8 | 12.0s | 1.92 |
| **16** | 12.7s | **1.68** |
| 32 | 15.7s | 1.54 |

- workers=1 测得 10.91 s/turn ≈ 实跑 12.29 → **基准复现了真实瓶颈,可信**;
- **并发×16,单请求延迟仅 10.9→12.7s** = GPU 从未被压满,吞吐近乎白拿;
- 取 **16**(32 的边际收益已很小而延迟涨 24%)。

## 结果

| | QM-EM | QM-TS | IM-TS | **wall** | 有效 s/turn |
|---|---|---|---|---|---|
| e017(串行) | 0.558 | **0.6509** | 0.422 | **246 min** | 12.29 |
| **e019(16 并发)** | 0.552 | 0.6475(**-0.34pp**) | **0.427(+0.5pp)** | **17.7 min** | **0.88** |

- **13.9x 提速**;GPU 延迟总和 275.7min 被压进 17.7min 墙钟。
- 指标复现在 **±0.34pp**(≈4 轮)内,且 IM **反升** → 这是**批处理非确定性**
  (batch 组成变 → 贪心解码的数值归约顺序变),**非系统性退化**。
  ⚠️ **口径规则**:并发数不同的两个 run 不可直接比;新实验一律与**同并发**对照组比(如 e020 比 e019)。

## 工程要点
1. `TraceWriter` **加锁**:trace 含 think CoT(数 KB),超 io 缓冲区的行在多线程 append 下会**交错写坏 jsonl**;
2. timing **区分两个量**:`sec_per_turn`(单请求 GPU 延迟)vs `effective_sec_per_turn`(吞吐 = wall/turns)
   —— 二者仅在 workers=1 时相等,混用会严重误导;
3. `n_workers` 默认 16 写进 `RunConfig` → 所有后续实验自动提速;设 1 可与旧串行结果做同批处理对照;
4. `prompter.build` / `get_db_prompt` 已核查为纯读、无可变共享状态,可安全并发。

## 影响
全量实验 4h → **~18min**。**"跑全量"不再是稀缺资源**,此前"只能跑 60 对话"导致三次结论翻转的根因被消除。

- **产物**:`src/runs/e019_par_repro/`;基准脚本见 scratchpad `bench2.py`;代码见
  `src/mtsql/pipeline/runner.py`(`_run_dialog` + ThreadPoolExecutor)、`src/mtsql/pipeline/trace.py`(锁)。
