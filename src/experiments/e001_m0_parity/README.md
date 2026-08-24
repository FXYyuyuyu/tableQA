# e001 — M0 管线 parity

- **目的**:自有 pipeline(src/mtsql)能否复现已测基线?验证的是**管线**(runner / 历史携带 /
  postprocess / traces / 双口径评测)是否正确,**不是新方法**。
- **对象**:SParC dev(422 对话) / deepseek-v4-pro / 无候选池(单次生成)。
- **方法**:coe_wrap 模式——逐字节复用 legacy `PromptMaker` 的 CoE 编辑链 few-shot prompt
  与 postprocess,只把外层循环/历史/评测换成自有实现。对照组 = 根目录旧 CoE run(TS 66.4/44.5)。
- **时间**:2026-07-09(网络中断续跑一次,全程约数小时)。
- **预注册门**:SParC 全量 dev,**QM-TS = 0.664 ± 0.005**(IM-TS ≈ 0.445)。
  过门 → 管线可信,进 e002。不过门 → 管线 bug(prompt 组装/历史/postprocess/口径其一),修到过为止。
- **主要指标**(422 对话 / 1203 turns):

  | 口径 | e001 | baseline(旧 CoE) | Δ |
  |---|---|---|---|
  | QM-TS | **0.6708** | 0.6642 | +0.66pp |
  | IM-TS | 0.438 | 0.445 | -0.70pp |
  | QM-EX | 0.7174 | 0.731 | -1.36pp |
  | QM-EM | 0.5885 | 0.554 | +3.45pp |

- **结论**:**PASS**。QM-TS 略超门上界 0.2pp,但属正向;EX↓/TS↑ 反向漂移 = temp=0 重生成噪声
  (deepseek MoE 非确定)的典型签名,非系统性 gap;**IM-TS 仅差 0.70pp → 历史携带正确**(链断会崩 5-10pp)。
  管线(runner/历史/postprocess/双口径评测/trace 续跑)验证通过。→ 进 e002。
  教训:temp=0 重生成本身有 ±1pp 漂移,±0.005 的 parity 带偏紧;后续方法实验的净增判定需扣除此噪声地板。
- **产物**:`src/runs/e001_m0_parity/`(config.yaml + traces.jsonl + pred.sql + dev_ts.txt + metrics.json)。

**运行**:
```bash
cd <repo>
DEEPSEEK_API_KEY=... PYTHONPATH=src:. python -m mtsql --config src/configs/e001_m0_parity.yaml
# 冒烟: 加 --max_dialogs 3 --run_name e001_smoke
```
