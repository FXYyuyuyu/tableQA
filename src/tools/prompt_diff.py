#!/usr/bin/env python3
"""提示词差异检查(J7):两个配置在同一份历史下,实际送进模型的提示词有多少轮不同。
用法:PYTHONPATH=src:. python src/tools/prompt_diff.py <cfgA.yaml> <cfgB.yaml> --ref-run <run> [--n 200]
任何"历史/提示词层机制"的实验在生成之前都应先跑这个:若差异 0 轮,该机制是空操作。"""
import argparse, json, sys, random
from collections import defaultdict
sys.path.insert(0, 'src'); sys.path.insert(0, '.')
from mtsql.common import bootstrap_paths; bootstrap_paths()
from mtsql.config import RunConfig
from mtsql.gen.prompt import make_prompter
from transformers import AutoTokenizer
ap = argparse.ArgumentParser(); ap.add_argument('a'); ap.add_argument('b')
ap.add_argument('--ref-run', required=True); ap.add_argument('--n', type=int, default=200)
ap.add_argument('--model-path', default='/data/fxy/models/qwen3-8b')
A = ap.parse_args()
tok = AutoTokenizer.from_pretrained(A.model_path)
TR = defaultdict(dict)
for l in open(f'src/runs/{A.ref_run}/traces.jsonl', encoding='utf-8'):
    t = json.loads(l); TR[str(t['dialog_id'])][t['turn_id']] = t
R = [json.loads(l) for l in open('src/experiments/e081_contrastive/cache.jsonl', encoding='utf-8')]
idx = [t for t, r in enumerate(R) if r['turn_id'] > 0]
random.Random(0).shuffle(idx); idx = idx[:A.n]
def prompts(cfg_path):
    cfg = RunConfig.from_yaml(cfg_path, run_name='_prompt_diff')
    pp = make_prompter(cfg)
    out = {}
    for t in idx:
        r = R[t]; did, j = str(r['dialog_id']), r['turn_id']
        inter = [{'utterance': TR[did][k]['question'], 'query': TR[did][k]['response'] or ''} for k in range(j)]
        inter.append({'utterance': r['question']})
        msgs = pp.build(r['db_id'], inter)
        # 关键:比较**模板渲染后**的文本(模板会删除历史 <think>)
        out[t] = tok.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True, enable_thinking=bool(getattr(cfg, 'think', False)))
    return out
PA, PB = prompts(A.a), prompts(A.b)
diff = [t for t in idx if PA[t] != PB[t]]
la = sum(len(tok(PA[t])['input_ids']) for t in idx) / len(idx)
lb = sum(len(tok(PB[t])['input_ids']) for t in idx) / len(idx)
print(f'样本 {len(idx)} 个追问轮(历史取自 {A.ref_run})')
print(f'  提示词不同的轮:{len(diff)} / {len(idx)} = {100*len(diff)/len(idx):.1f}%')
print(f'  平均长度:A {la:.0f} token   B {lb:.0f} token   差 {lb-la:+.0f}')
if not diff:
    print('  ⚠ 两个配置在提示词层面完全相同 —— 该"机制"是空操作,不要用生成结果去比较它。')
