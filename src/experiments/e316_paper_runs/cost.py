#!/usr/bin/env python3
"""e316 成本表(零 GPU):每轮 LLM 调用次数与输出 token(Qwen3 分词器,含 <think> 推理)。
调用次数按范式:plan2 每轮 2 次(先计划,再写 SQL),其余 1 次;chainrw 自 e133 起改写与 SQL 在同一次调用里输出(paradigms.chainrw 只有一次 _chat),
10-26 更正(此前按 2 次算,合计误为 10);同步替换的重生成计入(在线部署时偏离链本就需要生成,
复用原输出只是离线实现)。输出 token 只统计最终记录的回复(两步范式的第一步未记录,表中另注)。
用法:cost.py <名称>=<运行名,逗号分隔> ...(dev 1203 轮)"""
import json, os, sys
import numpy as np
REPO = '/data/fxy/workspace/text2sql-multiturn-GPT'
os.chdir(REPO)
from transformers import AutoTokenizer
TOK = AutoTokenizer.from_pretrained('/data/fxy/models/qwen3-8b')
TWO = ('plan2',)


def run_cost(r):
    T = [json.loads(l) for l in open(f'src/runs/{r}/traces.jsonl', encoding='utf-8')]
    n = [len(TOK(t.get('response') or '', add_special_tokens=False)['input_ids']) for t in T]
    calls = 2 if any(x in r for x in TWO) else 1
    return len(T), calls, float(np.mean(n)), float(np.median(n))


for spec in sys.argv[1:]:
    name, runs = spec.split('=', 1); tot_calls = tot_tok = 0
    print(f'=== {name}', flush=True)
    for r in runs.split(','):
        nt, c, m, md = run_cost(r); tot_calls += c; tot_tok += m
        print(f'  {r:<40} 轮 {nt}  调用/轮 {c}  输出 token/轮 均值 {m:.0f} 中位 {md:.0f}', flush=True)
    print(f'  合计:调用/轮 {tot_calls},记录的输出 token/轮 {tot_tok:.0f}', flush=True)
