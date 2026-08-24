#!/usr/bin/env python3
"""Decontextualization test: generate SQL SINGLE-TURN from the model's own INTENT rephrasing (no
history, no prior SQL). Each turn is independent -> batchable (bypasses RAM-blocked vllm).
Run on pred-context INTENTs (e017_think) AND gold-context INTENTs (e017_goldH) to measure the
INTENT-single-turn cascade tax vs the full 7.23.

Usage: CUDA_VISIBLE_DEVICES=1 python .../intent_singleturn_eval.py --src_run e017_think_qwen --out ...
"""
import argparse
import json
import os
import re
import sys
from types import SimpleNamespace

sys.path.insert(0, os.getcwd())
sys.path.insert(0, os.path.join(os.getcwd(), 'src'))
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

MODEL = '/data/fxy/models/qwen3-8b'
INTENT = re.compile(r'(?im)^\s*INTENT\s*:\s*(.+?)\s*$')


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--src_run', required=True)     # traces to pull INTENT from
    ap.add_argument('--out', required=True)
    ap.add_argument('--batch', type=int, default=6)
    ap.add_argument('--max_new', type=int, default=3000)
    a = ap.parse_args()

    from mtsql.common import bootstrap_paths
    bootstrap_paths()
    from mtsql.gen.structured import StructuredPrompter
    from mtsql.gen.parser import structured_postprocess

    def db_path(db, ts=True):
        return os.path.join('data', 'sparc', 'database-testsuite' if ts else 'database', db, db + '.sqlite')

    tok = AutoTokenizer.from_pretrained(MODEL)
    tok.padding_side = 'left'
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token
    cfg = SimpleNamespace(dataset='sparc', model='Qwen3-8B', api_key='x', base_url='x',
                          run_dir='/tmp/_itpm', prompt_mode='structured', history_mode='response',
                          structured_demos=True, component_edit=False, rolestate=False,
                          multiplicity_rule=False, schema_mode='ddl', transition_k=0, proj_conv=False)
    os.makedirs('/tmp/_itpm', exist_ok=True)
    pm = StructuredPrompter(cfg)

    rows = [json.loads(l) for l in open(f'src/runs/{a.src_run}/traces.jsonl', encoding='utf-8') if l.strip()]
    items = []
    for t in rows:
        m = INTENT.search(t.get('response', '') or '')
        intent = m.group(1).strip() if m else t['question']     # fall back to raw question
        msgs = pm.build(t['db_id'], [{'utterance': intent}])     # SINGLE-TURN, no history
        ps = tok.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True, enable_thinking=True)
        items.append({'db': t['db_id'], 'gold': t['gold'], 'prompt': ps, 'intent': intent})
    print(f'{a.src_run}: {len(items)} turns (single-turn from INTENT)', flush=True)

    model = AutoModelForCausalLM.from_pretrained(
        MODEL, torch_dtype=torch.bfloat16, attn_implementation='sdpa',
        device_map={'': 0}, low_cpu_mem_usage=True).eval()

    outf = open(a.out, 'w', encoding='utf-8')
    for s in range(0, len(items), a.batch):
        chunk = items[s:s + a.batch]
        enc = tok([c['prompt'] for c in chunk], return_tensors='pt', padding=True,
                  truncation=True, max_length=8000).to('cuda')
        with torch.no_grad():
            out = model.generate(**enc, max_new_tokens=a.max_new, do_sample=False,
                                  pad_token_id=tok.pad_token_id)
        for c, txt in zip(chunk, tok.batch_decode(out[:, enc['input_ids'].shape[1]:], skip_special_tokens=True)):
            try:
                sql = structured_postprocess(txt, db_path(c['db']))
            except Exception:
                sql = ''
            outf.write(json.dumps({'db': c['db'], 'gold': c['gold'], 'pred_sql': sql,
                                   'intent': c['intent']}, ensure_ascii=False) + '\n')
        outf.flush()
        if s % (a.batch * 15) == 0:
            print(f'  {a.src_run}: {min(s + a.batch, len(items))}/{len(items)}', flush=True)
    outf.close()
    print(f'{a.src_run} DONE -> {a.out}', flush=True)


if __name__ == '__main__':
    main()
