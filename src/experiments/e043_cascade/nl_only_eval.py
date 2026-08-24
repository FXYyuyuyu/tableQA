#!/usr/bin/env python3
"""NL-only history ablation eval via BATCHED transformers generation (bypasses RAM-blocked vllm).
NL-only history = prior QUESTIONS only (no SQL) -> each turn is INDEPENDENT of prior predictions,
so all dev-turn prompts are built upfront and batch-generated. bf16 streamed to GPU (low CPU-RAM).

Usage: CUDA_VISIBLE_DEVICES=1 python .../nl_only_eval.py --shard 0 --nshards 2 --out src/runs/_nl0.jsonl
"""
import argparse
import json
import os
import sys
from types import SimpleNamespace

sys.path.insert(0, os.getcwd())
sys.path.insert(0, os.path.join(os.getcwd(), 'src'))
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

MODEL = '/data/fxy/models/qwen3-8b'


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--shard', type=int, default=0)
    ap.add_argument('--nshards', type=int, default=1)
    ap.add_argument('--out', required=True)
    ap.add_argument('--batch', type=int, default=8)
    ap.add_argument('--max_new', type=int, default=3000)
    a = ap.parse_args()

    from mtsql.common import bootstrap_paths
    bootstrap_paths()
    from mtsql.data.loader import load_dialogues
    from mtsql.gen.structured import StructuredPrompter
    from mtsql.gen.parser import structured_postprocess

    def db_path(dataset, db, testsuite=False):
        sub = 'database-testsuite' if testsuite else 'database'
        return os.path.join('data', dataset, sub, db, db + '.sqlite')

    tok = AutoTokenizer.from_pretrained(MODEL)
    tok.padding_side = 'left'
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token
    cfg = SimpleNamespace(dataset='sparc', model='Qwen3-8B', api_key='x', base_url='x',
                          run_dir='/tmp/_nlpm', prompt_mode='structured', history_mode='nl_only',
                          structured_demos=True, component_edit=False, rolestate=False,
                          multiplicity_rule=False, schema_mode='ddl', transition_k=0, proj_conv=False)
    os.makedirs('/tmp/_nlpm', exist_ok=True)
    pm = StructuredPrompter(cfg)

    dialogs = load_dialogues('sparc', 'dev')
    dialogs = [d for i, d in enumerate(dialogs) if i % a.nshards == a.shard]

    # build all (db, gold, prompt_str) — NL-only history = prior questions only
    items = []
    for di, dlg in enumerate(dialogs):
        db = dlg['database_id']
        for j, turn in enumerate(dlg['interaction']):
            inter = [{'utterance': dlg['interaction'][k]['utterance']} for k in range(j + 1)]
            msgs = pm.build(db, inter)
            ps = tok.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True,
                                         enable_thinking=True)
            items.append({'db': db, 'gold': turn['query'], 'prompt': ps})
    print(f'shard {a.shard}/{a.nshards}: {len(dialogs)} dialogs, {len(items)} turns', flush=True)

    model = AutoModelForCausalLM.from_pretrained(
        MODEL, torch_dtype=torch.bfloat16, attn_implementation='sdpa',
        device_map={'': 0}, low_cpu_mem_usage=True).eval()

    outf = open(a.out, 'w', encoding='utf-8')
    done = 0
    for s in range(0, len(items), a.batch):
        chunk = items[s:s + a.batch]
        enc = tok([c['prompt'] for c in chunk], return_tensors='pt', padding=True,
                  truncation=True, max_length=8000).to('cuda')
        with torch.no_grad():
            out = model.generate(**enc, max_new_tokens=a.max_new, do_sample=False,
                                  pad_token_id=tok.pad_token_id)
        gen = out[:, enc['input_ids'].shape[1]:]
        texts = tok.batch_decode(gen, skip_special_tokens=True)
        for c, txt in zip(chunk, texts):
            vdb = db_path('sparc', c['db'], testsuite=True)
            try:
                sql = structured_postprocess(txt, vdb)
            except Exception:
                sql = ''
            outf.write(json.dumps({'db': c['db'], 'gold': c['gold'], 'pred_sql': sql,
                                   'response': txt[:400]}, ensure_ascii=False) + '\n')
        outf.flush()
        done += len(chunk)
        if s % (a.batch * 10) == 0:
            print(f'  shard {a.shard}: {done}/{len(items)}', flush=True)
    outf.close()
    print(f'shard {a.shard} DONE: {done} turns -> {a.out}', flush=True)


if __name__ == '__main__':
    main()
