#!/usr/bin/env python3
"""e261 第 2 步:三条链各自 train 首轮失败 → v1 反思(与 e208 / e212 同一系统提示,思考开启)→ bank_<链>.jsonl(格式同 e212 bank_full)。
判对 = 官方语义(删 DISTINCT,原库)。用法:build_banks.py"""
import json, os, re, sys
from concurrent.futures import ThreadPoolExecutor, ProcessPoolExecutor
sys.path[:0] = [os.getcwd(), 'src', 'src/experiments/e193_baserate', 'src/experiments/e149_oracle_anatomy', 'src/experiments/e208_reflection']
from mtsql.common import bootstrap_paths; bootstrap_paths()
from mtsql.llm.client import LLMClient
from mtsql.config import RunConfig
from mtsql.gen.prompt import make_prompter
import nodistinct as N
from transform_probe import canon
from build_bank import SYS

E = 'src/experiments/e261_chain_lessons'
CH = ['e170_fix', 'e005', 'compedit_fix']


def main():
    cfg = RunConfig.from_yaml('src/runs/e147_e055fp/config.yaml'); pr = make_prompter(cfg)
    llms = [LLMClient('Qwen3-8B', f'http://localhost:{p}/v1', 'DUMMY', think=True) for p in (8017, 8018)]
    for c in CH:
        out = f'{E}/bank_{c}.jsonl'
        if os.path.exists(out): print('已存在', out); continue
        T = [t for t in map(json.loads, open(f'src/runs/e261b_{c}/traces.jsonl')) if t['turn_id'] == 0]
        jobs = sorted({(t['pred_sql'] or '', t['db_id']) for t in T} | {(t['gold'], t['db_id']) for t in T})
        with ProcessPoolExecutor(max_workers=20) as ex: R = dict(ex.map(N.job, jobs, chunksize=32))
        wrong = [t for t in T if not (R[(t['pred_sql'] or '', t['db_id'])] is not None and R[(t['gold'], t['db_id'])] is not None
                                      and canon(R[(t['pred_sql'] or '', t['db_id'])]) == canon(R[(t['gold'], t['db_id'])]))]
        print(f'{c}:train 首轮 {len(T)},答错 {len(wrong)}({100*len(wrong)/len(T):.1f}%)', flush=True)

        def one(ix):
            i, t = ix
            reasoning = re.sub(r'(?s)^.*</think>', '', t['response'] or '').strip()[-1500:]
            user = (f'Database schema:\n{pr._pm.get_db_prompt(pr._args, t["db_id"])}\n\nConversation so far:\n(this is the first question)\n\n'
                    f'Current question: {t["question"]}\n\nSystem reasoning:\n{reasoning}\n\nWrong SQL: {t["pred_sql"]}\n\nCorrect SQL: {t["gold"]}')
            try: r = llms[i % 2].chat([{'role': 'system', 'content': SYS}, {'role': 'user', 'content': user}], max_tokens=4000, think=True)
            except Exception: r = ''
            txt = re.sub(r'(?s)^.*</think>', '', r or '')
            g = lambda lab: (re.search(rf'(?is)^\s*{lab}\s*:\s*(.+?)(?=^\s*(MISTAKE|CAUSE|LESSON|STEPS)\s*:|\Z)', txt, re.M) or [None, ''])[1].strip()
            return dict(key=[f'{c}_{t["dialog_id"]}', 0], db=t['db_id'], prev_q=[], q=t['question'], gold=t['gold'], wrong=t['pred_sql'],
                        wrong_chain=c, n_wrong=1, mistake=g('MISTAKE'), cause=g('CAUSE'), lesson=g('LESSON'), steps=g('STEPS'))
        with open(out, 'w', encoding='utf-8') as f, ThreadPoolExecutor(max_workers=48) as ex:
            for n, r in enumerate(ex.map(one, enumerate(wrong))):
                f.write(json.dumps(r, ensure_ascii=False) + '\n'); f.flush()
        B = [json.loads(l) for l in open(out)]
        print(f'  {c}:经验 {len(B)} 条,有 LESSON 的 {sum(bool(b["lesson"]) for b in B)}', flush=True)


if __name__ == '__main__':
    main()
