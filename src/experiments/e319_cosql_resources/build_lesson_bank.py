#!/usr/bin/env python3
"""e319 CoSQL 版(由 e212 build_bank_full.py 生成:CoSQL train 全量 e055fp 答错轮做同一 v1 式反思;不并入 SParC 镜像集库)。e212 全 train 经验库:e055fp 在镜像集外 train(2614 段)上的输出,按官方口径(删 DISTINCT)判对,答错的轮做 v1 式反思
(六行程式推理 + 错误 SQL + 正确 SQL,同 e208 的系统提示),两个服务分摊;再与镜像集 v1 库合并 → bank_full.jsonl。"""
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

OUT = 'src/experiments/e319_cosql_resources/bank_cosql.jsonl'


def main():
    T = []
    for p in ('a', 'b'):
        for l in open(f'src/runs/e319t_e055fp_{p}/traces.jsonl', encoding='utf-8'):
            t = json.loads(l); t['_part'] = p; T.append(t)
    jobs = sorted({(t['pred_sql'] or '', t['db_id']) for t in T} | {(t['gold'], t['db_id']) for t in T})
    with ProcessPoolExecutor(max_workers=24) as ex: R = dict(ex.map(N.job, jobs, chunksize=64))
    by = {}
    for t in T: by[(t['_part'], t['dialog_id'], t['turn_id'])] = t
    wrong = []
    for t in T:
        a, g = R[(t['pred_sql'] or '', t['db_id'])], R[(t['gold'], t['db_id'])]
        ok = a is not None and g is not None and canon(a) == canon(g)
        if not ok: wrong.append(t)
    print(f'全 train(镜像集外){len(T)} 轮;e055fp 答错 {len(wrong)}({100*len(wrong)/len(T):.1f}%)', flush=True)
    cfg = RunConfig.from_yaml('src/experiments/e319_cosql_resources/cfg/e319t_e055fp_a.yaml'); pr = make_prompter(cfg)
    llms = [LLMClient('Qwen3-8B', f'http://localhost:{port}/v1', 'DUMMY', think=True) for port in (8017, 8018)]

    def one(ix):
        i, t = ix
        prev = [by[(t['_part'], t['dialog_id'], j)] for j in range(t['turn_id'])]
        ctx = '\n'.join(f'Q{j + 1}: {x["question"]}\nCorrect SQL: {x["gold"]}' for j, x in enumerate(prev)) or '(this is the first question)'
        reasoning = re.sub(r'(?s)^.*</think>', '', t['response'] or '').strip()[-1500:]
        user = (f'Database schema:\n{pr._pm.get_db_prompt(pr._args, t["db_id"])}\n\nConversation so far:\n{ctx}\n\n'
                f'Current question: {t["question"]}\n\nSystem reasoning:\n{reasoning}\n\nWrong SQL: {t["pred_sql"]}\n\nCorrect SQL: {t["gold"]}')
        try: r = llms[i % 2].chat([{'role': 'system', 'content': SYS}, {'role': 'user', 'content': user}], max_tokens=4000, think=True)
        except Exception: r = ''
        txt = re.sub(r'(?s)^.*</think>', '', r or '')
        g = lambda lab: (re.search(rf'(?is)^\s*{lab}\s*:\s*(.+?)(?=^\s*(MISTAKE|CAUSE|LESSON|STEPS)\s*:|\Z)', txt, re.M) or [None, ''])[1].strip()
        return dict(key=[f'full{t["_part"]}{t["dialog_id"]}', t['turn_id']], db=t['db_id'], prev_q=[x['question'] for x in prev], q=t['question'],
                    gold=t['gold'], wrong=t['pred_sql'], wrong_chain='e055fp', n_wrong=1,
                    mistake=g('MISTAKE'), cause=g('CAUSE'), lesson=g('LESSON'), steps=g('STEPS'))
    with open(OUT, 'w', encoding='utf-8') as f:
        with ThreadPoolExecutor(max_workers=48) as ex:
            for n, r in enumerate(ex.map(one, enumerate(wrong))):
                f.write(json.dumps(r, ensure_ascii=False) + '\n'); f.flush()
                if n % 200 == 0: print(f'  {n}/{len(wrong)}', flush=True)
    print('完成', flush=True)


if __name__ == '__main__':
    main()
