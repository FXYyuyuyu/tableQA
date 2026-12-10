#!/usr/bin/env python3
"""e246 带程式的转移示例(用户第 3 点:让模型看到正确 SQL 后反推六行程式,作为示例中的推理示范)。
1 collect:用 e055fp 的检索器(追问检索只依赖问句)收集 dev 与 train 镜像集追问轮会检索到的全部 train 转移(train 排除同库)。
2 derive:每条转移交给模型(六行程式系统提示 + 反推指令,不开思考),写出通向给定正确 SQL 的六行程式;SQL 行须与正确 SQL 一致,否则丢弃。
输出 programs.jsonl(键 = 规范化的 prev_q / cur_q / cur_sql)。用法:python derive.py collect|derive"""
import json, os, re, sys
from concurrent.futures import ThreadPoolExecutor
sys.path[:0] = [os.getcwd(), 'src']
from mtsql.common import bootstrap_paths; bootstrap_paths()
from mtsql.config import RunConfig
from mtsql.gen.prompt import make_prompter
from mtsql.llm.client import LLMClient
from mtsql.data.loader import load_dialogues
import mtsql.planning.transition as TR

E = 'src/experiments/e246_program_demos'
norm = lambda s: ' '.join((s or '').lower().split())
key = lambda e: norm(e['prev_q']) + ' || ' + norm(e['cur_q']) + ' || ' + norm(e['cur_sql'])
INSTR = ('\n\nNow you are shown a follow-up question together with its CORRECT SQL. Write the labelled lines exactly as a careful solver '
         'following the rules above would, so that they lead to this correct SQL. The SQL line must be exactly the given correct SQL.')


def collect():
    cfg = RunConfig.from_yaml('src/runs/e215d_e055fp_lessonfirst/config.yaml'); pr = make_prompter(cfg)
    ti = pr._tindex; out = {}
    for split in ('dev', 'train'):
        D = load_dialogues('sparc', split)
        if split == 'train':
            ids = json.load(open('src/experiments/e147_train_mirror/mirror_ids.json')); D = [D[i] for i in ids]
        for d in D:
            TR._TLS.exclude_db = d['database_id'] if split == 'train' else None
            it = d['interaction']
            for j in range(1, len(it)):
                for e in ti.retrieve(it[j]['utterance'], cfg.transition_k, from_rs=None, embed=cfg.transition_embed, prev_q=it[j - 1]['utterance'],
                                     hybrid=getattr(cfg, 'transition_hybrid', False), bm25=getattr(cfg, 'transition_bm25', False)):
                    out[key(e)] = dict(prev_q=e['prev_q'], prev_sql=e['prev_sql'], cur_q=e['cur_q'], cur_sql=e['cur_sql'])
    # 每条转移对应的 train 库:按 (prev_q, cur_q) 在 train 对话中定位
    loc = {}
    for d in load_dialogues('sparc', 'train'):
        it = d['interaction']
        for j in range(1, len(it)):
            loc[norm(it[j - 1]['utterance']) + ' || ' + norm(it[j]['utterance'])] = d['database_id']
    with open(f'{E}/transitions.jsonl', 'w', encoding='utf-8') as f:
        for k, e in out.items():
            e['key'] = k; e['db'] = loc.get(norm(e['prev_q']) + ' || ' + norm(e['cur_q']))
            f.write(json.dumps(e, ensure_ascii=False) + '\n')
    print('转移', len(out))


def derive():
    cfg = RunConfig.from_yaml('src/runs/e215d_e055fp_lessonfirst/config.yaml'); pr = make_prompter(cfg)
    sysmsg = pr.build('flight_2', [{'utterance': 'x'}])[0]['content'] + INSTR
    llms = [LLMClient(cfg.model, f'http://localhost:{p}/v1', cfg.api_key, think=False) for p in (8017, 8018)]
    X = [json.loads(l) for l in open(f'{E}/transitions.jsonl', encoding='utf-8')]
    done = set()
    if os.path.exists(f'{E}/programs.jsonl'):
        done = {json.loads(l)['key'] for l in open(f'{E}/programs.jsonl', encoding='utf-8')}
    jobs = [x for x in X if x['key'] not in done and x.get('db')]
    print(f'待反推 {len(jobs)} / {len(X)}', flush=True)

    def one(ix):
        i, x = ix
        user = (f'Database schema:\n{pr._pm.get_db_prompt(pr._args, x["db"])}\n\nPrevious question: {x["prev_q"]}\nPrevious SQL: {x["prev_sql"]}\n\n'
                f'Current question: {x["cur_q"]}\nCorrect SQL: {x["cur_sql"]}')
        try: r = llms[i % 2].chat([{'role': 'system', 'content': sysmsg}, {'role': 'user', 'content': user}], max_tokens=800, think=False)
        except Exception: r = ''
        txt = re.sub(r'(?s)<think>.*?</think>', '', r or '')
        g = lambda lab: (re.search(rf'(?im)^\s*{lab}\s*:\s*(.+)$', txt) or [None, ''])[1].strip()
        prog = {lab: g(lab) for lab in ('INTENT', 'OPERATION', 'COREF', 'LINK', 'PROJECTION', 'SQL')}
        ok = all(prog[l] for l in ('INTENT', 'OPERATION', 'COREF', 'LINK', 'PROJECTION')) and norm(prog['SQL']).rstrip(';') == norm(x['cur_sql']).rstrip(';')
        return dict(key=x['key'], ok=ok, **{k.lower(): v for k, v in prog.items()})
    with open(f'{E}/programs.jsonl', 'a', encoding='utf-8') as f, ThreadPoolExecutor(max_workers=48) as ex:
        for n, y in enumerate(ex.map(one, enumerate(jobs))):
            f.write(json.dumps(y, ensure_ascii=False) + '\n'); f.flush()
            if n % 500 == 0: print(f'  {n}/{len(jobs)}', flush=True)
    print('完成', flush=True)


if __name__ == '__main__':
    {'collect': collect, 'derive': derive}[sys.argv[1]]()
