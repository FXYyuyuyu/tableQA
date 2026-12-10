#!/usr/bin/env python3
"""e260 首轮推理示范(Rose-SQL 轨迹 = 相似 train 问句 + 以 gold 为目标的推理轨迹;我们的对应 = 六行程式)。
对 train 全部 3030 个首轮(首轮检索池 _first_turn_index),让本基座模型(不开思考)在六行程式系统提示下、看到正确 SQL 后写出通向它的六行程式;
SQL 行须与 gold 规范化后一致,否则丢弃。输出 first_programs_<模型>.jsonl(键 = 规范化问句 || 规范化 SQL)。
用法:derive_first.py <模型服务名> [端口1,端口2]"""
import json, os, re, sys
from concurrent.futures import ThreadPoolExecutor
sys.path[:0] = [os.getcwd(), 'src']
from mtsql.common import bootstrap_paths; bootstrap_paths()
from mtsql.config import RunConfig
from mtsql.gen.prompt import make_prompter
from mtsql.llm.client import LLMClient
from mtsql.data.loader import load_dialogues

E = 'src/experiments/e260_first_prog'
MODEL = sys.argv[1] if len(sys.argv) > 1 else 'Qwen3-8B'
PORTS = [int(x) for x in (sys.argv[2] if len(sys.argv) > 2 else '8017,8018').split(',')]
OUT = f'{E}/first_programs_{MODEL}.jsonl'
norm = lambda s: ' '.join((s or '').lower().split()).rstrip(';').strip()
INSTR = ('\n\nNow you are shown a question together with its CORRECT SQL. Write the labelled lines exactly as a careful solver '
         'following the rules above would, so that they lead to this correct SQL (in particular, the PROJECTION line must lead to '
         'exactly the SELECT list of the correct SQL). The SQL line must be exactly the given correct SQL.')


def main():
    cfg = RunConfig.from_yaml('src/runs/e215d_e055fp_lessonfirst/config.yaml'); cfg.model = MODEL; pr = make_prompter(cfg)
    sysmsg = pr.build('flight_2', [{'utterance': 'x'}])[0]['content'] + INSTR
    llms = [LLMClient(MODEL, f'http://127.0.0.1:{p}/v1', 'DUMMY', think=False) for p in PORTS]
    D = load_dialogues('sparc', 'train')
    items = [(d['database_id'], d['interaction'][0]['utterance'], d['interaction'][0]['query']) for d in D]
    done = set()
    if os.path.exists(OUT): done = {json.loads(l)['key'] for l in open(OUT, encoding='utf-8')}
    jobs = [(i, x) for i, x in enumerate(items) if norm(x[1]) + ' || ' + norm(x[2]) not in done]
    print(f'待反推 {len(jobs)} / {len(items)}', flush=True)

    def one(ix):
        n, (i, (db, q, g)) = ix
        user = f'Database schema:\n{pr._pm.get_db_prompt(pr._args, db)}\n\nQuestion: {q}\nCorrect SQL: {g}'
        try: r = llms[n % len(llms)].chat([{'role': 'system', 'content': sysmsg}, {'role': 'user', 'content': user}], max_tokens=800, think=False)
        except Exception: r = ''
        txt = re.sub(r'(?s)<think>.*?</think>', '', r or '')
        gl = lambda lab: (re.search(rf'(?im)^\s*{lab}\s*:\s*(.+)$', txt) or [None, ''])[1].strip()
        prog = {lab.lower(): gl(lab) for lab in ('INTENT', 'OPERATION', 'COREF', 'LINK', 'PROJECTION', 'SQL')}
        ok = all(prog[l] for l in ('intent', 'link', 'projection')) and norm(prog['sql']).replace('"', "'") == norm(g).replace('"', "'")
        return dict(key=norm(q) + ' || ' + norm(g), db=db, ok=ok, **prog)
    with open(OUT, 'a', encoding='utf-8') as f, ThreadPoolExecutor(max_workers=48) as ex:
        for k, y in enumerate(ex.map(one, enumerate(jobs))):
            f.write(json.dumps(y, ensure_ascii=False) + '\n'); f.flush()
            if k % 500 == 0: print(f'  {k}/{len(jobs)}', flush=True)
    R = [json.loads(l) for l in open(OUT, encoding='utf-8')]
    print(f'完成:{sum(r["ok"] for r in R)} / {len(R)} 条 SQL 行与 gold 一致', flush=True)


if __name__ == '__main__':
    main()
