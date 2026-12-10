#!/usr/bin/env python3
"""e330 步骤 1:train gold 可信度标签(SParC / CoSQL 同一流程)。
参照答案 = 现有 train 全量单链运行(e055fp;SParC 镜像 420 段用 e247t5 槽 0)。
gold 与参照在原库执行一致 ⇒ 支持;gold 规范化后仍不可执行 ⇒ 不可执行;参照不可执行 ⇒ 无反证;
其余(不一致)⇒ 8B 盲判(e328 judge 提示,不告知哪条是 gold),两种顺序各判一次。
输出 trust_<ds>.json:[(对话序号, 轮, 问句, gold, 参照, 标签, 判决1, 判决2)]"""
import json, os, re, sys, random, sqlite3
from concurrent.futures import ProcessPoolExecutor, ThreadPoolExecutor
REPO = '/data/fxy/workspace/text2sql-multiturn-GPT'; os.chdir(REPO); sys.path[:0] = ['src', 'src/experiments/e328_im_audit']
from mtsql.data.loader import load_dialogues
RUNS = {'sparc': ['e212_e055fp_full_a', 'e212_e055fp_full_b', 'e247t5_e216_e055fp_firstA'], 'cosql': ['e319t_e055fp_a', 'e319t_e055fp_b']}
OUT = 'src/experiments/e330_clean_resources'


def norm(s): return re.sub(r'([!<>])\s+=', r'\1=', s or '')


def run1(a):
    ds, db, sql = a
    try:
        con = sqlite3.connect(f'file:data/{ds}/database/{db}/{db}.sqlite?mode=ro', uri=True); con.text_factory = lambda b: b.decode(errors='replace')
        n = [0]
        def h():
            n[0] += 1; return 1 if n[0] > 2000 else 0
        con.set_progress_handler(h, 10000)
        rows = con.execute(sql).fetchall(); con.close()
        return a, (tuple(sorted(tuple(sorted(map(repr, r))) for r in rows)), f'{len(rows)} 行 ' + str(rows[:4])[:300])
    except Exception as e: return a, None


def judge_one(llm, ctx, q, A, flip):
    import judge as J
    if flip: A = A[::-1]
    body = f'Earlier turns:\n{ctx}\n\nCurrent question: {q}\n\n' + '\n\n'.join(f'Query {i + 1}: {s}\nReturns: {r}' for i, (_, s, r) in enumerate(A))
    r = llm.chat([{'role': 'system', 'content': J.SYS}, {'role': 'user', 'content': body}], max_tokens=3000, think=True) or ''
    r = re.sub(r'(?s)<think>.*?</think>', '', r); v = {}
    for i, (nm, _, _) in enumerate(A):
        m = re.search(rf'(?i)QUERY {i + 1}\s*:\s*(FAITHFUL|WRONG)', r); v[nm] = m.group(1).upper() if m else '?'
    return v


if __name__ == '__main__':
    from mtsql.llm.client import LLMClient
    LL = [LLMClient(model='Qwen3-8B', base_url=f'http://localhost:{p}/v1', api_key='x') for p in (8017, 8018)]
    for ds in sys.argv[1:]:
        Dl = load_dialogues(ds, 'train'); ref = {}
        for rn in RUNS[ds]:
            for l in open(f'src/runs/{rn}/traces.jsonl'):
                t = json.loads(l)
                ref.setdefault((t['db_id'], ' '.join(t['question'].split()), ' '.join(norm(t['gold']).lower().split())), t['pred_sql'] or '')
        rows = [(i, j, d['database_id'], d['interaction'][j]['utterance'], norm(d['interaction'][j]['query']), ref.get((d['database_id'], ' '.join(d['interaction'][j]['utterance'].split()), ' '.join(norm(d['interaction'][j]['query']).lower().split()))))
                for i, d in enumerate(Dl) for j in range(len(d['interaction']))]
        jobs = sorted({(ds, db, s) for i, j, db, q, g, r in rows for s in (g, r) if s})
        with ProcessPoolExecutor(16) as ex: EX = dict(ex.map(run1, jobs, chunksize=32))
        out, todo = [], []
        for i, j, db, q, g, r in rows:
            eg, er = EX.get((ds, db, g)), (EX.get((ds, db, r)) if r else None)
            lab = '不可执行' if eg is None else ('无参照' if r is None else ('参照不可执行' if er is None else ('支持' if eg[0] == er[0] else '待判')))
            out.append(dict(i=i, j=j, db=db, q=q, gold=g, ref=r, lab=lab, v1=None, v2=None))
            if lab == '待判':
                ctx = '\n'.join(f'Q{k + 1}: {Dl[i]["interaction"][k]["utterance"]}\n  SQL: {norm(Dl[i]["interaction"][k]["query"])}' for k in range(j)) or '(none)'
                A = [('gold', g, eg[1]), ('ref', r, er[1])]; random.Random(len(out)).shuffle(A); todo.append((len(out) - 1, ctx, q, A))
        print(ds, '标签:', {k: sum(o['lab'] == k for o in out) for k in ('支持', '待判', '不可执行', '参照不可执行', '无参照')}, flush=True)
        def go(a):
            k, (n, ctx, q, A) = a; llm = LL[k % 2]
            v1 = judge_one(llm, ctx, q, A, False); v2 = judge_one(llm, ctx, q, A, True)
            return n, v1, v2
        with ThreadPoolExecutor(48) as ex:
            for c, (n, v1, v2) in enumerate(ex.map(go, enumerate(todo))):
                out[n]['v1'], out[n]['v2'] = v1, v2
                if c % 500 == 0: print(ds, '判', c, '/', len(todo), flush=True)
        json.dump(out, open(f'{OUT}/trust_{ds}.json', 'w'), ensure_ascii=False)
        from collections import Counter
        c = Counter((o['v1']['gold'], o['v2']['gold']) for o in out if o['v1'])
        print(ds, 'gold 判决(序1, 序2):', dict(c), flush=True)
