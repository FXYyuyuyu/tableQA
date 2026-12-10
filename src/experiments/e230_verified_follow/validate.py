#!/usr/bin/env python3
"""e230 追问经验的自验证(用户:让模型自己反思怎样能引导追问做对;经验须真的起作用)。
经验 = e226 追问专用反思(关系 / 线索 / 规则),只用来自 train 全量运行(e212,带完整历史)的 944 条。
  check    :不注入经验重生成若干追问轮,核对能否逐字复现 e212 原输出(决定能否直接用原输出作"不注入"对照)
  selftest :每条规则单独注入其来源失败轮(同一历史)重生成 → 是否做对
  revise   :自测未做对的,把"注入规则后仍错的 SQL + 正确 SQL + 原规则"交给模型改写规则,再测一次
  transfer :对能修好自身的规则,找部署时会检索到它的他库 train 追问轮(e226 打分 top-3 含它),抽 4 轮单独注入 → 改对 / 改错
输出 out/*.jsonl(可续跑)。用法:python validate.py <mode>"""
import json, os, re, sys, random, threading
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor
sys.path[:0] = [os.getcwd(), 'src', 'src/experiments/e193_baserate', 'src/experiments/e149_oracle_anatomy']
from mtsql.common import bootstrap_paths, db_path; bootstrap_paths()
from mtsql.config import RunConfig
from mtsql.gen.prompt import make_prompter
from mtsql.gen.parser import structured_postprocess
from mtsql.llm.client import LLMClient
from mtsql.pipeline.runner import _generate
import mtsql.planning.transition as TR
import mtsql.gen.structured as S
import nodistinct as N
from transform_probe import canon

E = 'src/experiments/e230_verified_follow'; os.makedirs(f'{E}/out', exist_ok=True)
BANK = 'src/experiments/e226_follow_reflect/bank_final.jsonl'
cfg = RunConfig.from_yaml('src/runs/e212_e055fp_full_a/config.yaml'); PR = make_prompter(cfg)
LLMS = [LLMClient(cfg.model, f'http://localhost:{p}/v1', cfg.api_key, think=getattr(cfg, 'think', False)) for p in (8017, 8018)]
T = {}
for p in ('a', 'b'):
    for l in open(f'src/runs/e212_e055fp_full_{p}/traces.jsonl', encoding='utf-8'):
        t = json.loads(l); T[(f'full{p}{t["dialog_id"]}', int(t['turn_id']))] = t
HEAD = 'Lessons about follow-up questions from other conversations (how a follow-up should reuse or change the previous query):\n'
_GC = {}; _L = threading.Lock()


def block(x, rule=None):
    return (HEAD + f'- After "{x["prev_q"][-1]}", the follow-up "{x["q"]}" ({x.get("relation", "").rstrip(".")}; cue: {x.get("cue", "")}).\n'
            f'  Rule: {rule or x["rule"]}\n\n')


def gen(key, extra, i=0):
    """在 e212 的历史上重生成 key 轮;extra = 注入在问句前的经验块('' = 不注入)。返回 (SQL, 回复)。"""
    t = T[key]; db = t['db_id']
    inter = [{'utterance': T[(key[0], j)]['question'], 'query': T[(key[0], j)]['response']} for j in range(key[1])]
    inter.append({'utterance': t['question']})
    if extra: inter[-1]['_intent_lesson'] = extra
    TR._TLS.exclude_db = db if getattr(cfg, 'retrieval_exclude_same_db', False) else None
    msgs = PR.build(db, inter)
    resp = _generate(LLMS[i % 2], msgs, cfg.max_tokens)
    sql = structured_postprocess(resp, db_path(cfg.dataset, db, testsuite=True))
    if cfg.value_snap:
        from mtsql.schema.value_index import build_value_map, snap_literals
        sql = snap_literals(sql, build_value_map(db_path(cfg.dataset, db)))
    return sql, resp


def correct(sql, key):
    t = T[key]; db = t['db_id']
    with _L:
        if key not in _GC: _GC[key] = N.job((t['gold'], db))[1]
    g = _GC[key]; p = N.job((sql or '', db))[1]
    return p is not None and g is not None and canon(p) == canon(g)


def lessons():
    out = []
    for l in open(BANK, encoding='utf-8'):
        x = json.loads(l)
        if x['rule'] and not x['noise'].lower().startswith('yes') and x['ctx_ast'] == 'ctx' and (x['key'][0], int(x['key'][1])) in T:
            out.append(x)
    return out


def done_keys(fn):
    return {json.loads(l)['id'] for l in open(fn, encoding='utf-8')} if os.path.exists(fn) else set()


def run(fn, jobs, f):
    done = done_keys(fn); jobs = [j for j in jobs if j[0] not in done]
    print(f'{fn}:待做 {len(jobs)}', flush=True)
    with open(fn, 'a', encoding='utf-8') as fo, ThreadPoolExecutor(max_workers=48) as ex:
        for n, r in enumerate(ex.map(lambda ij: f(*ij), enumerate(jobs))):
            fo.write(json.dumps(r, ensure_ascii=False) + '\n'); fo.flush()
            if n % 100 == 0: print(f'  {n}/{len(jobs)}', flush=True)


def main():
    mode = sys.argv[1]
    L = lessons(); LK = {f'{x["key"][0]}|{x["key"][1]}': x for x in L}
    if mode == 'check':
        rng = random.Random(0); ks = rng.sample([k for k in T if k[1] > 0], 24)
        def f(i, job):
            k = job[1]; sql, _ = gen(k, '', i); return dict(id=job[0], same=sql == (T[k]['pred_sql'] or ''))
        run(f'{E}/out/check.jsonl', [(f'{k[0]}|{k[1]}', k) for k in ks], f)
        R = [json.loads(l) for l in open(f'{E}/out/check.jsonl')]; print('逐字复现', sum(r['same'] for r in R), '/', len(R))
    elif mode == 'selftest':
        def f(i, job):
            x = LK[job[0]]; k = (x['key'][0], int(x['key'][1])); sql, _ = gen(k, block(x), i)
            return dict(id=job[0], sql=sql, ok=correct(sql, k))
        run(f'{E}/out/selftest.jsonl', [(i, None) for i in LK], f)
    elif mode == 'revise':
        ST = {json.loads(l)['id']: json.loads(l) for l in open(f'{E}/out/selftest.jsonl')}
        SYS = ('A rule was written to help a text-to-SQL system answer a follow-up question in a multi-turn conversation correctly. '
               'With the rule shown, the system still wrote a wrong query. Rewrite the rule so that it would lead the system to the correct query on '
               'this and similar follow-ups in other databases. Keep the form "When the previous query ... and the follow-up says ..., ...", '
               'do not mention table, column or value names of this database, and focus on what to keep from and what to change in the previous query. '
               'Output one line: RULE: <the improved rule>')
        def f(i, job):
            x = LK[job[0]]; k = (x['key'][0], int(x['key'][1]))
            ctx = '\n'.join(f'Q{j + 1}: {T[(k[0], j)]["question"]}\nCorrect SQL: {T[(k[0], j)]["gold"]}' for j in range(k[1]))
            user = (f'Database schema:\n{PR._pm.get_db_prompt(PR._args, x["db"])}\n\nConversation so far:\n{ctx}\n\nFollow-up: {x["q"]}\n\n'
                    f'Rule shown: {x["rule"]}\n\nQuery written with the rule (wrong): {ST[job[0]]["sql"]}\n\nCorrect SQL: {x["gold"]}')
            try: r = LLMS[i % 2].chat([{'role': 'system', 'content': SYS}, {'role': 'user', 'content': user}], max_tokens=4000, think=True)
            except Exception: r = ''
            m = re.search(r'(?im)^\s*RULE\s*:\s*(.+)$', re.sub(r'(?s)^.*</think>', '', r or ''))
            rule = m.group(1).strip() if m else ''
            if not rule: return dict(id=job[0], rule='', ok=False)
            sql, _ = gen(k, block(x, rule), i)
            return dict(id=job[0], rule=rule, sql=sql, ok=correct(sql, k))
        run(f'{E}/out/revise.jsonl', [(i, None) for i, r in ST.items() if not r['ok']], f)
    elif mode == 'transfer':
        ST = {json.loads(l)['id']: json.loads(l) for l in open(f'{E}/out/selftest.jsonl')}
        RV = {json.loads(l)['id']: json.loads(l) for l in open(f'{E}/out/revise.jsonl')} if os.path.exists(f'{E}/out/revise.jsonl') else {}
        good = {i: (None if ST[i]['ok'] else RV[i]['rule']) for i in ST if ST[i]['ok'] or (i in RV and RV[i]['ok'])}
        print(f'自测修好 {sum(ST[i]["ok"] for i in ST)} / 修订后修好 {sum(1 for i in RV if RV[i]["ok"])} / 共 {len(good)} 条进入迁移检验', flush=True)
        # e226 打分:每个 e212 追问轮的 top-3(他库,全部 944 条经验参与排序,与部署一致)
        S._ctx_lesson_block(BANK, '', '', '', '', 1)
        pool = [x for x in S._CB[BANK] if f'{x["key"][0]}|{x["key"][1]}' in LK]
        tok = lambda s: set(re.findall(r'[a-z0-9]+', (s or '').lower())); jac = lambda a, b: len(a & b) / max(len(a | b), 1)
        retr = defaultdict(list)
        for k, t in T.items():
            if k[1] == 0: continue
            pq = T[(k[0], k[1] - 1)]['question']; key, qt, sh = tok(pq + ' ' + t['question']), tok(t['question']), S._shape(T[(k[0], k[1] - 1)]['pred_sql'])
            def score(x):
                s = jac(key, x['_t']) + 0.5 * jac(qt, x['_c'])
                if sh and x['_s']: s += 0.3 * sum(a == b for a, b in zip(sh, x['_s'])) / len(sh)
                return s
            top = sorted((x for x in pool if x['db'] != t['db_id']), key=lambda x: -score(x))[:3]
            for x in top: retr[f'{x["key"][0]}|{x["key"][1]}'].append(k)
        rng = random.Random(0); jobs = []
        for i in good:
            for u in rng.sample(retr.get(i, []), min(4, len(retr.get(i, [])))): jobs.append((f'{i}@{u[0]}|{u[1]}', (i, u)))
        print(f'迁移检验 {len(jobs)} 次', flush=True)
        def f(n, job):
            i, u = job[1]; x = LK[i]; sql, _ = gen(u, block(x, good[i]), n)
            base = correct(T[u]['pred_sql'] or '', u)
            return dict(id=job[0], lesson=i, base=base, ok=correct(sql, u), changed=sql != (T[u]['pred_sql'] or ''))
        run(f'{E}/out/transfer.jsonl', jobs, f)


if __name__ == '__main__':
    main()
