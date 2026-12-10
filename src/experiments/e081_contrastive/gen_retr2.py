#!/usr/bin/env python3
"""e098:结构感知跨桶检索(多路召回 + 融合排序)的生成。

离线验证已通过(`retr_v2.py`,τ=0.25 / m=3 / 剔除已饱和的 agg):
  零召回总降幅 **26.3%**;except 78.6→91.1(零召回降 58.3%)、orderlimit 88.4→90.9、
  nested 84.0→88.2、intersect 56.5→65.2、groupby 93.5→94.3
  精确率未降:触发轮词元重叠 **+0.323**(反升),结构 Jaccard −0.001;触发 216 轮(18.0%)

实现方式:**猴补 TransitionIndex.retrieve**,让 StructuredPrompter 走融合后的示例列表,
其余提示词结构与 e055 完全一致(单变量)。路 2 不触发时返回与原实现逐条相同的结果。
"""
import argparse, json, os, re, sys
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor
from types import SimpleNamespace

sys.path.insert(0, os.getcwd()); sys.path.insert(0, os.path.join(os.getcwd(), 'src'))
from mtsql.planning.transition import TransitionIndex, classify_op, _toks
from mtsql.gen.structured import StructuredPrompter
from mtsql.gen.parser import structured_postprocess
from mtsql.llm.dashscope_client import DashScopeClient
from mtsql.schema.value_index import build_value_map, snap_literals

CFG = json.load(open('src/experiments/e081_contrastive/_retr_v2_cfg.json'))
TAU, M, SKIP = CFG['tau'], CFG['m'], set(CFG['skip'])
def norm(s): return ' ' + re.sub(r'\s+', ' ', (s or '').lower()) + ' '
STRUCT = {
    'except':   (lambda s: 'except' in s or 'not in' in s,
                 r'\b(not|never|without|except|excluding|other than|no )\b'),
    'intersect': (lambda s: 'intersect' in s, r'\bboth\b|\band also\b|\bas well as\b'),
    'nested':   (lambda s: s.count('select') > 1,
                 r'\b(the most|the least|more than the|less than the|above average|below average|'
                 r'than any|compared to)\b'),
    'groupby':  (lambda s: bool(re.search(r'\bgroup by\b', s)),
                 r'\b(each|per |for every|respectively|by each|group)\b'),
    'orderlimit': (lambda s: bool(re.search(r'\border by\b', s)) and bool(re.search(r'\blimit\b', s)),
                   r'\b(the most|the least|the largest|the smallest|the highest|the lowest|maximum|'
                   r'minimum|oldest|youngest|longest|shortest|top)\b'),
    'agg':      (lambda s: bool(re.search(r'\b(count|sum|avg|min|max)\s*\(', s)),
                 r'\b(how many|number of|count of|average|total)\b'),
}
_STATS = {'fired': 0, 'total': 0}


def install(ti):
    """把 TransitionIndex.retrieve 换成多路召回 + 融合版本。"""
    ALL = [e for v in ti.buckets.values() for e in v]
    SIDX = {k: [e for e in ALL if f(norm(e['cur_sql']))] for k, (f, _) in STRUCT.items()}
    BFRAC = {op: {k: sum(1 for e in v if f(norm(e['cur_sql']))) / max(len(v), 1)
                  for k, (f, _) in STRUCT.items()} for op, v in ti.buckets.items()}
    orig = ti.retrieve

    def fused(cur_q, k=2, **kw):
        r1 = orig(cur_q, k, **kw) or []
        _STATS['total'] += 1
        ql = norm(cur_q); op = classify_op(cur_q)
        need = [c for c, (f, pat) in STRUCT.items()
                if c not in SKIP and re.search(pat, ql) and BFRAC.get(op, {}).get(c, 0.0) < TAU]
        if not need: return r1
        _STATS['fired'] += 1
        qt = _toks(cur_q); add = []; per = max(1, M // len(need))
        for c in need:
            add += sorted(SIDX[c], key=lambda e: -len(qt & _toks(e['cur_q'])))[:per]
        seen = set(); out = []
        for e in r1[:max(k - len(add), 1)] + add:
            kk = (e['prev_sql'], e['cur_q'], e['cur_sql'])
            if kk in seen: continue
            seen.add(kk); out.append(e)
        return out[:k]
    ti.retrieve = fused
    return ti


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--workers', type=int, default=5)
    ap.add_argument('--out', default='src/runs/e098_retr2')
    ap.add_argument('--variant', default='e055', choices=('e055', 'e054', 'e056', 'e057'))
    ap.add_argument('--resume', action='store_true')
    ap.add_argument('--limit_dialogs', type=int, default=0)
    a = ap.parse_args()
    VAR = {'e055': dict(transition_k=6), 'e054': dict(transition_k=4),
           'e056': dict(transition_k=8), 'e057': dict(transition_k=6, transition_embed=True)}[a.variant]
    out = a.out if a.variant == 'e055' else f'src/runs/e098_retr2_{a.variant}'
    os.makedirs(out, exist_ok=True)
    ref = {}
    for l in open('src/runs/e017_think_qwen/traces.jsonl', encoding='utf-8'):
        if l.strip():
            t = json.loads(l); ref[(str(t['dialog_id']), t['turn_id'])] = t
    by = defaultdict(dict)
    for (d, ti_), t in ref.items(): by[d][ti_] = t
    base = dict(dataset='sparc', model='qwen3-8b', api_key='x', base_url='x', run_dir=out,
                prompt_mode='structured', history_mode='response', structured_demos=True,
                component_edit=False, rolestate=False, skeleton=False, query_plan=False,
                multiplicity_rule=False, schema_mode='ddl', transition_k=6, transition_iso=False,
                transition_reasoning=False, transition_embed=False, transition_hybrid=False,
                transition_bm25=False, transition_derive=False, transition_skeleton=False,
                transition_turnaware=False, transition_prevq=False, proj_conv=False)
    base.update(VAR)
    pm = StructuredPrompter(SimpleNamespace(**base))
    install(pm._tindex)
    llm = DashScopeClient(model='qwen3-8b', think=True, retries=8, backoff=8)
    _vm = {}
    def snap(sql, db):
        if db not in _vm:
            _vm[db] = build_value_map(os.path.join('data', 'sparc', 'database', db, db + '.sqlite'))
        try: return snap_literals(sql, _vm[db]) or sql
        except Exception: return sql
    VDB = lambda db: os.path.join('data', 'sparc', 'database-testsuite', db, db + '.sqlite')
    fails = [0]

    def run_dialog(d):
        recs = []; hist = []
        for ti_ in sorted(by[d]):
            t = by[d][ti_]; db = t['db_id']
            inter = [{'utterance': h['q'], 'query': h['resp']} for h in hist] + \
                    [{'utterance': t['question']}]
            msgs = [dict(m) for m in pm.build(db, inter)]
            try:
                resp = llm.chat(msgs, max_tokens=4000, think=True)
            except Exception as e:
                fails[0] += 1; resp = ''
                if fails[0] <= 5: print(f'  API失败: {type(e).__name__}: {str(e)[:130]}', flush=True)
            sql = snap(structured_postprocess(resp, VDB(db)), db) if resp else ''
            hist.append({'q': t['question'], 'resp': resp})
            recs.append({'dialog_id': t['dialog_id'], 'turn_id': ti_, 'db_id': db,
                         'question': t['question'], 'gold': t['gold'], 'pred_sql': sql,
                         'response': resp})
        return recs

    dl = sorted(by, key=lambda x: int(x))
    if a.limit_dialogs: dl = dl[:a.limit_dialogs]
    tp = os.path.join(out, 'traces.jsonl')
    keep = []
    if a.resume and os.path.exists(tp):
        done = defaultdict(list)
        for l in open(tp, encoding='utf-8'):
            if l.strip():
                r = json.loads(l); done[str(r['dialog_id'])].append(r)
        ok = {d for d, rs in done.items() if len(rs) == len(by[d]) and all(r['pred_sql'] for r in rs)}
        keep = [r for d in sorted(ok, key=int) for r in sorted(done[d], key=lambda x: x['turn_id'])]
        dl = [d for d in dl if d not in ok]
        print(f'  续跑:复用 {len(ok)} 段 / {len(keep)} 轮,待生成 {len(dl)} 段', flush=True)
    n = len(keep)
    with open(tp, 'w', encoding='utf-8') as f, ThreadPoolExecutor(max_workers=a.workers) as ex:
        for r in keep: f.write(json.dumps(r, ensure_ascii=False) + '\n')
        f.flush()
        for recs in ex.map(run_dialog, dl):
            for r in recs:
                f.write(json.dumps(r, ensure_ascii=False) + '\n'); n += 1
            f.flush()
            if n % 200 < len(recs):
                print(f'  {n}/1203  路2触发 {_STATS["fired"]}/{_STATS["total"]}  '
                      f'失败 {fails[0]}', flush=True)
                if fails[0] > 0.02 * max(n - len(keep), 1) and n - len(keep) > 100:
                    print('  !! 失败率 >2%,中止'); break
    print(f'DONE n={n}  路2触发 {_STATS["fired"]}/{_STATS["total"]}  失败 {fails[0]}', flush=True)


if __name__ == '__main__':
    main()
