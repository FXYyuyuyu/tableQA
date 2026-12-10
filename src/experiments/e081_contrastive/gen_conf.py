#!/usr/bin/env python3
"""用户三问之 3:选择在分簇时能否参考模型的置信度?

**先说清约束**:DashScope 的 OpenAI 兼容接口接受 `logprobs=True` 但返回 None(实测),
本地 vLLM 能回传 logprob 但 GPU 被占。所以现在唯一拿得到的置信度是**模型自报**。

此前测过的置信度代理全部零信息:think 长度(轮内 AUC 0.555)、犹豫词密度(**精确 0.500**)、
生成延时(0.441)、think 与投影一致(0.409)。但**从未测过让模型显式给一个数值自评**,
也从未把置信度当作**分簇/加权**的输入(此前只当排序特征)。本 run 补上:
e055 配置 + 每轮额外输出 CONFIDENCE(0-100)与 ALTERNATIVE(它认为次可能的读法)。
"""
import argparse, json, os, re, sys
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor
from types import SimpleNamespace

sys.path.insert(0, os.getcwd()); sys.path.insert(0, os.path.join(os.getcwd(), 'src'))
from mtsql.gen.structured import StructuredPrompter
from mtsql.gen.parser import structured_postprocess
from mtsql.llm.dashscope_client import DashScopeClient
from mtsql.schema.value_index import build_value_map, snap_literals

HEAD = """After the SQL, add exactly these two lines:
CONFIDENCE: <an integer 0-100 — how likely you think this SQL is exactly what the question asks for.
Be calibrated: use the full range. If the question is ambiguous about which columns to return, which
rows to include, or what "these/those" refers to, say so with a low number.>
AMBIGUITY: <in one short phrase, the single choice you were least sure about — or "none">
"""


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--workers', type=int, default=4)
    ap.add_argument('--variant', default='e055',
                    choices=('e055', 'nothink', 'nlonly', 'bge'),
                    help='给哪个池成员的配置加自报置信度。要做"置信度加权投票"必须池内多员都有'
                         '置信度,单员的自评只能用于它自己那一票。')
    ap.add_argument('--out', default='')
    ap.add_argument('--resume', action='store_true')
    ap.add_argument('--limit_dialogs', type=int, default=0)
    a = ap.parse_args()
    VAR = {'e055':   dict(transition_k=6),
           'nothink': dict(transition_k=0, think=False),
           'nlonly':  dict(transition_k=0, history_mode='nl_only'),
           'bge':     dict(transition_k=6, transition_embed=True)}[a.variant]
    THINK = VAR.pop('think', True)
    a.out = a.out or ('src/runs/e093_confidence' if a.variant == 'e055'
                      else f'src/runs/e094_conf_{a.variant}')
    ref = {}
    for l in open('src/runs/e017_think_qwen/traces.jsonl', encoding='utf-8'):
        if l.strip():
            t = json.loads(l); ref[(str(t['dialog_id']), t['turn_id'])] = t
    by = defaultdict(dict)
    for (d, ti), t in ref.items(): by[d][ti] = t
    os.makedirs(a.out, exist_ok=True)
    base = dict(dataset='sparc', model='qwen3-8b', api_key='x', base_url='x', run_dir=a.out,
                prompt_mode='structured', history_mode='response', structured_demos=True,
                component_edit=False, rolestate=False, skeleton=False, query_plan=False,
                multiplicity_rule=False, schema_mode='ddl', transition_k=6, transition_iso=False,
                transition_reasoning=False, transition_embed=False, transition_hybrid=False,
                transition_bm25=False, transition_derive=False, transition_skeleton=False,
                transition_turnaware=False, transition_prevq=False, proj_conv=False)
    base.update(VAR)
    pm = StructuredPrompter(SimpleNamespace(**base))
    llm = DashScopeClient(model='qwen3-8b', think=THINK, retries=8, backoff=8)
    _vm = {}

    def snap(sql, db):
        if db not in _vm:
            _vm[db] = build_value_map(os.path.join('data', 'sparc', 'database', db, db + '.sqlite'))
        try: return snap_literals(sql, _vm[db]) or sql
        except Exception: return sql

    fails = [0]
    VDB = lambda db: os.path.join('data', 'sparc', 'database-testsuite', db, db + '.sqlite')

    def run_dialog(d):
        recs = []; hist = []
        for ti in sorted(by[d]):
            t = by[d][ti]; db = t['db_id']
            inter = [{'utterance': h['q'], 'query': h['resp']} for h in hist] + \
                    [{'utterance': t['question']}]
            msgs = [dict(m) for m in pm.build(db, inter)]
            msgs[-1]['content'] = HEAD + '\n' + msgs[-1]['content']
            try:
                resp = llm.chat(msgs, max_tokens=4000, think=THINK)
            except Exception as e:
                fails[0] += 1; resp = ''
                if fails[0] <= 5: print(f'  API失败: {type(e).__name__}: {str(e)[:140]}', flush=True)
            sql = snap(structured_postprocess(resp, VDB(db)), db) if resp else ''
            body = re.sub(r'(?s)<think>.*?</think>', '', resp or '')
            mc = re.search(r'^\s*CONFIDENCE\s*:\s*(\d+)', body, re.M | re.I)
            ma = re.search(r'^\s*AMBIGUITY\s*:\s*(.+)$', body, re.M | re.I)
            hist.append({'q': t['question'], 'resp': resp})
            recs.append({'dialog_id': t['dialog_id'], 'turn_id': ti, 'db_id': db,
                         'question': t['question'], 'gold': t['gold'], 'pred_sql': sql,
                         'confidence': int(mc.group(1)) if mc else -1,
                         'ambiguity': (ma.group(1).strip()[:120] if ma else ''),
                         'response': resp})
        return recs

    dl = sorted(by, key=lambda x: int(x))
    if a.limit_dialogs: dl = dl[:a.limit_dialogs]
    tp = os.path.join(a.out, 'traces.jsonl')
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
    n = len(keep); nc = sum(1 for r in keep if r['confidence'] >= 0)
    with open(tp, 'w', encoding='utf-8') as f, ThreadPoolExecutor(max_workers=a.workers) as ex:
        for r in keep: f.write(json.dumps(r, ensure_ascii=False) + '\n')
        f.flush()
        for recs in ex.map(run_dialog, dl):
            for r in recs:
                f.write(json.dumps(r, ensure_ascii=False) + '\n')
                n += 1; nc += (r['confidence'] >= 0)
            f.flush()
            if n % 200 < len(recs):
                print(f'  {n}/1203  有置信度 {100*nc/max(n,1):.0f}%  失败 {fails[0]}', flush=True)
                if fails[0] > 0.02 * max(n - len(keep), 1) and n - len(keep) > 100:
                    print('  !! 失败率 >2%,中止'); break
    print(f'DONE n={n}  有置信度 {nc} ({100*nc/max(n,1):.1f}%)  失败 {fails[0]}', flush=True)


if __name__ == '__main__':
    main()
