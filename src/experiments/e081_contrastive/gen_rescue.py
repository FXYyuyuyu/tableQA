#!/usr/bin/env python3
"""提案 2 + 3:在低置信度场景**生成**新候选,而不是在 8 个里挑。

依据(`tie_arbiter.py` 的天花板表):
  完美**仲裁**(只在现有簇里挑对)的上限 —— 并列且都=2 仅 +0.17pp;低置信度并集 +3.24pp
  但这 313 轮里 **26.52% 池中根本没有正确答案** ⇒ 仲裁够不到,只有生成能碰
  生成的名义上限 = 313 轮全对 = +12.97pp

两种生成:
  counter  提案2 反事实第三解:并列时把两派 SQL 都给模型,要求"给出与这两种逻辑都不同的实现"
  selfcheck 提案3 低置信度自修正:把当前代表 SQL 给模型,要求核查表选择/过滤/排序/聚合并修正

两者都**只在触发轮生成**(counter 52 轮,selfcheck 313 轮),非触发轮完全不动。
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

COUNTER = """Two different SQL interpretations of the CURRENT question are tied in a vote — the model
is split between exactly these two readings:

  READING A: {a}
  READING B: {b}

Both may be wrong: a tie means the model only found two ways to read the question, and the right
reading may be neither. Produce a THIRD interpretation whose logic differs from BOTH — a different
choice of tables, of what one output row stands for, of which conditions apply, or of how the
question's phrasing maps onto the schema. Do not produce a cosmetic variant of A or B.
First write DIFFERENCE: one line on what your reading changes relative to A and to B.
Then output the SQL on one line starting with "SQL: "."""

SELFCHECK = """Here is a candidate SQL for the CURRENT question:

  {a}

Check it against the question and the schema, in this order, and say what you find:
  TABLES:  are these the right tables? is any table joined that the question does not need,
           or is a needed table missing?
  FILTERS: does every condition come from the question or the carried context? is any condition
           missing, or carried over from an earlier turn that no longer applies?
  OUTPUT:  are these exactly the columns the question asks for, in a sensible order? is it
           returning the whole row where named attributes were asked (or the reverse)?
  AGG/SORT: is the grouping, aggregation, ordering and any limit what the question implies?
Then output the SQL on one line starting with "SQL: " — the corrected query if you found a real
problem, or the SAME query unchanged if it was already right. Do not change it just to change it."""


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--mode', required=True, choices=('counter', 'selfcheck'))
    ap.add_argument('--workers', type=int, default=5)
    ap.add_argument('--resume', action='store_true')
    a = ap.parse_args()
    out = f'src/runs/e095_{a.mode}'
    os.makedirs(out, exist_ok=True)
    TR = json.load(open('src/experiments/e081_contrastive/_triggers.json'))
    keyset = TR['B 前两簇完全并列(任意规模)'] if a.mode == 'counter' else TR['★ 低置信度并集(C∪D∪E)']
    ctx = json.load(open('src/experiments/e081_contrastive/_rescue_ctx.json'))
    ref = {}
    for l in open('src/runs/e017_think_qwen/traces.jsonl', encoding='utf-8'):
        if l.strip():
            t = json.loads(l); ref[(str(t['dialog_id']), t['turn_id'])] = t
    R = [json.loads(l) for l in open('src/experiments/e081_contrastive/cache.jsonl', encoding='utf-8')]
    base = dict(dataset='sparc', model='qwen3-8b', api_key='x', base_url='x', run_dir=out,
                prompt_mode='structured', history_mode='response', structured_demos=True,
                component_edit=False, rolestate=False, skeleton=False, query_plan=False,
                multiplicity_rule=False, schema_mode='ddl', transition_k=6, transition_iso=False,
                transition_reasoning=False, transition_embed=False, transition_hybrid=False,
                transition_bm25=False, transition_derive=False, transition_skeleton=False,
                transition_turnaware=False, transition_prevq=False, proj_conv=False)
    pm = StructuredPrompter(SimpleNamespace(**base))
    llm = DashScopeClient(model='qwen3-8b', think=True, retries=8, backoff=8)
    _vm = {}
    def snap(sql, db):
        if db not in _vm:
            _vm[db] = build_value_map(os.path.join('data', 'sparc', 'database', db, db + '.sqlite'))
        try: return snap_literals(sql, _vm[db]) or sql
        except Exception: return sql
    VDB = lambda db: os.path.join('data', 'sparc', 'database-testsuite', db, db + '.sqlite')
    fails = [0]
    done = {}
    tp = os.path.join(out, 'traces.jsonl')
    if a.resume and os.path.exists(tp):
        for l in open(tp, encoding='utf-8'):
            if l.strip():
                t = json.loads(l)
                if t.get('pred_sql'): done[(str(t['dialog_id']), t['turn_id'])] = t
        print(f'  续跑:复用 {len(done)} 轮', flush=True)
    todo = [q for q in keyset
            if (str(R[q]['dialog_id']), R[q]['turn_id']) not in done]

    def one(q):
        r = R[q]; db = r['db_id']
        k = (str(r['dialog_id']), r['turn_id'])
        c = ctx[str(q)]
        # 历史:该对话此前各轮的问句 + 部署规则当轮选中的 SQL
        inter = [{'utterance': h[0], 'query': f'SQL: {h[1]}'} for h in c['hist']] + \
                [{'utterance': r['question']}]
        msgs = [dict(m) for m in pm.build(db, inter)]
        head = (COUNTER.format(a=c['a'], b=c['b']) if a.mode == 'counter'
                else SELFCHECK.format(a=c['a']))
        msgs[-1]['content'] = head + '\n\n' + msgs[-1]['content']
        try:
            resp = llm.chat(msgs, max_tokens=4000, think=True)
        except Exception as e:
            fails[0] += 1; resp = ''
            if fails[0] <= 5: print(f'  API失败: {type(e).__name__}: {str(e)[:140]}', flush=True)
        sql = snap(structured_postprocess(resp, VDB(db)), db) if resp else ''
        return {'dialog_id': r['dialog_id'], 'turn_id': r['turn_id'], 'db_id': db,
                'question': r['question'], 'gold': r['gold'], 'pred_sql': sql,
                'orig': c['a'], 'response': resp}

    n = len(done)
    with open(tp, 'w', encoding='utf-8') as f, ThreadPoolExecutor(max_workers=a.workers) as ex:
        for t in done.values(): f.write(json.dumps(t, ensure_ascii=False) + '\n')
        f.flush()
        for rec in ex.map(one, todo):
            f.write(json.dumps(rec, ensure_ascii=False) + '\n'); n += 1
            f.flush()
            if n % 50 == 0: print(f'  {n}/{len(keyset)}  失败 {fails[0]}', flush=True)
    print(f'DONE n={n}/{len(keyset)}  失败 {fails[0]}', flush=True)


if __name__ == '__main__':
    main()
