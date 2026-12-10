#!/usr/bin/env python3
"""增量编辑式候选族(用户提案 2):多样性体现在"怎么修改历史",而非"怎么重新生成"。

动机来自两个已量化的事实:
  * r=−0.941(第 29 节):候选越强,越在共识出错处失效;能在共识出错时答对的唯一已知机制是
    **改变推理模式**。池内八个候选有七个是"每轮从头重新生成",只有 NL-only 换了历史口径。
  * 池内四个检索候选彼此错误一致率 61.3%,是"同质抱团"的来源。

编辑式候选把生成过程本身换掉:**以上一轮最终 SQL 为基准做增量修改**,而不是重新推导。
三种策略,差异在"如何修改":

  edit_min     最小编辑:显式要求"改动尽可能少",只动当前问题真正要求变的部分
  edit_script  编辑脚本:先输出一段显式编辑操作(select=/where +=/where -=/where ~=/
               group_by=/having +=/order_by=/limit=),再给出应用后的完整 SQL
               (复用仓库既有 `component_edit` 词表 SYSTEM_V2/DEMOS_V2)
  edit_rebase  重基:先独立写出本轮 SQL,再与上一轮 SQL 对照,若差异超出问题所要求的范围
               就回退到上一轮的形式 —— 即"重新生成 + 与历史对齐"的复合策略

首轮三者都退化为普通结构化生成(无历史可编辑)。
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

HEAD = {
'edit_min': """This is a follow-up turn. The SQL you committed for the previous turn is given above.
Produce the current turn's SQL as a MINIMAL EDIT of it: keep every clause the current question does
not ask to change - the same tables, the same join path, the same column spellings and qualifiers,
the same filters - and change only what the question actually asks for. If the question truly starts
a new topic, say "SCRATCH" on its own line first and then write fresh SQL.
Output the SQL on one line starting with "SQL: ".""",

'edit_script': """This is a follow-up turn. The SQL you committed for the previous turn is given above.
First write EDITS: the edit operations that turn it into the current turn's SQL, one per line, using
EXACTLY this vocabulary:
  select = <expr list or * or COUNT(*)>
  where += <condition>      where -= <condition>      where ~= <old> -> <new>
  group_by = <columns or none>      having += <condition>
  order_by = <expr ASC|DESC or none>      limit = <n or none>
  from += <table ON <join condition>>      from -= <table>
(write "EDITS: SCRATCH" if the question starts an independent topic)
Then apply them and output the resulting complete SQL on one line starting with "SQL: ".
The EDITS and the SQL must agree.""",

'edit_rebase': """This is a follow-up turn. The SQL you committed for the previous turn is given above.
Work in two steps and show both:
  DRAFT: write the SQL for the current question independently, as if from scratch.
  CHECK: compare DRAFT with the previous turn's SQL. List every difference. For each one, say whether
         the CURRENT question actually asked for it. Any difference the question did not ask for is a
         drift - undo it and take the previous turn's form for that part.
Then output the reconciled SQL on one line starting with "SQL: ".""",
}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--strategy', required=True, choices=tuple(HEAD))
    ap.add_argument('--workers', type=int, default=5)
    ap.add_argument('--out', default='')
    ap.add_argument('--resume', action='store_true')
    ap.add_argument('--limit_dialogs', type=int, default=0)
    a = ap.parse_args()
    out = a.out or f'src/runs/e092_{a.strategy}'
    ref = {}
    for l in open('src/runs/e017_think_qwen/traces.jsonl', encoding='utf-8'):
        if l.strip():
            t = json.loads(l); ref[(str(t['dialog_id']), t['turn_id'])] = t
    by = defaultdict(dict)
    for (d, ti), t in ref.items(): by[d][ti] = t
    os.makedirs(out, exist_ok=True)

    base = dict(dataset='sparc', model='qwen3-8b', api_key='x', base_url='x', run_dir=out,
                prompt_mode='structured', history_mode='response', structured_demos=True,
                component_edit=(a.strategy == 'edit_script'), rolestate=False, skeleton=False,
                query_plan=False, multiplicity_rule=False, schema_mode='ddl',
                transition_k=0, transition_iso=False, transition_reasoning=False,
                transition_embed=False, transition_hybrid=False, transition_bm25=False,
                transition_derive=False, transition_skeleton=False, transition_turnaware=False,
                transition_prevq=False, proj_conv=False)
    pm = StructuredPrompter(SimpleNamespace(**base))
    llm = DashScopeClient(model='qwen3-8b', think=True, retries=8, backoff=8)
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
            # 历史只带最终 SQL(编辑式的基准就是它),不带 think
            inter = [{'utterance': h['q'], 'query': f'SQL: {h["sql"]}'} for h in hist] + \
                    [{'utterance': t['question']}]
            msgs = [dict(m) for m in pm.build(db, inter)]
            if hist and hist[-1]['sql']:
                head = (f'SQL committed for the previous turn:\n{hist[-1]["sql"]}\n\n'
                        f'{HEAD[a.strategy]}\n\n')
                msgs[-1]['content'] = head + msgs[-1]['content']
            try:
                resp = llm.chat(msgs, max_tokens=4000, think=True)
            except Exception as e:
                fails[0] += 1; resp = ''
                if fails[0] <= 5: print(f'  API失败: {type(e).__name__}: {str(e)[:150]}', flush=True)
            sql = snap(structured_postprocess(resp, VDB(db)), db) if resp else ''
            hist.append({'q': t['question'], 'sql': sql})
            recs.append({'dialog_id': t['dialog_id'], 'turn_id': ti, 'db_id': db,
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
                print(f'  {n}/1203  失败 {fails[0]}', flush=True)
                if fails[0] > 0.02 * max(n - len(keep), 1) and n - len(keep) > 100:
                    print('  !! 失败率 >2%,中止'); break
    print(f'DONE n={n}  失败 {fails[0]}', flush=True)


if __name__ == '__main__':
    main()
