#!/usr/bin/env python3
"""e106 阶段 B/C:票数不可信时让 27B 判案(因果模拟,逐段对话按轮顺序进行)。

触发(与 trigger_screen.py 相同,事先固定):T1 胜团 ≤ 池规模/2;T2 前两簇同票;T3 胜团代表违反保留的结构契合规则
(训练集 gold 校准后只保留了"列举问句 → 不是单个聚合值")。未触发的轮照常数票。

J1 团间仲裁:胜团与次团代表,展开推理;两种顺序都问,两序一致才改判,否则保留数票。
J3 带证据重生成再投票:按锚点路线(r1)的提示,附上胜团与次团的 SQL 及原库执行结果(标明"未经核实"),
   重新生成一次;新 SQL 在原库上执行后作为额外 1 票加入,重新数票(平局时池内成员优先)。

判官与重生成都只看:对话历史(前几轮**被接受**的 SQL)、当前问题、库结构、候选 SQL 及**原库**执行结果。
不看 gold,不用 test-suite 库;test-suite 只在打分时用于判定重生成出的新 SQL 是否正确。
"""
import argparse, json, os, re, sys
import numpy as np
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(os.path.dirname(HERE), 'e105_vote_refine'))
from common import (NT, DB, QUES, GOLD, SQL, TS, OLD8B, OLD, ROOT, ORIG, DLG, TURN, pick, rep, ok_of, compare,
                    im_of, run_sql, rsig)
from mtsql.llm.client import LLMClient
from mtsql.gen.parser import structured_postprocess
from mtsql.config import RunConfig
from mtsql.gen.structured import StructuredPrompter
from t2sql.genutil import ex_correct

MODEL = '/data/vllm/models/Qwen3.8-27B-AWQ'
BASE_URL = 'http://localhost:8002/v1'
POOLS = {'旧池 6·锚 r8b(基准)': OLD8B, '旧池 6': OLD}
BASE = '旧池 6·锚 r8b(基准)'
P_STAR = {'旧池 6·锚 r8b(基准)': 0.556, '旧池 6': 0.604}      # 阶段 A 算出的团间仲裁盈亏线

_LIST = re.compile(r'\b(list|what are|which are|show me all|find all|names of|all the)\b')
_AGGQ = re.compile(r'\b(how many|number of|count of|total number|average|mean|total|sum of|the most|the least|'
                   r'the largest|the smallest|the highest|the lowest|maximum|minimum|oldest|youngest|longest|'
                   r'shortest|top|best|worst)\b')
_AGG = re.compile(r'\b(count|sum|avg|min|max)\s*\(', re.I)

TABLES = {d['db_id']: d for d in json.load(open(os.path.join(ROOT, 'data', 'sparc', 'tables.json'), encoding='utf-8'))}


def compact_schema(db):
    d = TABLES[db]
    cols = defaultdict(list)
    for ti, cn in d['column_names_original']:
        if ti >= 0:
            cols[ti].append(cn)
    return '\n'.join(f'{t}({", ".join(cols[i])})' for i, t in enumerate(d['table_names_original']))


def head(sql, db, k=5, cell=40):
    r = run_sql(ORIG(db), sql)
    if r is None:
        return '(execution error)'
    cols, rows = r
    if not rows:
        return 'columns: ' + ', '.join(cols) + '\n(empty result)'
    body = '\n'.join(' | '.join(str(v)[:cell] for v in row) for row in rows[:k])
    return ' | '.join(cols) + '\n' + body + (f'\n... ({len(rows)} rows total)' if len(rows) > k else f'\n({len(rows)} rows)')


def fired(runs, t, k, best, g):
    if not g:
        return None
    order = sorted(g, key=lambda s: (len(g[s]), -min(g[s])), reverse=True)
    top2 = order[1] if len(order) > 1 else None
    T1 = len(g[best]) <= len(runs) / 2
    T2 = top2 is not None and len(g[best]) == len(g[top2])
    q = ' ' + (QUES[t] or '').lower() + ' '
    T3 = False
    if _LIST.search(q) and not _AGGQ.search(q):
        r = run_sql(ORIG(DB[t]), SQL[runs[k]][t])
        T3 = r is None or bool(_AGG.search(SQL[runs[k]][t] or '') and len(r[1]) == 1 and len(r[0]) == 1)
    return dict(T1=T1, T2=T2, T3=T3, top2=top2) if (T1 or T2 or T3) else None


J1_SYS = ("You judge which of two candidate SQL queries correctly answers the CURRENT question of a multi-turn "
          "conversation over a database. Both queries execute; their results on the database are shown as evidence. "
          "Use the question, the dialogue so far (with the SQL accepted for earlier turns) and the execution results. "
          "Check whether the result contains exactly what the question asks for (right columns, right granularity, "
          "a count vs a list, one row vs many) and whether it keeps or drops the earlier turns' constraints as the "
          "question requires. Do not prefer a query for being shorter, longer, or listed first. "
          "Answer with exactly one letter: A or B.")


def j1_messages(t, hist, a, b):
    h = '\n'.join(f'Q{i+1}: {q}\nSQL{i+1}: {s}' for i, (q, s) in enumerate(hist))
    user = (f'Database schema:\n{compact_schema(DB[t])}\n\n'
            + (f'Dialogue so far:\n{h}\n\n' if hist else '')
            + f'CURRENT question: {QUES[t]}\n\n'
            f'Candidate A:\n{a}\nResult of A:\n{head(a, DB[t])}\n\n'
            f'Candidate B:\n{b}\nResult of B:\n{head(b, DB[t])}\n\n'
            'Which query correctly answers the CURRENT question? Answer A or B.')
    return [{'role': 'system', 'content': J1_SYS}, {'role': 'user', 'content': user}]


def verdict(txt):
    t = re.sub(r'(?s)<think>.*?</think>', ' ', txt or '')
    m = re.findall(r'\b([AB])\b', t.upper())
    return m[-1] if m else ''


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--mode', choices=['J1', 'J3'], required=True)
    ap.add_argument('--workers', type=int, default=16)
    a = ap.parse_args()
    llm = LLMClient(model=MODEL, base_url=BASE_URL, api_key='x', think=True)
    cfg = RunConfig.from_yaml(os.path.join(ROOT, 'src/configs/r1_labelled_lexical_27b.yaml'), run_name='e106_j3_prompter')
    os.makedirs(cfg.run_dir, exist_ok=True)
    prompter = StructuredPrompter(cfg) if a.mode == 'J3' else None
    dialogs = defaultdict(list)
    for t in range(NT):
        dialogs[int(DLG[t])].append(t)
    for d in dialogs:
        dialogs[d].sort(key=lambda t: TURN[t])

    OUT, SUMMARY = {}, {}
    for pname, runs in POOLS.items():
        choice_ok = np.zeros(NT, bool)
        logs = []

        def run_dialog(turns):
            hist, recs = [], []
            for t in turns:
                k, best, g = pick(runs, t)
                ok, sql = bool(TS[runs[k]][t]), SQL[runs[k]][t]
                f = fired(runs, t, k, best, g)
                rec = dict(t=t, fired=bool(f), vote_ok=ok)
                if f and a.mode == 'J1' and f['top2'] is not None:
                    kb = rep(runs, t, g[f['top2']])
                    sa, sb = SQL[runs[k]][t], SQL[runs[kb]][t]
                    try:
                        o1 = verdict(llm.chat(j1_messages(t, hist, sa, sb), max_tokens=3000))
                        o2 = verdict(llm.chat(j1_messages(t, hist, sb, sa), max_tokens=3000))
                    except Exception as e:
                        o1 = o2 = ''; rec['err'] = str(e)[:120]
                    switch = (o1 == 'B' and o2 == 'A')
                    rec.update(o1=o1, o2=o2, consistent=(o1 == 'A' and o2 == 'B') or switch, switch=switch,
                               a_ok=ok, b_ok=bool(TS[runs[kb]][t]))
                    if switch:
                        ok, sql = bool(TS[runs[kb]][t]), sb
                elif f and a.mode == 'J3':
                    order = sorted(g, key=lambda s: (len(g[s]), -min(g[s])), reverse=True)[:2]
                    evid = '\n\n'.join(f'Candidate {i+1} (proposed by {len(g[s])} of {len(runs)} solvers):\n'
                                       f'{SQL[runs[rep(runs, t, g[s])]][t]}\nResult:\n{head(SQL[runs[rep(runs, t, g[s])]][t], DB[t])}'
                                       for i, s in enumerate(order))
                    inter = [{'utterance': q, 'query': f'SQL: {s}'} for q, s in hist] + [{'utterance': QUES[t]}]
                    msgs = prompter.build(DB[t], inter)
                    msgs[-1] = {'role': 'user', 'content': msgs[-1]['content'] +
                                '\n\nCandidate queries from other solvers are shown below with their execution results. '
                                'They are UNVERIFIED and may be wrong; use them only as evidence. '
                                'Write the query that correctly answers the question.\n\n' + evid}
                    try:
                        resp = llm.chat(msgs, max_tokens=4000)
                    except Exception as e:
                        resp = ''; rec['err'] = str(e)[:120]
                    new = structured_postprocess(resp, ORIG(DB[t])) if resp else ''
                    nsig = rsig(run_sql(ORIG(DB[t]), new)) if new else None
                    g2 = {s: list(m) for s, m in g.items()}
                    if nsig is not None:
                        g2.setdefault(nsig, []).append(len(runs))          # 新票位置排在池成员之后
                    b2 = max(g2, key=lambda s: (len(g2[s]), -min(g2[s])))
                    pool_mem = [i for i in g2[b2] if i < len(runs)]
                    if pool_mem:
                        kk = rep(runs, t, pool_mem); ok, sql = bool(TS[runs[kk]][t]), SQL[runs[kk]][t]
                    else:
                        ok, sql = (bool(ex_correct(new, GOLD[t], DB[t])) if new else False), new
                    rec.update(new_sql=new, new_joins=bool(nsig is not None and nsig in g),
                               new_ok=bool(ex_correct(new, GOLD[t], DB[t])) if new else False, switched=b2 != best)
                rec['final_ok'] = ok
                recs.append(rec)
                hist.append((QUES[t], sql))
            return recs

        with ThreadPoolExecutor(max_workers=a.workers) as ex:
            for recs in ex.map(run_dialog, [dialogs[d] for d in sorted(dialogs)]):
                for r in recs:
                    choice_ok[r['t']] = r['final_ok']
                    if r['fired']:
                        logs.append(r)
        base = ok_of(runs)
        c = compare(choice_ok, base)
        fl = [r for r in logs]
        print(f'\n{"="*100}\n【{a.mode} · {pname}】触发 {len(fl)} 轮 | 数票 {100*base.mean():.2f} → {100*choice_ok.mean():.2f} '
              f'(IM {im_of(base):.2f} → {im_of(choice_ok):.2f}) | Δ {c["delta"]:+.2f} 赢/输 {c["win"]}/{c["loss"]} '
              f'改判精度 {c["prec"]:.0f}% [{c["lo"]:+.2f},{c["hi"]:+.2f}] P {c["p"]:.0f}%')
        s = dict(fired=len(fl), qm=100 * float(choice_ok.mean()), im=im_of(choice_ok), base_im=im_of(base), **c)
        if a.mode == 'J1':
            arb = [r for r in fl if 'o1' in r]
            cons = [r for r in arb if r['consistent']]
            dec = [r for r in cons if r['a_ok'] != r['b_ok']]
            acc = np.mean([(r['switch'] and r['b_ok']) or (not r['switch'] and r['a_ok']) for r in dec]) if dec else float('nan')
            allpairs = [r for r in arb if r['a_ok'] != r['b_ok']]
            print(f'  仲裁 {len(arb)} 轮 | 两序一致 {len(cons)}({100*len(cons)/max(len(arb),1):.0f}%)| 改判 {sum(r["switch"] for r in arb)} '
                  f'| 一对一错配对 {len(allpairs)} 中两序一致 {len(dec)},判准 {100*acc:.1f}%(盈亏线 {100*P_STAR[pname]:.1f}%)')
            s.update(arbitrated=len(arb), consistent=len(cons), decisive=len(dec), pair_acc=float(acc))
            gate_b = c['prec'] >= 100 * P_STAR[pname] + 5 and (c['win'] - c['loss']) >= 3
        else:
            gen = [r for r in fl if 'new_sql' in r]
            print(f'  重生成 {len(gen)} 轮 | 新 SQL 本身正确 {sum(r["new_ok"] for r in gen)}(数票原本对 {sum(r["vote_ok"] for r in gen)})'
                  f' | 新票并入已有簇 {sum(r["new_joins"] for r in gen)} | 改变胜出簇 {sum(r["switched"] for r in gen)}')
            s.update(regenerated=len(gen), new_ok=int(sum(r['new_ok'] for r in gen)),
                     vote_ok=int(sum(r['vote_ok'] for r in gen)))
            gate_b = (c['win'] - c['loss']) >= 3
        s['gate_B'] = bool(gate_b)
        print(f'  止损门 B:{"过" if gate_b else "未过"}')
        SUMMARY[pname] = s
        OUT[pname] = logs

    b, o = SUMMARY[BASE], SUMMARY['旧池 6']
    g1 = b['delta'] >= 0.5 and b['p'] >= 90
    g3 = b['prec'] > 50
    g4 = o['delta'] >= 0
    g5 = b['im'] >= b['base_im']
    verdict_ = 'PASS' if (b['gate_B'] and g1 and g3 and g4 and g5) else 'FAIL'
    print(f'\n【预注册门 · {a.mode}】门B {"✓" if b["gate_B"] else "✗"} | G1 {"✓" if g1 else "✗"} | G3 {"✓" if g3 else "✗"} '
          f'| G4 {"✓" if g4 else "✗"} | G5 {"✓" if g5 else "✗"} ⇒ **{verdict_}**')
    SUMMARY['verdict'] = verdict_
    json.dump(dict(summary=SUMMARY, logs=OUT), open(os.path.join(HERE, f'judge_{a.mode}.json'), 'w'),
              ensure_ascii=False, indent=1, default=lambda x: x.item() if hasattr(x, 'item') else str(x))
    print('写出', os.path.join(HERE, f'judge_{a.mode}.json'))


if __name__ == '__main__':
    main()
