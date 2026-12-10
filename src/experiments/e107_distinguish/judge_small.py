#!/usr/bin/env python3
"""e107 试点 V1:在最小区分实例上判案(不给 SQL)。

输入(来自 diagnose.py 写出的 pairs_d6.jsonl,只含可部署信息进入提示):
  全部历史问句(只给自然语言)+ 当前问题 + 区分实例的完整内容(几行小表)+ 两个候选在该实例上的结果表。
  不给 SQL、不给真实库结果、不给 gold / test-suite。
判定:27B 展开推理;两种顺序都问,两序都选异议方才改判,否则保持数票。
打分:改判后用该候选的 test-suite 判定(只作测量)。

阶段 A(止损)= 票数不可信轮上找到区分实例的成对;阶段 B = 全部轮。门槛写在 README,运行前固定。
"""
import argparse, json, os, re, sys, threading
import numpy as np
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(os.path.dirname(HERE), 'e105_vote_refine'))
from common import NT, QUES, TS, OLD8B, DLG, TURN, ok_of, compare, im_of
from mtsql.llm.client import LLMClient

MODEL = '/data/vllm/models/Qwen3.8-27B-AWQ'
BASE_URL = 'http://localhost:8002/v1'
PAIRS = os.path.join(HERE, 'pairs_d6.jsonl')
RECS = os.path.join(HERE, 'judge_small_records.jsonl')
KX, KR = 'X 团间(对第二大团)', 'R 团内(对同团异写)'
E106_ACC = 58.9                     # e106 看 SQL + 原库结果的团间判官判准

SYS = ("You check which of two answers is correct for the LAST question of a conversation with a database. "
       "You are given the COMPLETE content of a tiny database (every row of every relevant table) and the two answers "
       "as result tables. No SQL is given: work it out from the data yourself. First state precisely what the LAST "
       "question asks for, taking the earlier questions into account (which earlier conditions still apply, what is "
       "listed or counted, which attributes are shown). Then go through the rows of the tiny database and decide which "
       "rows and values belong in the correct answer. Then compare with Answer A and Answer B. Judge by content "
       "(which rows, which values, how many, which attributes), not by how columns are named. Do not prefer an answer "
       "for being shorter, longer, or listed first. End with a final line exactly 'VERDICT: A' or 'VERDICT: B'.")

HIST = defaultdict(list)
for _t in range(NT):
    HIST[int(DLG[_t])].append(_t)


def table_text(cols, rows, cell=60):
    head = ' | '.join(map(str, cols))
    if not rows:
        return head + '\n(no rows)'
    return head + '\n' + '\n'.join(' | '.join(str(v)[:cell] for v in r) for r in rows)


def messages(p, first, second):
    t = p['t']
    prev = sorted((x for x in HIST[int(DLG[t])] if TURN[x] < TURN[t]), key=lambda x: TURN[x])
    hist = ''.join(f'{i + 1}. {QUES[x]}\n' for i, x in enumerate(prev))
    db = '\n\n'.join(f'Table {tn}:\n{table_text(cols, rows)}' for tn, (cols, rows) in p['inst'].items())
    user = ((f'Earlier questions in this conversation:\n{hist}\n' if hist else '')
            + f'LAST question: {QUES[t]}\n\nTiny database (complete content):\n{db}\n\n'
            f'Answer A:\n{table_text(*first)}\n\nAnswer B:\n{table_text(*second)}\n\n'
            'Which answer is correct for the LAST question on this tiny database?')
    return [{'role': 'system', 'content': SYS}, {'role': 'user', 'content': user}]


def parse(txt):
    t = re.sub(r'(?s)<think>.*?</think>', ' ', txt or '')
    m = re.findall(r'VERDICT:\s*\**\s*([AB])\b', t, re.I)
    if m:
        return m[-1].upper()
    m = re.findall(r'\b([AB])\b', t)
    return m[-1] if m else ''


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--stage', choices=['A', 'B'], required=True)
    ap.add_argument('--workers', type=int, default=12)
    a = ap.parse_args()
    pairs = [json.loads(l) for l in open(PAIRS, encoding='utf-8')]
    if a.stage == 'A':
        pairs = [p for p in pairs if p['trig']]
    done = {}
    if os.path.exists(RECS):
        for l in open(RECS, encoding='utf-8'):
            r = json.loads(l)
            done[(r['t'], r['kind'])] = r          # 已有记录(含未解析出裁决的)一律沿用,不重判,与阶段 A 协议一致
    todo = [p for p in pairs if (p['t'], p['kind']) not in done]
    print(f'阶段 {a.stage}:成对 {len(pairs)},已有 {len(pairs) - len(todo)},待判 {len(todo)}', flush=True)
    llm = LLMClient(model=MODEL, base_url=BASE_URL, api_key='x', think=True)
    lock = threading.Lock()
    cnt = [0]

    def judge(p):
        o = []
        for first, second in ((p['view_w'], p['view_r']), (p['view_r'], p['view_w'])):
            v, err = '', ''
            for _ in range(2):
                try:
                    v = parse(llm.chat(messages(p, first, second), max_tokens=6000))
                    if v:
                        break
                except Exception as e:
                    err = str(e)[:120]
            o.append(v)
        r = dict(t=p['t'], kind=p['kind'], w=p['w'], r=p['r'], trig=p['trig'], o1=o[0], o2=o[1],
                 r_eq_gold=p['r_eq_gold'], w_eq_gold=p['w_eq_gold'])
        with lock:
            with open(RECS, 'a', encoding='utf-8') as f:
                f.write(json.dumps(r, ensure_ascii=False) + '\n')
            cnt[0] += 1
            if cnt[0] % 20 == 0:
                print(f'  已判 {cnt[0]}/{len(todo)}', flush=True)
        return r

    with ThreadPoolExecutor(max_workers=a.workers) as ex:
        for r in ex.map(judge, todo):
            done[(r['t'], r['kind'])] = r
    recs = [done[(p['t'], p['kind'])] for p in pairs if (p['t'], p['kind']) in done]

    base = ok_of(OLD8B)
    out = {}
    print(f'\n{"=" * 100}\n【阶段 {a.stage}】基准 旧池 6·锚 r8b 数票 {100 * base.mean():.2f}(IM {im_of(base):.2f})')
    for label, kinds, scope in (('X+R', (KX, KR), None), ('仅 X 团间', (KX,), None), ('仅 R 团内', (KR,), None),
                                ('X+R·只在票数不可信轮', (KX, KR), 'trig')):
        rr = [r for r in recs if r['kind'] in kinds and (scope is None or r['trig'])]
        if not rr:
            continue
        choice = base.copy()
        by_t = defaultdict(dict)
        for r in rr:
            r['switch'] = r['o1'] == 'B' and r['o2'] == 'A'
            r['consistent'] = r['switch'] or (r['o1'] == 'A' and r['o2'] == 'B')
            by_t[r['t']][r['kind']] = r
        for t, d in by_t.items():
            for k in (KX, KR):
                if k in d and d[k]['switch']:
                    choice[t] = TS[d[k]['r']][t]
                    break
        c = compare(choice, base)
        dec = [r for r in rr if TS[r['w']][r['t']] != TS[r['r']][r['t']]]
        dcons = [r for r in dec if r['consistent']]
        acc_c = 100 * np.mean([r['switch'] == bool(TS[r['r']][r['t']]) for r in dcons]) if dcons else float('nan')
        acc_all = 100 * np.mean([r['switch'] == bool(TS[r['r']][r['t']]) for r in dec]) if dec else float('nan')
        gi = [r for r in rr if r['consistent'] and r['r_eq_gold'] != r['w_eq_gold']]
        acc_g = 100 * np.mean([r['switch'] == r['r_eq_gold'] for r in gi]) if gi else float('nan')
        print(f'  {label}:成对 {len(rr)} | 两序一致 {100 * np.mean([r["consistent"] for r in rr]):.0f}% | 改判 {sum(r["switch"] for r in rr)}'
              f' | 决定性对 {len(dec)}:两序一致者判准 {acc_c:.1f}%(n={len(dcons)};e106 看 SQL 判官 {E106_ACC}%),'
              f'不一致按保持计 {acc_all:.1f}% | 与实例上 gold 一致率 {acc_g:.1f}%(n={len(gi)})')
        print(f'      数票 {100 * base.mean():.2f} → {100 * choice.mean():.2f}(IM {im_of(base):.2f} → {im_of(choice):.2f})'
              f' | Δ {c["delta"]:+.2f} 赢/输 {c["win"]}/{c["loss"]} 改判精度 {c["prec"]:.0f}% [{c["lo"]:+.2f},{c["hi"]:+.2f}] P {c["p"]:.0f}%')
        out[label] = dict(pairs=len(rr), switches=int(sum(r['switch'] for r in rr)), decisive=len(dec),
                          acc_consistent=acc_c, n_consistent=len(dcons), acc_keep=acc_all, acc_gold=acc_g,
                          qm=100 * float(choice.mean()), im=im_of(choice), base_im=im_of(base), **c)
    s = out['X+R'] if a.stage == 'B' else out['X+R']
    if a.stage == 'A':
        stop = not (s['acc_consistent'] > E106_ACC)
        go = s['acc_consistent'] >= 65 and (s['win'] - s['loss']) >= 3
        verdict = '止损' if stop else ('进入阶段 B' if go else '不止损也不进入 B(记录)')
        print(f'\n【预注册 · 阶段 A】判准 {s["acc_consistent"]:.1f}% vs 止损线 {E106_ACC}% / 进入线 65%;净赢 {s["win"] - s["loss"]} vs 3 ⇒ **{verdict}**')
    else:
        g1 = s['delta'] >= 0.5 and s['p'] >= 90
        g3 = s['prec'] > 50
        g5 = s['im'] >= s['base_im']
        verdict = 'PASS(G4 另测)' if (g1 and g3 and g5) else 'FAIL'
        print(f'\n【预注册 · 阶段 B】G1 {"✓" if g1 else "✗"} | G3 {"✓" if g3 else "✗"} | G5 {"✓" if g5 else "✗"} ⇒ **{verdict}**')
    out['verdict'] = verdict
    json.dump(out, open(os.path.join(HERE, f'judge_small_{a.stage}.json'), 'w'), ensure_ascii=False, indent=1,
              default=lambda x: x.item() if hasattr(x, 'item') else str(x))
    print('写出', os.path.join(HERE, f'judge_small_{a.stage}.json'))


if __name__ == '__main__':
    main()
