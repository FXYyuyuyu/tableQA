#!/usr/bin/env python3
"""e111 判官变体(27B):V1 / AF 先答后配 / RM 逐行判定 / RMNT 逐行判定不展开 / RMSC 逐行自洽 / RMFS 逐行少样本。

输入:stage0b.py / train_pairs.py 写出的成对文件。提示只含历史问句、当前问题、区分实例、候选在实例上的结果(V1 / RM);
AF 连候选结果也不给。不含 SQL、gold、test-suite。成对文件中的 tw / tr / view_g / *_eq_gold 只用于打分与构造 train 示例标签。
决定:switch(改选异议方)/ keep(保持数票)/ abstain(按保持计)。
"""
import argparse, json, os, random, re, sys, threading
import numpy as np
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor

HERE = os.path.dirname(os.path.abspath(__file__))
EXP = os.path.dirname(HERE)
sys.path[:0] = [os.path.join(EXP, 'e105_vote_refine'), os.path.join(EXP, 'e107_distinguish'), HERE]
from judge_small import SYS as V1_SYS, parse as v1_parse, table_text
from mtsql.llm.client import LLMClient

MODEL = '/data/vllm/models/Qwen3.8-27B-AWQ'
BASE_URL = 'http://localhost:8002/v1'
PAIR_FILES = {'train': 'pairs_train.jsonl', 'dev_anchor': 'pairs_v2_anchor.jsonl', 'dev_old': 'pairs_v2_old.jsonl'}
VARIANTS = ('V1', 'AF', 'RM', 'RMNT', 'RMSC', 'RMFS')
SC_K, SC_TEMP = 5, 0.7
MAX_TOK = 8000

CTX_RULE = ("Take the earlier questions into account (which earlier conditions still apply, what is listed or counted, "
            "which attributes are shown).")
AF_SYS = ("You answer the LAST question of a conversation with a database, using only a tiny database whose COMPLETE content "
          "is given. " + CTX_RULE + " Work through the rows carefully. Then output the exact answer table on this tiny "
          "database in this format:\nANSWER\nCOLUMNS: <col1> | <col2> | ...\nROW: <v1> | <v2> | ...\n"
          "(one ROW line per result row; if the answer has no rows write exactly 'ROW: (none)')\nEND")
RM_SYS = ("You check the answer to the LAST question of a conversation with a database, using a tiny database whose COMPLETE "
          "content is given. " + CTX_RULE + " First work out what the correct answer to the LAST question is on this tiny "
          "database. Then, for each numbered row listed below, decide whether that row (with the columns shown) is part of "
          "the correct answer. End with exactly one line per listed row: 'ROW <k>: YES' or 'ROW <k>: NO'.")


# ------------------------------------------------------------------ 公共
def context(p):
    hist = ''.join(f'{i + 1}. {q}\n' for i, q in enumerate(p['history']))
    db = '\n\n'.join(f'Table {tn}:\n{table_text(cols, rows)}' for tn, (cols, rows) in p['inst'].items())
    return ((f'Earlier questions in this conversation:\n{hist}\n' if hist else '')
            + f'LAST question: {p["question"]}\n\nTiny database (complete content):\n{db}\n\n')


def strip_think(txt):
    return re.sub(r'(?s)<think>.*?</think>', ' ', txt or '')


def norm_cell(v):
    s = str(v).strip().strip('"\'').strip().lower()
    if s in ('null', 'none'):
        return ''
    try:
        f = float(s)
        return str(int(f)) if f == int(f) else f'{f:.4f}'.rstrip('0')
    except (ValueError, OverflowError):
        return s


def bags(rows):
    return Counter(tuple(sorted(norm_cell(v) for v in r)) for r in rows)


# ------------------------------------------------------------------ V1
def v1_messages(p, first, second):
    user = (context(p) + f'Answer A:\n{table_text(*first)}\n\nAnswer B:\n{table_text(*second)}\n\n'
            'Which answer is correct for the LAST question on this tiny database?')
    return [{'role': 'system', 'content': V1_SYS}, {'role': 'user', 'content': user}]


def run_v1(llm, p):
    o = []
    for first, second in ((p['view_w'], p['view_r']), (p['view_r'], p['view_w'])):
        v, txt = '', ''
        for _ in range(2):
            try:
                txt = llm.chat(v1_messages(p, first, second), max_tokens=MAX_TOK)
                v = v1_parse(txt)
                if v:
                    break
            except Exception:
                pass
        o.append(v)
    dec = 'switch' if o == ['B', 'A'] else ('keep' if o == ['A', 'B'] else 'abstain')
    return dict(decision=dec, o=o, tail=strip_think(txt)[-300:])


# ------------------------------------------------------------------ AF 先答后配
def parse_answer(txt):
    t = strip_think(txt)
    blocks = t.split('ANSWER')
    if len(blocks) < 2:
        return None
    body = blocks[-1].split('END')[0]
    cols, rows = None, []
    for line in body.splitlines():
        line = line.strip()
        if line.upper().startswith('COLUMNS:'):
            cols = [c.strip() for c in line[8:].split('|')]
        elif line.upper().startswith('ROW:'):
            val = line[4:].strip()
            if val.lower() in ('(none)', 'none', ''):
                continue
            rows.append([c.strip() for c in val.split('|')])
    return None if cols is None else (cols, rows)


def match_score(ans, view):
    acols, arows = ans
    vcols, vrows = view
    if not arows and not vrows:
        return 1.0, True
    A, V = bags(arows), bags(vrows)
    inter = sum((A & V).values()); union = sum((A | V).values())
    exact = A == V and (len(acols) == len(vcols) or not vrows)
    return (inter / union if union else 0.0), exact


def run_af(llm, p):
    ans, txt = None, ''
    for _ in range(2):
        try:
            txt = llm.chat([{'role': 'system', 'content': AF_SYS}, {'role': 'user', 'content': context(p) + 'Answer the LAST question on this tiny database.'}],
                           max_tokens=MAX_TOK)
            ans = parse_answer(txt)
            if ans is not None:
                break
        except Exception:
            pass
    if ans is None:
        return dict(decision='abstain', why='no_answer', tail=strip_think(txt)[-300:])
    sw, ew = match_score(ans, p['view_w'])
    sr, er = match_score(ans, p['view_r'])
    if er and not ew:
        dec = 'switch'
    elif ew and not er:
        dec = 'keep'
    elif sr - sw >= 0.5:
        dec = 'switch'
    elif sw - sr >= 0.5:
        dec = 'keep'
    else:
        dec = 'abstain'
    return dict(decision=dec, answer=ans, s_w=sw, s_r=sr, exact_w=ew, exact_r=er)


# ------------------------------------------------------------------ RM 逐行判定
def contested(p):
    (cw, rw), (cr, rr) = p['view_w'], p['view_r']
    if not rw or not rr:
        side, cols, rows = ('w', cw, rw) if rw else ('r', cr, rr)
        return dict(kind='one_empty', groups=[(side, cols, rows)])
    if len(cw) != len(cr):
        return None
    bw, br = bags(rw), bags(rr)
    only_w = [r for r in rw if bags([r]) - br] if (bw - br) else []
    only_r = [r for r in rr if bags([r]) - bw] if (br - bw) else []
    if not only_w and not only_r:
        return None
    groups = [g for g in (('w', cw, only_w), ('r', cr, only_r)) if g[2]]
    return dict(kind='both', groups=groups)


def rm_messages(p, c, demos=()):
    msgs = [{'role': 'system', 'content': RM_SYS}]
    for d_user, d_asst in demos:
        msgs += [{'role': 'user', 'content': d_user}, {'role': 'assistant', 'content': d_asst}]
    msgs.append({'role': 'user', 'content': rm_user(p, c)[0]})
    return msgs


def rm_user(p, c):
    lines, owners, k = [], [], 0
    for side, cols, rows in c['groups']:
        lines.append('Columns: ' + ' | '.join(map(str, cols)))
        for r in rows:
            k += 1
            lines.append(f'ROW {k}: ' + ' | '.join(str(v)[:60] for v in r))
            owners.append(side)
    return context(p) + 'Rows to check:\n' + '\n'.join(lines) + '\n\nFor each listed row, is it part of the correct answer?', owners


def parse_rm(txt, n):
    t = strip_think(txt)
    lab = {}
    for k, v in re.findall(r'ROW\s*(\d+)\s*:\s*\**\s*(YES|NO)\b', t, re.I):
        lab[int(k)] = v.upper() == 'YES'
    return [lab.get(i + 1) for i in range(n)]


def rm_decide(c, owners, labels):
    if any(x is None for x in labels):
        return 'abstain'
    if c['kind'] == 'one_empty':
        side = owners[0]
        if all(labels):
            chosen = side
        elif not any(labels):
            chosen = 'r' if side == 'w' else 'w'
        else:
            return 'abstain'
    else:
        yes = {s for s, l in zip(owners, labels) if l}
        no = {s for s, l in zip(owners, labels) if not l}
        if yes == {'w'} and no <= {'r'}:
            chosen = 'w'
        elif yes == {'r'} and no <= {'w'}:
            chosen = 'r'
        else:
            return 'abstain'
    return 'switch' if chosen == 'r' else 'keep'


def run_rm(llm, p, think=True, k=1, temp=0.0, demos=()):
    c = contested(p)
    if c is None:
        return dict(decision='abstain', why='not_applicable')
    _, owners = rm_user(p, c)
    msgs = rm_messages(p, c, demos)
    samples = []
    for _ in range(k):
        labels, txt = None, ''
        for _ in range(2):
            try:
                txt = llm.chat(msgs, max_tokens=MAX_TOK if think else 600, temperature=temp,
                               top_p=0.95 if temp > 0 else 1, think=think)
                labels = parse_rm(txt, len(owners))
                if all(x is not None for x in labels):
                    break
            except Exception:
                pass
        samples.append(labels or [None] * len(owners))
    if k == 1:
        final = samples[0]
    else:
        final = []
        for i in range(len(owners)):
            votes = Counter(s[i] for s in samples if s[i] is not None)
            final.append(None if not votes or votes[True] == votes[False] else votes[True] > votes[False])
    return dict(decision=rm_decide(c, owners, final), labels=final, samples=samples, kind=c['kind'])


# ------------------------------------------------------------------ 少样本示例(只取 train 示例池,库与 dev 不相交)
def build_demos(n=3):
    pool = [json.loads(l) for l in open(os.path.join(HERE, PAIR_FILES['train']), encoding='utf-8')]
    pool = [p for p in pool if not p['sample'] and p['one_empty'] and p['rows'] <= 2 and p['history']
            and ((p['tr'] and p['r_eq_gold'] and not p['w_eq_gold']) or (p['tw'] and p['w_eq_gold'] and not p['r_eq_gold']))]
    pool.sort(key=lambda p: p['key'])
    demos, dbs = [], set()
    for want in ('继承差异', '新增条件差异', '集合/嵌套差异', None, None):
        for p in pool:
            if p['db'] in dbs or (want and want not in p['dims']):
                continue
            c = contested(p)
            if c is None:
                continue
            user, owners = rm_user(p, c)
            gold = bags(p['view_g'][1])
            rows = [r for _, _, rs in c['groups'] for r in rs]
            ans = '\n'.join(f'ROW {i + 1}: {"NO" if bags([r]) - gold else "YES"}' for i, r in enumerate(rows))
            demos.append((user, ans)); dbs.add(p['db'])
            break
        if len(demos) >= n:
            break
    return demos


# ------------------------------------------------------------------ 主流程
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--pairs', choices=list(PAIR_FILES), required=True)
    ap.add_argument('--variants', default='V1,AF,RM,RMNT')
    ap.add_argument('--scope_only', action='store_true', help='dev:只跑部署范围内的成对')
    ap.add_argument('--sample_only', action='store_true', help='train:只跑抽样成对')
    ap.add_argument('--workers', type=int, default=4)
    ap.add_argument('--report', action='store_true', help='不调用模型,只汇总已有记录')
    a = ap.parse_args()
    variants = [v for v in a.variants.split(',') if v]
    assert all(v in VARIANTS for v in variants), variants
    pairs = [json.loads(l) for l in open(os.path.join(HERE, PAIR_FILES[a.pairs]), encoding='utf-8')]
    if a.scope_only:
        pairs = [p for p in pairs if p['scope']]
    if a.sample_only:
        pairs = [p for p in pairs if p.get('sample')]
    recf = os.path.join(HERE, f'judge_v2_{a.pairs}.jsonl')
    done = {}
    if os.path.exists(recf):
        for l in open(recf, encoding='utf-8'):
            r = json.loads(l)
            done[(r['key'], r['variant'])] = r
    todo = [(p, v) for v in variants for p in pairs if (p['key'], v) not in done]
    print(f'成对 {len(pairs)} × 变体 {variants};已有 {len(pairs) * len(variants) - len(todo)},待判 {len(todo)}', flush=True)
    if todo and not a.report:
        llm = LLMClient(model=MODEL, base_url=BASE_URL, api_key='x', think=True)
        demos = build_demos() if 'RMFS' in variants else ()
        if demos:
            print(f'少样本示例 {len(demos)} 个(train 示例池)', flush=True)
        lock, cnt = threading.Lock(), [0]

        def job(pv):
            p, v = pv
            if v == 'V1':
                out = run_v1(llm, p)
            elif v == 'AF':
                out = run_af(llm, p)
            elif v == 'RM':
                out = run_rm(llm, p)
            elif v == 'RMNT':
                out = run_rm(llm, p, think=False)
            elif v == 'RMSC':
                out = run_rm(llm, p, k=SC_K, temp=SC_TEMP)
            else:
                out = run_rm(llm, p, demos=demos)
            rec = dict(key=p['key'], variant=v, **out)
            with lock:
                with open(recf, 'a', encoding='utf-8') as f:
                    f.write(json.dumps(rec, ensure_ascii=False) + '\n')
                done[(p['key'], v)] = rec
                cnt[0] += 1
                if cnt[0] % 20 == 0:
                    print(f'  已判 {cnt[0]}/{len(todo)}', flush=True)

        with ThreadPoolExecutor(max_workers=a.workers) as ex:
            list(ex.map(job, todo))
    report(pairs, variants, done)
    if a.pairs.startswith('dev'):
        deploy_report(pairs, variants, done, a.pairs)


def deploy_report(pairs, variants, done, name):
    """dev:按部署规则把改判落到整轮 test-suite 判定上,报 Δ / 赢输 / IM(基准池与复核池分开)。"""
    from common import TS, OLD8B, OLD, ok_of, compare, im_of
    pool = OLD8B if name == 'dev_anchor' else OLD
    base = ok_of(pool)
    print(f'\n部署(dev · {name},基准数票 {100 * base.mean():.2f},IM {im_of(base):.2f})')
    for v in variants:
        for gate in (False, True):
            choice, n = base.copy(), 0
            for p in pairs:
                r = done.get((p['key'], v))
                if r is None:
                    continue
                n += 1
                if r['decision'] == 'switch' and (not gate or p['reliable']):
                    choice[p['t']] = TS[p['r']][p['t']]
            if not n:
                continue
            c = compare(choice, base)
            print(f'  {v} · {"可靠形态门" if gate else "无门"}:已判 {n} 对 | {100 * base.mean():.2f} → {100 * choice.mean():.2f}'
                  f'(IM {im_of(base):.2f} → {im_of(choice):.2f})| Δ {c["delta"]:+.2f} 赢/输 {c["win"]}/{c["loss"]} '
                  f'精度 {c["prec"]:.0f}% [{c["lo"]:+.2f},{c["hi"]:+.2f}] P {c["p"]:.0f}%')


def rates(rr):
    dr = [x for x in rr if x['p']['tr'] and not x['p']['tw']]
    vr = [x for x in rr if x['p']['tw'] and not x['p']['tr']]
    tpr = np.mean([x['sw'] for x in dr]) if dr else float('nan')
    fpr = np.mean([x['sw'] for x in vr]) if vr else float('nan')
    return len(dr), tpr, len(vr), fpr, (tpr + 1 - fpr) / 2


def report(pairs, variants, done):
    print('\n变体 | 门 | 决定性对 | 异议方对 n / TPR | 数票对 n / FPR | 均衡判准 | 弃权率 | 可靠形态内均衡 | 其余形态均衡')
    out = {}
    for v in variants:
        for gate in (False, True):
            rr = []
            for p in pairs:
                r = done.get((p['key'], v))
                if r is None or p['tw'] == p['tr']:
                    continue
                sw = r['decision'] == 'switch' and (not gate or p['reliable'])
                rr.append(dict(p=p, sw=sw, abstain=r['decision'] == 'abstain'))
            if not rr:
                continue
            n1, tpr, n2, fpr, bal = rates(rr)
            _, _, _, _, bal_rel = rates([x for x in rr if x['p']['reliable']])
            _, _, _, _, bal_oth = rates([x for x in rr if not x['p']['reliable']])
            print(f'  {v} | {"可靠形态" if gate else "无"} | {len(rr)} | {n1} / {100 * tpr:.0f}% | {n2} / {100 * fpr:.0f}% | '
                  f'{100 * bal:.1f}% | {100 * np.mean([x["abstain"] for x in rr]):.0f}% | {100 * bal_rel:.0f}% | {100 * bal_oth:.0f}%')
            out[f'{v}|{int(gate)}'] = dict(n=len(rr), n1=n1, tpr=tpr, n2=n2, fpr=fpr, bal=bal, bal_rel=bal_rel, bal_oth=bal_oth)
    return out


if __name__ == '__main__':
    main()
