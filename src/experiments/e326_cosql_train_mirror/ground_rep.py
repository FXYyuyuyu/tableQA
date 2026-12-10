#!/usr/bin/env python3
"""e326 步骤 11:簇内代表按"字面值依据"选(只在获胜执行簇内换，原库结果不变)。
依据 = 当前问句 + 本段此前全部问句(只用问句文本，不用 gold / 结果)。字面值 = SQL 里的字符串与数字(去 LIMIT 后的数字)。
U = 无依据字面值数，G = 有依据字面值数。变体:U↓ 优先 / G↑ 优先 / (U↓,G↑) / (G−U)↑;都在现役写法先验之前。"""
import os, re, sys
from collections import defaultdict
REPO = '/data/fxy/workspace/text2sql-multiturn-GPT'; os.chdir(REPO)
sys.path[:0] = [REPO, 'src', 'src/experiments/e273_select_train', 'src/experiments/e286_em_select', 'src/experiments/e326_cosql_train_mirror']
import sel as S
from repr_gap import CACHES
from repr_rule import metr

LIT = re.compile(r"'((?:[^']|'')*)'|\"([^\"]*)\"|(?<![\w.])(-?\d+(?:\.\d+)?)(?![\w.])")
W = lambda s: re.sub(r'(?<!\d)\.|\.(?!\d)|[^a-z0-9.]+', ' ', s.lower()).strip()
NUMW = {'one': 1, 'first': 1, 'two': 2, 'second': 2, 'both': 2, 'twice': 2, 'three': 3, 'third': 3, 'four': 4, 'fourth': 4, 'five': 5, 'fifth': 5,
        'six': 6, 'seven': 7, 'eight': 8, 'nine': 9, 'ten': 10, 'once': 1, 'single': 1, 'none': 0, 'zero': 0}


def lits(sql):
    s = re.sub(r'\blimit\s+\d+(\s*,\s*\d+)?|\boffset\s+\d+', ' ', sql or '', flags=re.I)
    out = []
    for a, b, c in LIT.findall(s):
        v = (a or b or c).strip().strip('%').strip()
        if v: out.append(v)
    return out


def grounded(v, ctx):
    w = W(v)
    if not w: return True
    if re.fullmatch(r'-?\d+(\.\d+)?', w):
        f = float(w); nums = {float(x) for x in re.findall(r'-?\d+(?:\.\d+)?', ctx.replace(',', ''))} | {float(NUMW[x]) for x in W(ctx).split() if x in NUMW}
        return f in nums
    return f' {w} ' in f' {W(ctx)} '


def UG(sql, ctx):
    L = lits(sql); g = sum(grounded(v, ctx) for v in L); return len(L) - g, g


def mk(order):
    def rep(cs, db, ctx):
        fm = lambda c: float(S.SIGN @ S.form(c['sql']))
        def k(c):
            u, g = UG(c['sql'], ctx)
            return {'U': (-u,), 'G': (g,), 'UG': (-u, g), 'D': (g - u,)}[order] + (fm(c), -c['slot'])
        return max(cs, key=k)
    return rep


def contexts(T):
    by = defaultdict(dict)
    for t in T: by[t['did']][t['tid']] = t['q']
    return [' '.join(by[t['did']][j] for j in sorted(by[t['did']]) if j <= t['tid']) for t in T]


if __name__ == '__main__':
    for nm, f in CACHES.items():
        T = f(); C = contexts(T)
        b = [S.select(t, prune=False, use_route=False) for t in T]; bq, bi, BD = metr(T, [c['ok'] for c in b]); line = f'{nm:12s} {bq:.2f}/{bi:.2f}'
        for o in ('U', 'G', 'UG', 'D'):
            fn = mk(o)
            v = [S.select(t, prune=False, use_route=False, rep_mode=lambda cs, db, ctx=ctx: fn(cs, db, ctx)) for t, ctx in zip(T, C)]
            q, i, VD = metr(T, [c['ok'] for c in v])
            fire = sum(x['sql'] != y['sql'] for x, y in zip(b, v)); w = sum(y['ok'] and not x['ok'] for x, y in zip(b, v)); l = sum(x['ok'] and not y['ok'] for x, y in zip(b, v))
            dw = sum(all(VD[d]) and not all(BD[d]) for d in BD); dl = sum(all(BD[d]) and not all(VD[d]) for d in BD)
            line += f' | {o}: 开火 {fire} 轮 {w}/{l} 段 {dw}/{dl} Δ {q-bq:+.2f}/{i-bi:+.2f}'
        print(line, flush=True)
