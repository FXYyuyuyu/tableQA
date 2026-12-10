"""e326 字面值依据(无副作用模块):SQL 字面值是否出现在 当前问句 + 本段此前问句 里(只用问句文本)。
UG(sql, ctx) -> (无依据字面值数, 有依据字面值数)。簇内代表规则 U:无依据数少者优先(在现役写法先验之前)。"""
import re
from collections import defaultdict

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


def contexts(rows, did, tid, q):
    """rows 中每条的依据文本 = 同段 turn ≤ 本轮的问句拼接。did/tid/q 为取字段的函数。"""
    by = defaultdict(dict)
    for r in rows: by[did(r)][tid(r)] = q(r)
    return [' '.join(by[did(r)][j] for j in sorted(by[did(r)]) if j <= tid(r)) for r in rows]


def ix(sql):
    """是否用 INTERSECT(簇内次键;集合交 vs 连接 / IN 的重数差异,gold 对"both / also"几乎总写 INTERSECT)。"""
    return int(bool(re.search(r'\bintersect\b', sql or '', re.I)))
