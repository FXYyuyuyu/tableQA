#!/usr/bin/env python3
"""e112 第二阶段:先桥接、后验证(规则见 PREREG2.md)。
bridge:单点编辑能否把胜出 W 变成次簇 J 的原库结果(或反向);vote:只在桥接到的决策上给出确定性证据。"""
import os, re, sys
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE)
import ev as E
import one_edit as M

ORDER = ['反连接', '表角色', '同表换列', '取值', '类型', '删条件', '补前轮条件']
PRIO = ['反连接', '删条件', '补前轮条件', '取值', '类型', '同表换列', '表角色']   # 修订一:简单决策优先


def bridge(args):
    key, W, J, db, qs, prev = args
    try:
        sw, sj = M.sig(W, db), M.sig(J, db)
        if sw is None or sj is None or sw == sj: return key, None
        hits = []
        for k, (dirn, a, target) in enumerate((('W→J', W, sj), ('J→W', J, sw))):
            seen = set()
            for cat, info, e in M.edits(a, db, qs, prev):
                if e in seen or e == a: continue
                seen.add(e)
                if M.sig(e, db) == target: hits.append((PRIO.index(cat), k, cat, dirn, info))
        if not hits: return key, None
        h = min(hits, key=lambda x: (x[0], x[1]))
        return key, (h[2], h[3], h[4])
    except Exception:
        return key, None


def _hit(v, is_s, text):
    if is_s: return re.search(rf'(?<![a-z0-9]){re.escape(v)}(?![a-z0-9])', text) is not None
    return re.search(rf'(?<![\d.]){re.escape(v)}(?![\d.])', E.norm_q(text)) is not None


def _eq_str(sql, db, T, col, vs):
    """修订一:编辑侧该列上存在字符串等值 / IN / LIKE 条件,且包含这些取值。"""
    for a in E.atoms(sql, db):
        txt = a['key'][0]
        if a['cols'] == ((T, col),) and a['lits'] and all(s_ for s_, _ in a['lits']) \
                and {E._nv(v) for _, v in a['lits']} >= set(vs) and re.search(r'\s(=|IN|LIKE)\s', txt, re.I) \
                and not re.search(r'<|>|!=|\bNOT\b', txt, re.I):
            return True
    return False


def vote(br, W, J, db, q, qs, prev, cells):
    """返回 (规则名, +1 投次簇 / −1 投胜出) 或 None。"""
    cat, dirn, info = br
    if cat in ('删条件', '补前轮条件'):
        aw = {a['key']: a for a in E.atoms(W, db)}; aj = {a['key']: a for a in E.atoms(J, db)}
        kw, kj = set(aw), set(aj)
        if kj < kw and len(kw - kj) == 1: a, keep = aw[next(iter(kw - kj))], -1
        elif kw < kj and len(kj - kw) == 1: a, keep = aj[next(iter(kj - kw))], +1
        else: return None
        inherited = bool(prev) and a['key'] in {b['key'] for b in E.atoms(prev, db)}
        lits = [(s, E._nv(v)) for s, v in a['lits'] if E._nv(v)]
        if inherited:
            rep, amb = E.replacement(q, [a], [list(aw.values()), list(aj.values())], db)
            if not rep and not amb and (E.cue_class(q), False) in cells: return ('D1b 继承应保留', keep)
            return None
        if lits and all(_hit(v, s, q.lower()) for s, v in lits): return ('D1c 本轮提到应保留', keep)
        if lits and not any(_hit(v, s, qs) for s, v in lits): return ('D1a 无出处应删除', -keep)
        return None
    edited = -1 if dirn == 'W→J' else +1          # 被编辑的一侧:W 记 −1,J 记 +1
    if cat == '同表换列':
        vs = [E._nv(v) for v in info['lit'] if E._nv(v)]
        if not vs or not _eq_str(W if dirn == 'W→J' else J, db, info['T'], info['frm'], vs): return None
        in_frm = all(v in E.domain(db, info['T'], info['frm']) for v in vs)
        in_to = all(v in E.domain(db, info['T'], info['to']) for v in vs)
        if in_frm != in_to: return ('D3 取值只在该列库内', edited if in_frm else -edited)
        return None
    if cat == '取值':
        if not _eq_str(W if dirn == 'W→J' else J, db, info['T'], info['col'], [info['frm']]): return None
        if not _hit(info['frm'], True, qs): return ('D4 取值有出处', -edited)
        return None
    return None
