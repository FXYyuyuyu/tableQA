#!/usr/bin/env python3
"""e237 按轮同步的共识纠偏(全部候选链统一使用;用户:机制须对所有链一致、动机先行)。
动机:池多数票答案比单条链更可靠;各链保留自己的推理与历史文本(多样性来源),只在本链上一轮答案与池多数答案执行结果不同时,
以多数答案替换本链上一轮的 SQL 再回答本轮(e236 单槽离线验证:替换式追问单链 dev +1.03 / train +1.97)。

每段对话、每一轮 j:
  1. j>0:用 8 条链当前状态的上一轮 SQL 做确定性多数票(原库执行结果签名;平票取槽位靠前)→ 池答案 S*。
  2. 本链上一轮签名 ≠ S* 的链:本轮生成时临时把上一轮记录(pred_sql 与历史文本中的 SQL 行)换成 S*,生成后恢复本链自己的记录。
     A7 的门控(上一轮池内一致数)改读同步运行的实时答案。
  3. 链未偏离原运行且本轮无替换 → 复用原运行输出(确定性引擎下与重生成逐字相同)。
输出 src/runs/e237d_<原运行名>/traces.jsonl;trace 记 consensus_replaced / pool_votes。
用法:python sync_consensus.py <split> [--check N] [--mode replace|none]"""
import argparse, json, os, re, sys, threading, dataclasses
from concurrent.futures import ThreadPoolExecutor
sys.path[:0] = [os.getcwd(), 'src', 'src/experiments/e184_sync_gate']
from mtsql.common import bootstrap_paths; bootstrap_paths()
from mtsql.state.dialogue import DialogueState
from mtsql.pipeline.trace import TraceWriter
import mtsql.gen.paradigms as PG
import sync_run as SR                                  # e184:setup / gen_turn / replay / sig / load_orig

POOL = {'dev': ['e215d_e055fp_lessonfirst', 'e139_plan2', 'e139_edit', 'e224d_e170_fix', 'e139_e005', 'e179d_opfirst_a7',
                'e142_chainrw_bankv2', 'e224d_compedit_fix'],
        'train': ['e216_e055fp_firstA', 'e147_plan2', 'e147_edit', 'e170_shapefirst_vhfollow', 'e147_e005', 'e179_opfirst_a7',
                  'e147_chainrw_v2', 'e147_compedit']}                          # e247:train 镜像集同构池(e170 / 编辑词表无形状修正版)


def majority(sqls, db, ds):
    sigs = [SR.sig(s, db, ds) for s in sqls]
    g = {}
    for c, s in enumerate(sigs):
        if s is not None: g.setdefault(s, []).append(c)
    if not g: return None, None, 0, sigs
    w = max(g, key=lambda s: (len(g[s]), -min(g[s])))
    return w, sqls[min(g[w])], len(g[w]), sigs


def lesson_block(c, state, dlg, j):
    """e240:追问轮的关系中心经验(e226 检索,top-3);placebo = 同格式随机 3 条(按问句固定种子)。"""
    import mtsql.gen.structured as S, random, hashlib
    bank = OPT['lesson']; db = dlg['database_id']; it = dlg['interaction']
    pq, q = it[j - 1]['utterance'], it[j]['utterance']; prev_sql = state.commits[-1].pred_sql
    if not OPT.get('placebo'):
        return S._ctx_lesson_block(bank, db, pq, q, prev_sql, 3)
    S._ctx_lesson_block(bank, '', '', '', '', 1)
    L = [x for x in S._CB[bank] if x['db'] != db]
    rng = random.Random(int(hashlib.md5((pq + '|' + q).encode()).hexdigest()[:8], 16)); top = rng.sample(L, 3)
    out = 'Lessons about follow-up questions from other conversations (how a follow-up should reuse or change the previous query):\n'
    for x in top:
        out += (f'- After "{x["prev_q"][-1]}", the follow-up "{x["q"]}" ({x.get("relation", "").rstrip(".")}; cue: {x.get("cue", "")}).\n'
                f'  Rule: {x["rule"]}\n')
    return out + '\n'


REFQ = re.compile(r"\b(of these|of those|of them|among (them|these|those)|which of|those|these|them|they|their)\b", re.I)


def result_note(sql, db, ds):
    """e247:可靠共识 SQL 在库上的执行结果概况(行数、列、前 3 行)。"""
    from mtsql.execution import executor
    from mtsql.common import db_path
    r = executor.run(sql or '', db_path(ds, db))
    if r.status != 'ok': return ''
    n = len(r.rows or []); rows = '; '.join('(' + ', '.join(str(v)[:30] for v in row) + ')' for row in (r.rows or [])[:3])
    return (f'The previous question, as answered by most solvers, returns {n} row(s) with columns ({", ".join(r.columns or [])})'
            + (f'; first rows: {rows}{" ..." if n > 3 else ""}' if n else '') + '.\n')


def swap_prev(state, pool_sql, block=None):
    """e245:block = (pred_sql, carried_text) 时整块替换;否则按 OPT['style']:sql = 只换 SQL 行(e237/e241);sqlonly = 只留 SQL 行。"""
    c = state.commits[-1]; q = c.carried_text or ''
    if block is not None:
        state.commits[-1] = dataclasses.replace(c, pred_sql=block[0], carried_text=block[1]); return c
    if OPT.get('style') == 'sqlonly':
        new = 'SQL: ' + pool_sql
    else:
        ms = list(re.finditer(r'(?im)^\s*SQL\s*:\s*.*$', q))
        new = (q[:ms[-1].start()] + 'SQL: ' + pool_sql + q[ms[-1].end():]) if ms else pool_sql
    state.commits[-1] = dataclasses.replace(c, pred_sql=pool_sql, carried_text=new)
    return c


HINT = {}
OPT = {}
_FIX = {}


def repair_fix(sql, db, ds):
    """e321:与部署栈同一套确定性修复(R1 连接 / R2 取值(R2_PREC)/ R4 恒空反连接,e273 sel.rep + ev.r4_repair);改动且原库可执行才采用,否则返回原 SQL。"""
    k = (db, sql)
    if k in _FIX: return _FIX[k]
    out = sql
    try:
        if 'src/experiments/e273_select_train' not in sys.path: sys.path.insert(0, 'src/experiments/e273_select_train')
        import sel as _SEL
        s1 = _SEL.rep(sql or '', db) or sql
        s2, ch = _SEL.E4.r4_repair(s1, db) if s1 else (s1, False)
        cand = s2 if ch else s1
        if cand and cand != sql and SR.sig(cand, db, ds) is not None: out = cand
    except Exception:
        out = sql
    _FIX[k] = out
    return out


def run_dialog(chains, i, dlg, ex, mode, force=False):
    did, db = str(i), dlg['database_id']; ds = chains[0]['cfg'].dataset; n = len(chains)
    states = [DialogueState(dialog_id=did, db_id=db) for _ in range(n)]
    dev_ = [force or c in OPT.get('force_chains', ()) for c in range(n)]; out = [[] for _ in range(n)]; MJ = {}   # e334:指定链全量重生成(去槽后 A7 门控须按新池计)      # e247:每轮(按各链提交后)的多数 (wsig, psql, votes, sigs)
    for j in range(len(dlg['interaction'])):
        rep = [False] * n; votes = None; psql = None; wh = [False] * n; wb = [False] * n
        if j > 0 and OPT.get('repair_writeback'):     # e321:先把各链上一轮 SQL 经数据库修复后永久写回本链历史(SQL 行),再算共识
            for c in range(n):
                o = states[c].commits[-1]; f = repair_fix(o.pred_sql, db, ds)
                if f != o.pred_sql:
                    q = o.carried_text or ''; ms = list(re.finditer(r'(?im)^\s*SQL\s*:\s*.*$', q))
                    states[c].commits[-1] = dataclasses.replace(o, pred_sql=f, carried_text=(q[:ms[-1].start()] + 'SQL: ' + f + q[ms[-1].end():]) if ms else f)
                    dev_[c] = True; wb[c] = True
        if j > 0:
            prev = [states[c].commits[-1].pred_sql for c in range(n)]
            wsig, psql, votes, sigs = majority(prev, db, ds); MJ[j - 1] = (wsig, psql, votes, sigs)
            if mode == 'final' and (did, j - 1) in HINT:   # e239:共识来源 = 系统上一轮最终提交的答案(完整部署栈;迭代求固定点)
                psql = HINT[(did, j - 1)]; wsig = SR.sig(psql, db, ds)
            if mode in ('replace', 'final') and wsig is not None and (votes or 0) >= OPT.get('min_votes', 0):   # e241:只在多数票够强时替换
                rep = [sigs[c] != wsig for c in range(n)]
            if OPT.get('withhold_theta', 0):           # e320:统一共识状态策略 —— 未被替换、且上一轮答案得到其余链支持 < θ 的链,本轮撤掉上一轮答案独立重推
                for c in range(n):
                    if not rep[c]:
                        wh[c] = sum(sigs[m] is not None and sigs[m] == sigs[c] for m in range(n) if m != c) < OPT['withhold_theta']
            for c in range(n):                         # A7 门控改读实时池答案(其余 7 条链的上一轮 SQL)
                p = getattr(chains[c]['cfg'], 'opfirst_gate_pool', '')
                if p:
                    PG._OPF_POOL.setdefault(p, {})
                    key = db + '\x1f' + '\x1f'.join(x.utterance for x in states[c].commits)
                    PG._OPF_POOL[p][key] = [prev[m] for m in range(n) if m != c]
        blocks = [None] * n                            # e245:整块替换——六行程式链取多数簇中同格式链的上一轮整段回复(快照)
        if OPT.get('style') == 'block' and j > 0 and wsig is not None:
            six = [m for m in range(n) if not getattr(chains[m]['cfg'], 'gen_mode', '')]
            for c in range(n):
                if rep[c] and c in six:
                    src = [m for m in six if m != c and sigs[m] == wsig]
                    if src: blocks[c] = (states[src[0]].commits[-1].pred_sql, states[src[0]].commits[-1].carried_text)
        todo = [c for c in range(n) if dev_[c] or rep[c] or wh[c] or (j > 0 and getattr(chains[c]['cfg'], 'opfirst_gate_pool', '') and any(dev_))]
        for c in range(n):
            if c not in todo:
                out[c].append(dict(SR.replay(states[c], chains[c]['orig'][(did, j)], j), consensus_replaced=False, pool_votes=votes))

        early = {c: [] for c in range(n)}             # e247 --all_turns:更早轮中本链偏离当时强共识者
        if OPT.get('all_turns') and j > 1:
            for c in range(n):
                for t0 in range(j - 1):
                    w0, p0, v0, _ = MJ.get(t0, (None, None, 0, None))
                    if w0 is not None and v0 >= OPT.get('min_votes', 0) and SR.sig(states[c].commits[t0].pred_sql, db, ds) != w0:
                        early[c].append((t0, p0))
        fbn = [''] * n                                 # e247 --prev_result:基于上一轮答案的追问,给可靠共识 SQL 的执行结果
        if OPT.get('prev_result') and j > 0 and wsig is not None and (votes or 0) >= OPT.get('min_votes', 0) and \
                REFQ.search(dlg['interaction'][j]['utterance']):
            fbn = [result_note(psql, db, ds)] * n
        if any(early[c] for c in range(n)) or any(fbn): todo = sorted(set(todo) | {c for c in range(n) if early[c] or fbn[c]})
        for c in range(n):
            if (early[c] or fbn[c]) and out[c] and out[c][-1].get('turn_id') == j and out[c][-1].get('replayed'):
                out[c].pop(); states[c].commits.pop()      # 已按复用写入的本轮撤回,改为生成

        def gen(c):
            saved = swap_prev(states[c], psql, blocks[c]) if rep[c] else None
            saved_e = []
            for t0, p0 in early[c]:
                o = states[c].commits[t0]; q = o.carried_text or ''
                ms = list(re.finditer(r'(?im)^\s*SQL\s*:\s*.*$', q))
                states[c].commits[t0] = dataclasses.replace(o, pred_sql=p0, carried_text=(q[:ms[-1].start()] + 'SQL: ' + p0 + q[ms[-1].end():]) if ms else p0)
                saved_e.append((t0, o))
            try:
                return SR.gen_turn(chains[c], states[c], i, dlg, j, (('sql' if OPT.get('withhold_mode') == 'sql' else True) if wh[c] else False), fbn[c])
            finally:
                if saved is not None:                  # 恢复本链自己的上一轮记录(_run_turn 已追加本轮 commit)
                    states[c].commits[-2] = saved
                for t0, o in saved_e: states[c].commits[t0] = o
        res = dict(zip(todo, ex.map(gen, todo))) if todo else {}
        for c in todo:
            t = res[c]; t['consensus_replaced'] = rep[c]; t['pool_votes'] = votes; t['replayed'] = False; t['withheld'] = wh[c]; t['repair_wb'] = wb[c]
            out[c].append(t)
            if t['pred_sql'] != chains[c]['orig'].get((did, j), {}).get('pred_sql') or rep[c] or wh[c]: dev_[c] = True
        if OPT.get('lesson') and j > 0:                 # e240:本轮处于少数的链带经验(或随机经验)重生成,新答案参与投票并写入历史
            cur = [out[c][-1]['pred_sql'] for c in range(n)]
            w2, _, _, s2 = majority(cur, db, ds)
            mino = [c for c in range(n) if w2 is not None and s2[c] != w2]
            def regen(c):
                states[c].commits.pop()
                blk = lesson_block(c, states[c], dlg, j)
                saved = swap_prev(states[c], psql, blocks[c]) if rep[c] else None
                try:
                    return SR.gen_turn(chains[c], states[c], i, dlg, j, False, blk)
                finally:
                    if saved is not None: states[c].commits[-2] = saved
            for c, t in zip(mino, ex.map(regen, mino)):
                t['consensus_replaced'] = rep[c]; t['pool_votes'] = votes; t['replayed'] = False; t['minority_regen'] = True
                out[c][-1] = t; dev_[c] = True
    return out


def main():
    ap = argparse.ArgumentParser(); ap.add_argument('split'); ap.add_argument('--check', type=int, default=0)
    ap.add_argument('--mode', default='replace', choices=['replace', 'none', 'final']); ap.add_argument('--hint', default=''); ap.add_argument('--minority_lesson', default=''); ap.add_argument('--placebo', action='store_true'); ap.add_argument('--min_votes', type=int, default=0); ap.add_argument('--style', default='sql', choices=['sql', 'sqlonly', 'block']); ap.add_argument('--all_turns', action='store_true'); ap.add_argument('--prev_result', action='store_true'); ap.add_argument('--pool_replace', default=''); ap.add_argument('--tag', default='e237d'); ap.add_argument('--workers', type=int, default=10); ap.add_argument('--force', action='store_true'); ap.add_argument('--withhold_theta', type=int, default=0); ap.add_argument('--withhold_mode', default='full', choices=['full', 'sql']); ap.add_argument('--repair_writeback', action='store_true'); ap.add_argument('--force_chains', default='')   # e256:全链每轮生成(新模型无原始轨迹)
    A = ap.parse_args()
    OPT.update(force_chains=tuple(int(x) for x in A.force_chains.split(',') if x), repair_writeback=A.repair_writeback, withhold_theta=A.withhold_theta, withhold_mode=A.withhold_mode, lesson=A.minority_lesson, placebo=A.placebo, min_votes=A.min_votes, style=A.style, all_turns=A.all_turns, prev_result=A.prev_result)
    if A.pool_replace:                                 # e247:如 5=e139_e007(去掉 A7)
        POOL[A.split] = list(POOL[A.split])
        for kv in A.pool_replace.split(','): k_, v_ = kv.split('='); POOL[A.split][int(k_)] = v_
        POOL[A.split] = [r for r in POOL[A.split] if r != 'NONE']          # e289:值 NONE = 去掉该槽(池变为 7 链)
    SR.POOL[A.split] = POOL[A.split]
    if A.hint:
        HINT.update({(str(x['dialog_id']), int(x['turn_id'])): x['sql'] for x in map(json.loads, open(A.hint, encoding='utf-8'))})
    chains, dlgs = SR.setup(A.split)
    inner = ThreadPoolExecutor(max_workers=8 * A.workers)
    if A.check:                                        # mode=none 时应逐字复现原运行
        same = tot = 0
        for i in range(A.check):
            o = run_dialog(chains, i, dlgs[i], inner, A.mode, force=True)
            for c, ts in enumerate(o):
                for t in ts:
                    tot += 1; same += t['pred_sql'] == chains[c]['orig'][(str(i), t['turn_id'])]['pred_sql']
        print(f'核对 {A.check} 段:逐字相同 {same}/{tot}'); return
    writers = []
    for ch in chains:
        rd = f'src/runs/{A.tag}_{ch["run"]}' + ('_none' if A.mode == 'none' else ''); os.makedirs(rd, exist_ok=True)
        ch['cfg'].run_name = os.path.basename(rd); writers.append(TraceWriter(rd))
    todo = [i for i in range(len(dlgs)) if not all(w.is_done(str(i)) for w in writers)]
    print(f'{A.split} {A.mode}:待跑 {len(todo)} / {len(dlgs)} 段', flush=True)
    lk = threading.Lock(); cnt = [0]

    def one(i):
        out = run_dialog(chains, i, dlgs[i], inner, A.mode, force=A.force)
        for c, w in enumerate(writers):
            for t in out[c]: w.write_turn(t)
            w.finish_dialog(str(i), out[c])
        with lk:
            cnt[0] += 1
            if cnt[0] % 20 == 0: print(f'  {cnt[0]}/{len(todo)}', flush=True)
    with ThreadPoolExecutor(max_workers=A.workers) as ex:
        list(ex.map(one, todo))
    print('完成', flush=True)


if __name__ == '__main__':
    main()
