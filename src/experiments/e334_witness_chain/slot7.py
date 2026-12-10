#!/usr/bin/env python3
"""e334 步骤 13(零 GPU,train 镜像，静态换槽，不重跑同步):槽 7 替换候选筛选。
用法:slot7.py <sparc|cosql> <候选运行名...>;基准 = 现役池去槽 7(7 链),报告每个候选放进槽 7 相对空槽 / 相对原槽 7 的 Δ QM/IM(轮 赢/输，整段 赢/输)。
附：候选单链、候选错时与 7 链胜者同错率(去相关程度)、候选对而 7 链胜者错的轮数(可救头寸)。"""
import os, sys, json, signal, subprocess
os.environ.update(UGROUND='1', IXPREF='1', NOJ2='1', NOR4PREF='1')
sys.path.insert(0, 'src/experiments/e326_cosql_train_mirror')
from slot_swap import S, BASE, labeled
from repr_rule import metr

ds = sys.argv[1]; runs0, tag0 = BASE[ds]
if os.environ.get('RUNS'): runs0, tag0 = os.environ['RUNS'].split(','), os.environ['BTAG']   # 11-03:自定底池(8 个运行名)+ 缓存标签
A = labeled(ds, runs0, tag0)
sel = lambda T: [S.select(t, prune=False, use_route=False) for t in T]


K = int(os.environ.get('SLOT', 7))    # 11-02:SLOT=k(≠7)时为替换槽 k(底池槽 7 置空 = 7 链),报告相对 7 链


def put(T0, c7, k=7):
    T = json.loads(json.dumps(T0))
    for i, t in enumerate(T): t['cands'][k] = dict(slot=k, raw='', sql='', r4=False, ok=False) if c7 is None else dict(c7[i], slot=k)
    return S.set_ctx(T)


E = put(A, None); WE = sel(E); qe, ie, DE = metr(E, [w['ok'] for w in WE])
W8 = sel(A); q8, i8, D8 = metr(A, [w['ok'] for w in W8])


def cmp(W0, D0, q0, i0, b, D, q, im):
    w = sum(y['ok'] and not x['ok'] for x, y in zip(W0, b)); l = sum(x['ok'] and not y['ok'] for x, y in zip(W0, b))
    dw = sum(all(D[d]) and not all(D0[d]) for d in D0); dl = sum(all(D0[d]) and not all(D[d]) for d in D0)
    return f'{q-q0:+.2f}/{im-i0:+.2f}({w}/{l},{dw}/{dl})'


sig = lambda c, db: (S.exq(c['sql'], db) or {}).get('sig') if c['sql'] else None
print(f'{ds} train 8 链 {q8:.2f}/{i8:.2f};空槽 7 {qe:.2f}/{ie:.2f}(原槽 7 {runs0[7]} 留一 {cmp(WE, DE, qe, ie, W8, D8, q8, i8)} 相对空槽)', flush=True)
for r in sys.argv[2:]:
    # 预处理 + 判对放进独立进程组，超时(个别 SQL 卡死判对)整组杀掉并跳过
    pr = subprocess.Popen([sys.executable, '-c', f'import sys; sys.argv=["x"]; sys.path.insert(0, "src/experiments/e326_cosql_train_mirror"); '
                           f'from slot_swap import labeled; labeled("{ds}", ["{r}"] * 8, "e334_{r}")'], start_new_session=True,
                          stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    try: pr.wait(timeout=int(os.environ.get('TMO', 900)))
    except subprocess.TimeoutExpired:
        os.killpg(pr.pid, signal.SIGKILL); print(f'{r:34s} 跳过 判对超时', flush=True); continue
    try: c7 = [t['cands'][0] for t in labeled(ds, [r] * 8, 'e334_' + r)]
    except Exception as e: print(f'{r:34s} 跳过 {type(e).__name__}: {str(e)[:80]}', flush=True); continue
    B = put(A if K == 7 else E, c7, K); b = sel(B); q, im, D = metr(B, [x['ok'] for x in b])
    wr = [i for i, c in enumerate(c7) if not c['ok']]
    same = sum(sig(c7[i], A[i]['db']) is not None and sig(c7[i], A[i]['db']) == sig(WE[i], A[i]['db']) for i in wr) / max(1, len(wr))
    rescue = sum(c['ok'] and not w['ok'] for c, w in zip(c7, WE))
    print(f'{r:34s} 单链 {100*sum(c["ok"] for c in c7)/len(A):5.1f} 同错 {100*same:3.0f}% 可救 {rescue:3d} | 对空槽 {cmp(WE, DE, qe, ie, b, D, q, im)} | 对原 8 链 {cmp(W8, D8, q8, i8, b, D, q, im)}', flush=True)
