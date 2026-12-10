#!/usr/bin/env python3
"""按推理模式均衡计票(8B 部署池,离线,无拟合参数)。
预登记:主规则 A = 两组均衡(think 6 票 vs no-think 2 票,每组总权重相等 -> 整数权重 think 1 / no-think 3);
       次规则 B = 三组均衡(think+检索 5 / think+仅问句 1 / no-think 2 -> 整数权重 2 / 10 / 5)。
其余与部署一致:收空签名、执行报错排除、簇内列名多数票 + 形式规则。基线 = 部署收空版 71.40。"""
import json, os, re, sys
import numpy as np
from collections import defaultdict, Counter
sys.path.insert(0, os.getcwd()); sys.path.insert(0, 'src')
from t2sql import executor
from mtsql.common import bootstrap_paths
bootstrap_paths()

R = [json.loads(l) for l in open('src/experiments/e081_contrastive/cache.jsonl', encoding='utf-8')]
NAMES = [c['name'] for c in R[0]['cands']]
RET = {'e055_retr_k6', 'e054_retrieval', 'e056_retr_k8', 'e057_retr_embed', 'e020_think_iso_retrieval'}
NOTHINK = {'e005_full_qwen', 'e007_mult_qwen'}
WA = [3 if n in NOTHINK else 1 for n in NAMES]
WB = [5 if n in NOTHINK else (2 if n in RET else 10) for n in NAMES]
MODE = ['nothink' if n in NOTHINK else 'think' for n in NAMES]
SIGN = np.array([-1, 1, 1, -1, -1, 1], float)
_EX = {}


def ex_of(sql, db):
    k = (db, sql)
    if k not in _EX:
        e = executor.run(sql or '', db)
        _EX[k] = None if e.status != 'ok' else \
            (tuple(sorted(e.rows)), len(e.columns), tuple(c.lower() for c in e.columns))
    return _EX[k]


def form(s):
    s = ' ' + re.sub(r'\s+', ' ', (s or '').strip().lower()) + ' '
    return np.array([int(s.count('select') > 1), int('distinct' in s), int(s.count(' join ') >= 2),
                     int(bool(re.search(r'\bgroup by\b', s))),
                     int(bool(re.search(r'\b(count|sum|avg|min|max)\s*\(', s))),
                     int(bool(re.search(r'\bas t\d\b', s)))], float)


SIG, COL, FRM, TS = [], [], [], []
for r in R:
    db = r['db_id']; ss, cc, ff, tt = [], [], [], []
    for c in r['cands']:
        e = ex_of(c['sql'], db)
        ss.append(None if e is None else ((e[0], e[1]) if e[0] else ((), e[2])))
        cc.append(None if e is None else e[2]); ff.append(float(SIGN @ form(c['sql'])))
        tt.append(bool(c['ts']))
    SIG.append(ss); COL.append(cc); FRM.append(ff); TS.append(tt)
TSA = np.array(TS); N = len(R)
DLG = np.array([int(r['dialog_id']) for r in R])


def rep(mem, t):
    if len(mem) < 2: return min(mem)
    lv = [i for i in mem if COL[t][i] is not None]
    if len(lv) >= 2:
        cc = Counter(COL[t][i] for i in lv)
        top = max(cc.items(), key=lambda kv: kv[1])[0]
        lv = [i for i in lv if COL[t][i] == top]
    else: lv = mem
    return max(lv, key=lambda i: (FRM[t][i], -i))


def clusters(t):
    g = defaultdict(list)
    for i in range(8):
        if SIG[t][i] is not None: g[SIG[t][i]].append(i)
    return g


def pick(t, w=None):
    g = clusters(t)
    if not g: return 0, None
    if w is None:
        key = lambda s: (len(g[s]), -min(g[s]))
    else:
        key = lambda s: (sum(w[i] for i in g[s]), len(g[s]), -min(g[s]))
    s = max(g, key=key)
    return rep(g[s], t), s


def score(ok):
    d = defaultdict(list)
    for v, g in zip(ok, DLG): d[g].append(v)
    return 100 * ok.mean(), 100 * np.mean([all(v) for v in d.values()])


base = [pick(t) for t in range(N)]
OK0 = np.array([TS[t][base[t][0]] for t in range(N)])
q0, i0 = score(OK0)
print(f'基线(部署收空版,等权计票)QM-TS {q0:.2f}  IM-TS {i0:.2f}')

# ---------- 预筛:少数派正解轮里,正确簇与胜出簇的模式构成 ----------
minority = [t for t in range(N) if not OK0[t] and TSA[t].any()
            and not any(SIG[t][i] == base[t][1] and TS[t][i] for i in range(8))]
def nt_share(t, s):
    mem = clusters(t)[s]; return sum(MODE[i] == 'nothink' for i in mem) / len(mem)
wshare = np.mean([nt_share(t, base[t][1]) for t in minority])
cshare = np.mean([max(nt_share(t, SIG[t][i]) for i in range(8) if TS[t][i] and SIG[t][i] is not None)
                  for t in minority if any(TS[t][i] and SIG[t][i] is not None for i in range(8))])
print(f'\n预筛:正解在少数派簇的 {len(minority)} 轮中,no-think 在簇内的占比 —— 胜出簇 {100*wshare:.1f}% / 正确簇 {100*cshare:.1f}%'
      f'(池内 no-think 占 2/8 = 25.0%)')


def evaluate(name, w):
    res = [pick(t, w) for t in range(N)]
    OK = np.array([TS[t][res[t][0]] for t in range(N)])
    changed = [t for t in range(N) if res[t][1] != base[t][1]]
    fix = sum(1 for t in changed if OK[t] and not OK0[t])
    brk = sum(1 for t in changed if OK0[t] and not OK[t])
    q, im = score(OK)
    b = fix + brk
    chi2 = (abs(fix - brk) - 1) ** 2 / b if b else 0.0
    rng = np.random.default_rng(0); dl = np.unique(DLG); idx = {g: np.where(DLG == g)[0] for g in dl}
    diffs = []
    for _ in range(2000):
        s = rng.choice(dl, len(dl)); ii = np.concatenate([idx[g] for g in s])
        diffs.append(100 * (OK[ii].mean() - OK0[ii].mean()))
    diffs = np.array(diffs)
    print(f'\n  {name}')
    print(f'    改变胜出簇 {len(changed)} 轮:修好 {fix} / 改坏 {brk}  (决定性精度 {100*fix/max(b,1):.1f}%)')
    print(f'    QM-TS {q:.2f} ({q-q0:+.2f})  IM-TS {im:.2f} ({im-i0:+.2f})  McNemar χ²={chi2:.2f}')
    print(f'    按对话自助 2000 次:95%CI [{np.percentile(diffs,2.5):+.2f},{np.percentile(diffs,97.5):+.2f}]'
          f'  P(Δ>0)={100*(diffs>0).mean():.1f}%')
    return dict(name=name, changed=len(changed), fix=fix, brk=brk, qm=q, im=im, dq=q - q0, di=im - i0,
                chi2=chi2, ci=[float(np.percentile(diffs, 2.5)), float(np.percentile(diffs, 97.5))],
                p_pos=float((diffs > 0).mean()), changed_turns=changed)


print('\n=== 预登记规则 ===')
out = [evaluate('A 主规则:两组均衡(think 1 / no-think 3)', WA),
       evaluate('B 次规则:三组均衡(检索 2 / 仅问句 10 / no-think 5)', WB)]
json.dump(dict(base_qm=q0, base_im=i0, minority=len(minority), rules=out),
          open(os.path.join(os.path.dirname(__file__), 'mode_balance.json'), 'w'), ensure_ascii=False, indent=1)
