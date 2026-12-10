#!/usr/bin/env python3
"""e326 步骤 1:获胜簇内代表的 TS 头寸(原库同结果、TS 不同)。四个缓存:CoSQL train(e326,自造测试库口径)、SParC train(e278 口径)、CoSQL dev、SParC dev(官方)。
报:代表 TS 错而胜簇内有 TS 对成员的轮数 / 只错这一轮的段;并按"代表 vs TS 对成员"的第一处写法差异(pair_pref.dtype)计数。"""
import json, os, sys
from collections import Counter, defaultdict
REPO = '/data/fxy/workspace/text2sql-multiturn-GPT'; os.chdir(REPO)
sys.path[:0] = [REPO, 'src', 'src/experiments/e273_select_train', 'src/experiments/e286_em_select']
import sel as S
from pair_pref import dtype


def load_sparc_train_ts():
    TS = json.load(open('src/experiments/e278_train_testsuite/ts_labels_train.json')); T = S.prepare('train')
    for t in T:
        for c in t['cands']: c['ok'] = bool(c['sql']) and bool(TS.get('\x1f'.join((c['sql'], t['gold'], t['db'])), 0))
    return T


CACHES = {'CoSQL train': lambda: json.load(open('src/experiments/e273_select_train/cache_train_e326ts_TS.json')),
          'SParC train': load_sparc_train_ts,
          'CoSQL dev': lambda: json.load(open('src/experiments/e273_select_train/cache_dev_e316cfz.json')),
          'SParC dev': lambda: json.load(open('src/experiments/e273_select_train/cache_dev_e313b.json'))}


def winners(t):
    box = {}
    def rep(cands, db):
        box['mem'] = cands; return max(cands, key=lambda c: (float(S.SIGN @ S.form(c['sql'])), -c['slot']))
    ch = S.select(t, prune=False, use_route=False, rep_mode=rep)
    return ch, box.get('mem', [ch])


if __name__ == '__main__':
    for nm, f in CACHES.items():
        T = f(); D = defaultdict(list); rows = []
        for t in T:
            ch, mem = winners(t); D[t['did']].append(ch['ok']); rows.append((t, ch, mem))
        nerr = Counter(did for did, v in D.items() for x in v if not x)
        gap = [(t, ch, mem) for t, ch, mem in rows if not ch['ok'] and any(m['ok'] for m in mem)]
        single = sum(nerr[t['did']] == 1 for t, ch, mem in gap)
        ty = Counter()
        for t, ch, mem in gap:
            ok = next(m for m in mem if m['ok']); d = dtype(ch['sql'], ok['sql']); ty[d if d else ('同特征', None)] += 1
        anyw = sum(1 for t, ch, mem in rows if not ch['ok'] and any(m['ok'] for m in mem) is False and any(c['ok'] for c in t['cands']))
        print(f'== {nm}: 轮 {len(T)} 段 {len(D)} | QM {100*sum(ch["ok"] for _, ch, _ in rows)/len(T):.2f} IM {100*sum(all(v) for v in D.values())/len(D):.2f} | '
              f'代表错而胜簇有对 {len(gap)} 轮(只错此轮的段 {single},IM 上限 +{100*single/len(D):.2f})| 胜簇无对而池有对 {anyw}')
        print('   第一处差异(代表侧 特征, 代表侧更多/为真):', ', '.join(f'{k}:{v}' for k, v in ty.most_common(10)))
