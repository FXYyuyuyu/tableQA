#!/usr/bin/env python3
"""e331 步骤 3(零 GPU,用户第 2 点的可行性预检):等预算下把候选向早轮倾斜。
首轮不依赖历史 ⇒ train 镜像上已有的其他配置链的首轮输出就是"首轮多给的候选",可离线精确模拟首轮投票;
后续轮减链用现成候选离线删槽模拟(忽略同步历史随之改变的二阶效应)。
报：首轮 QM / 轮赢输;首轮翻对且其余轮本来全对的段(IM 增益下界)、翻错的段;后续轮删 k 条链的 QM / IM 损失。"""
import json, os, sys
from collections import defaultdict
REPO = '/data/fxy/workspace/text2sql-multiturn-GPT'; os.chdir(REPO)
sys.path.insert(0, 'src/experiments/e331_divergence_repair')
from diag import S, CACHES, labels, metr, load
from uncast import uncast

EXTRA = {'CoSQL train': ['e326t_plan1', 'e326t_editthink', 'e327t_anchor', 'e327t_plain', 'e327t_reldrv', 'e330c_none'],
         'SParC train': ['e318t_plan1', 'e326sp_editthink', 'e330s_none', 'e330s_none_sv']}


def first_sqls(run):
    return {str(t['dialog_id']): t['pred_sql'] or '' for t in map(json.loads, open(f'src/runs/{run}/traces.jsonl')) if t['turn_id'] == 0}


from diag import prep


if __name__ == '__main__':
    for nm, ex in EXTRA.items():
        T = load(nm); B = [S.select(t, prune=False, use_route=False) for t in T]; ok = [b['ok'] for b in B]
        q0, im0, D0 = metr(T, ok)
        F = {r: first_sqls(r) for r in ex}
        add = {}
        for i, t in enumerate(T):
            if t['tid'] != 0: continue
            add[i] = []
            for k, r in enumerate(ex):
                raw = F[r].get(t['did'], ''); s, r4 = prep(raw, t['db'])
                add[i].append(dict(slot=8 + k, raw=raw, sql=s, r4=r4))
        L = labels(nm, {(c['sql'], T[i]['gold'], T[i]['db']) for i, cs in add.items() for c in cs})
        for i, cs in add.items():
            for c in cs: c['ok'] = bool(c['sql']) and L.get((c['sql'], T[i]['gold'], T[i]['db']), False)
        single = {r: 100 * sum(cs[k]['ok'] for cs in add.values()) / len(add) for k, r in enumerate(ex)}
        base8 = [100 * sum(T[i]['cands'][k]['ok'] for i in add) / len(add) for k in range(8)]
        print(f'===== {nm}:首轮 {len(add)} | 现役 QM {q0:.2f} IM {im0:.2f} | 首轮数票 {100*sum(ok[i] for i in add)/len(add):.2f} pass@8 {100*sum(any(c["ok"] for c in T[i]["cands"]) for i in add)/len(add):.2f}')
        print('  原 8 链首轮单链 ' + ' '.join(f'{x:.1f}' for x in base8) + ' | 额外链首轮 ' + ' '.join(f'{r} {v:.1f}' for r, v in single.items()), flush=True)
        for n in range(1, len(ex) + 1):
            T2 = json.loads(json.dumps(T))
            for i, cs in add.items(): T2[i]['cands'] = T2[i]['cands'] + [dict(c) for c in cs[:n]]
            T2 = S.set_ctx(T2); ok2 = list(ok)
            for i in add: ok2[i] = S.select(T2[i], prune=False, use_route=False)['ok']
            q, im, D = metr(T, ok2)
            w = sum(ok2[i] and not ok[i] for i in add); l = sum(ok[i] and not ok2[i] for i in add)
            dw = sum(all(o for _, o in D[d]) and not all(o for _, o in D0[d]) for d in D0); dl = sum(all(o for _, o in D0[d]) and not all(o for _, o in D[d]) for d in D0)
            po = 100 * sum(any(c['ok'] for c in T2[i]['cands']) for i in add) / len(add)
            print(f'  首轮 8+{n}:首轮数票 {100*sum(ok2[i] for i in add)/len(add):.2f}(轮 {w}/{l})pass@{8+n} {po:.2f} | 全局 QM {q:.2f} IM {im:.2f}(Δ {q-q0:+.2f}/{im-im0:+.2f},段 {dw}/{dl},未计级联)', flush=True)
        # 后续轮减链：按 train 单链(全轮)由弱到强删 k 条，只在 tid ≥ t0 的轮删
        allc = [100 * sum(t['cands'][k]['ok'] for t in T) / len(T) for k in range(8)]
        order = sorted(range(8), key=lambda k: allc[k])
        for t0 in (1, 2):
            for k in (1, 2, 3):
                drop = set(order[:k]); T3 = json.loads(json.dumps(T))
                for t in T3:
                    if t['tid'] >= t0: t['cands'] = [c for c in t['cands'] if c['slot'] not in drop]
                T3 = S.set_ctx(T3); ok3 = [S.select(t, prune=False, use_route=False)['ok'] for t in T3]
                q, im, D = metr(T, ok3)
                calls = sum(len(t['cands']) for t in T3) / sum(len(t['cands']) for t in T)
                print(f'  第 {t0} 轮起删最弱 {k} 条(槽 {sorted(drop)}):QM {q:.2f} IM {im:.2f}(Δ {q-q0:+.2f}/{im-im0:+.2f})调用比 {calls:.3f}', flush=True)
