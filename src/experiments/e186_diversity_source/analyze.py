#!/usr/bin/env python3
"""e186(用户第 1、2、3 点,零 GPU)。
A 门控为什么降多样性:关门轮上,原答案 / 门控后答案与"其余 7 链多数答案"相同的比例;关门轮 对→错 / 错→对;
  门控池丢掉的覆盖(原池有正解、门控池无)具体是哪条链的哪类轮。
B 去耦合门控(只用链自身信号):上一轮执行报错 / 结果为空 / 会被 R1R2 修复改动 → 各链开火率、精度(上一轮确实错的比例)。
C 多样性来源:追问轮上两两链"上一轮答案相同 / 不同"时本轮不一致率;"只有少数链答对"的轮中,答对的链与多数派的上一轮答案是否相同;
  所有链上一轮答案都相同(历史一致)时,本轮的簇数、oracle、数票。"""
import json, os, sys
import numpy as np
from collections import Counter, defaultdict
from concurrent.futures import ProcessPoolExecutor
sys.path[:0] = [os.getcwd(), 'src', 'src/experiments/e149_oracle_anatomy', 'src/experiments/e164_flip_band', 'src/experiments/e147_train_mirror',
                'src/experiments/e184_sync_gate']
import anatomy as A
import flip_band as F
from diag import ORIG
from transform_probe import run


def main():
    for split in ('train', 'dev'):
        o = ORIG[split]; tag = 'e184' if split == 'train' else 'e184d'
        if split == 'train':
            F.VARIANTS = {f'G·{n}': (f'{tag}_g2_{o[n]}', n, None) for n in A.NM}
            F.VARIANTS['O·e170槽'] = ('e170_shapefirst_vhfollow', 'e057首轮池', None)
            keys, OK, SIG, FORM = F.load_train()
        else:
            F.VARIANTS = {f'G·{n}': ('x', n, f'{tag}_g2_{o[n]}') for n in A.NM}
            F.VARIANTS['O·e170槽'] = ('x', 'e057首轮池', 'e170d_shapefirst_vhfollow')
            keys, OK, SIG, FORM, _ = F.load_dev()
        base = ['O·e170槽' if n == 'e057首轮池' else n for n in A.NM]
        gate = {b: f'G·{n}' for b, n in zip(base, A.NM)}
        uk = [k for k in keys if k[1] > 0]
        ind = {}; raw = {}
        for b, n in zip(base, A.NM):
            for l in open(f'src/runs/{tag}_g2_{o[n]}/traces.jsonl', encoding='utf-8'):
                t = json.loads(l); kk = (str(t['dialog_id']), int(t['turn_id'])); ind[(b, kk)] = bool(t.get('independent'))
            for l in open(f'src/runs/{o[n]}/traces.jsonl', encoding='utf-8'):
                t = json.loads(l); kk = (str(t['dialog_id']), int(t['turn_id'])); raw[(b, kk)] = (t['pred_sql'] or '', t['db_id'])
        print(f'\n################ {split}')
        # ---- A
        def major_other(c, k, names, sig_of):
            cnt = Counter(sig_of(m, k) for m in names if m != c and sig_of(m, k) is not None)
            return cnt.most_common(1)[0][0] if cnt else None
        so = lambda m, k: SIG[(m, k)]
        sg = lambda m, k: SIG[(gate[m], k)] if m in gate else SIG[(m, k)]
        c = Counter()
        for b in base:
            for k in uk:
                if not ind.get((b, k)): continue
                mo = major_other(b, k, base, so); mg = major_other(b, k, base, sg)
                c['关门轮'] += 1
                c['原答案=其余多数'] += SIG[(b, k)] is not None and SIG[(b, k)] == mo
                c['门控答案=其余多数'] += SIG[(gate[b], k)] is not None and SIG[(gate[b], k)] == mg
                c['对→错'] += OK[(b, k)] and not OK[(gate[b], k)]; c['错→对'] += OK[(gate[b], k)] and not OK[(b, k)]
                c['原答对且原答案是唯一正解'] += OK[(b, k)] and not any(OK[(m, k)] for m in base if m != b)
        n_ = c['关门轮']
        print(f'## A 关门轮 {n_}:原答案 = 其余 7 链多数答案 {100*c["原答案=其余多数"]/n_:.1f}% → 门控后 {100*c["门控答案=其余多数"]/n_:.1f}%;'
              f'对→错 {c["对→错"]} / 错→对 {c["错→对"]};原答案是池中唯一正解 {c["原答对且原答案是唯一正解"]}')
        lost = [k for k in keys if any(OK[(b, k)] for b in base) and not any(OK[(gate[b], k)] for b in base)]
        gain = [k for k in keys if not any(OK[(b, k)] for b in base) and any(OK[(gate[b], k)] for b in base)]
        lc = Counter()
        for k in lost:
            for b in base:
                if OK[(b, k)]: lc['关门轮(本轮独立)' if ind.get((b, k)) else '偏离后的锚定轮']+= 1
        print(f'   覆盖:丢 {len(lost)} 轮 / 新增 {len(gain)} 轮;丢掉的正解来自 ' + ' / '.join(f'{a} {v}' for a, v in lc.items()))
        # ---- B 去耦合门控
        jobs = sorted(set(raw.values()))
        with ProcessPoolExecutor(max_workers=20) as ex: RR = dict(ex.map(run, jobs, chunksize=64))
        _, META, SQLrep, _ = A.load(split)
        print('## B 去耦合门控(只用本链上一轮自身信号):开火率 / 精度(上一轮确实错)')
        tot = Counter()
        for b, n in zip(base, A.NM):
            cc = Counter()
            for k in uk:
                p = (k[0], k[1] - 1)
                s, db = raw[(b, p)]; r = RR.get((s, db))
                rep_sql = SQLrep[(n, p)] if b == n else None
                sig_err = r is None; sig_emp = r is not None and len(r) == 0
                sig_rep = rep_sql is not None and ' '.join(rep_sql.split()).lower() != ' '.join(s.split()).lower()
                fire = sig_err or sig_emp or sig_rep
                cc['n'] += 1; cc['开火'] += fire; cc['开火·上轮错'] += fire and not OK[(b, p)]
                cc['报错'] += sig_err; cc['空'] += sig_emp; cc['修复改动'] += sig_rep
                cc['耦合门控关'] += ind.get((b, k), False)
            tot.update(cc)
            print(f'   {b[:10]:<10} 开火 {cc["开火"]:>3}({100*cc["开火"]/cc["n"]:4.1f}%,报错 {cc["报错"]} 空 {cc["空"]} 修复 {cc["修复改动"]}),'
                  f'精度 {100*cc["开火·上轮错"]/max(cc["开火"],1):.0f}%;对照 耦合门控关 {cc["耦合门控关"]}')
        print(f'   合计 开火 {tot["开火"]}({100*tot["开火"]/tot["n"]:.1f}%),精度 {100*tot["开火·上轮错"]/max(tot["开火"],1):.0f}%;耦合门控关 {tot["耦合门控关"]}')
        # ---- C 多样性来源
        same_dis = Counter()
        for k in uk:
            p = (k[0], k[1] - 1)
            for i, a in enumerate(base):
                for bb in base[i + 1:]:
                    if SIG[(a, k)] is None or SIG[(bb, k)] is None: continue
                    h = 'same' if SIG[(a, p)] is not None and SIG[(a, p)] == SIG[(bb, p)] else 'diff'
                    same_dis[(h, 'n')] += 1; same_dis[(h, 'dis')] += SIG[(a, k)] != SIG[(bb, k)]
        print(f'## C 两两链本轮不一致率:上一轮答案相同 {100*same_dis[("same","dis")]/same_dis[("same","n")]:.1f}%(对数 {same_dis[("same","n")]})'
              f' / 上一轮答案不同 {100*same_dis[("diff","dis")]/max(same_dis[("diff","n")],1):.1f}%(对数 {same_dis[("diff","n")]})')
        minority = Counter()
        for k in uk:
            p = (k[0], k[1] - 1)
            g = defaultdict(list)
            for b in base:
                if SIG[(b, k)] is not None: g[SIG[(b, k)]].append(b)
            if not g: continue
            win = max(g, key=lambda s: len(g[s]))
            right = [b for b in base if OK[(b, k)]]
            if not right or any(OK[(b, k)] for b in g[win]): continue
            wprev = Counter(SIG[(b, p)] for b in g[win]).most_common(1)[0][0]
            same_hist = any(SIG[(b, p)] == wprev for b in right)
            minority['少数派正解轮'] += 1; minority['正解链与多数派同历史' if same_hist else '正解链与多数派不同历史'] += 1
        print('   多数派错而少数链答对的轮:' + ' / '.join(f'{a} {v}' for a, v in minority.items()))
        cons = [k for k in uk if len({SIG[(b, (k[0], k[1] - 1))] for b in base}) == 1 and SIG[(base[0], (k[0], k[1] - 1))] is not None]
        if cons:
            ncl = np.mean([len({SIG[(b, k)] for b in base if SIG[(b, k)] is not None}) for k in cons])
            orc = 100 * np.mean([any(OK[(b, k)] for b in base) for k in cons])
            print(f'   全部链上一轮答案相同的追问轮 {len(cons)}({100*len(cons)/len(uk):.0f}%):本轮平均簇数 {ncl:.2f},oracle {orc:.1f}%,'
                  f'全链一致 {100*np.mean([len({SIG[(b, k)] for b in base}) == 1 for k in cons]):.0f}%')
        oth = [k for k in uk if k not in set(cons)]
        print(f'   其余追问轮 {len(oth)}:平均簇数 {np.mean([len({SIG[(b, k)] for b in base if SIG[(b, k)] is not None}) for k in oth]):.2f},'
              f'oracle {100*np.mean([any(OK[(b, k)] for b in base) for k in oth]):.1f}%')


if __name__ == '__main__':
    main()
