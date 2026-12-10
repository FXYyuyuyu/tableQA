#!/usr/bin/env python3
"""e209 零 GPU 分析(用户:随机翻转的轮有无特征 / 按检索相似度决定是否注入教训)。train 镜像集,官方口径标签。
(1) 不稳定度:同一结构化程式的 K 个提示变体(train 运行库)在每轮对错是否一致;经验链相对 e170 的 58/59 翻转是否集中在不稳定轮;
    不稳定轮的特征:T1 池胜出票数、轮深、e198 错误类别、问句长度。
(2) 无参数注入门控(1-近邻):检索库 = 失败轮(有反思)∪ 成功轮(T1 全对);当前轮的最近邻(他库,词元 Jaccard)是失败轮才注入。
    离线近似:开火轮用经验链输出、其余轮用 e170 输出,估计 改对 / 改错 与开火率(忽略历史变化)。"""
import json, os, re, sys
import numpy as np
from collections import Counter, defaultdict
sys.path[:0] = [os.getcwd(), 'src', 'src/experiments/e202_post_checks', 'src/experiments/e193_baserate']
import j5 as J
import labels as LB
from ask import items

VARIANTS = ['e147_e055fp', 'e147_e057fp', 'e160_shape_e055fp', 'e160_vh', 'e161_split', 'e160_both', 'e160_shape', 'e170_shapefirst_vhfollow',
            'e171_carry', 'e172_poolshape', 'e147_e005', 'e147_e007', 'e160_shape_e005', 'e160_shape_e007', 'e208_e170_lesson']


def main():
    d = J.build('train'); keys = d['keys']; P = d['P']; META = d['META']
    fn = 'src/experiments/e193_baserate/nd_labels_train.json'; ND = json.load(open(fn))
    miss = [r for r in VARIANTS if f'{r}|0|0' not in ND]
    if miss: ND.update(LB.build('train', miss)); json.dump(ND, open(fn, 'w'))
    lab = lambda r, k: ND[f'{r}|{k[0]}|{k[1]}']
    # (1) 不稳定度
    inst = {k: np.mean([lab(r, k) for r in VARIANTS[:-1]]) for k in keys}      # 不含经验链
    unstable = {k: 0 < inst[k] < 1 for k in keys}
    flips = [k for k in keys if lab('e170_shapefirst_vhfollow', k) != lab('e208_e170_lesson', k)]
    print(f'## (1) 14 个提示变体:每轮对错全一致的 {sum(not unstable[k] for k in keys)} 轮 / 不一致(不稳定){sum(unstable.values())} 轮')
    print(f'   经验链 vs e170 翻转 {len(flips)} 轮,其中落在不稳定轮 {sum(unstable[k] for k in flips)}({100*np.mean([unstable[k] for k in flips]):.0f}%);'
          f'不稳定轮占全部 {100*np.mean(list(unstable.values())):.0f}%')
    # 特征
    def winv(k):
        g = Counter(d['SIG'][(n, k)] for n in P if d['SIG'][(n, k)] is not None)
        return g.most_common(1)[0][1] if g else 0
    Q = {k: q for k, prev, q in items('train')}
    for name, ks in (('稳定轮', [k for k in keys if not unstable[k]]), ('不稳定轮', [k for k in keys if unstable[k]])):
        print(f'   {name} {len(ks)}:变体平均正确率 {100*np.mean([inst[k] for k in ks]):.0f}%;T1 胜出平均票 {np.mean([winv(k) for k in ks]):.2f};'
              f'追问占比 {100*np.mean([k[1] > 0 for k in ks]):.0f}%;平均轮深 {np.mean([k[1] for k in ks]):.2f};问句平均词数 {np.mean([len(Q[k].split()) for k in ks]):.1f}')
    C = {tuple(c['key']): c for c in (json.loads(l) for l in open('src/experiments/e198_error_driven/cases_train.jsonl', encoding='utf-8'))}
    cat = Counter(); cat_u = Counter()
    for k, c in C.items():
        for x in c['diff']:
            cat[x] += 1; cat_u[x] += unstable[k]
    print('   e198 错误轮各成分差中不稳定轮占比:' + ' / '.join(f'{x} {100*cat_u[x]/cat[x]:.0f}%' for x, _ in cat.most_common(8)))
    # (2) 1-近邻门控
    bank = [json.loads(l) for l in open('src/experiments/e208_reflection/bank.jsonl', encoding='utf-8')]
    bank = [b for b in bank if b.get('lesson')]
    fail_keys = {tuple(b['key']) for b in bank}
    tok = lambda s: set(re.findall(r'[a-z0-9]+', s.lower()))
    QQ = {k: (prev, q) for k, prev, q in items('train')}
    lib = []
    for k in keys:
        prev, q = QQ[k]; t = tok((prev[-1] if prev else '') + ' ' + q)
        if k in fail_keys: lib.append((k, META[k]['db'], t, 'F'))
        elif all(d['lab'](n, k) for n in P): lib.append((k, META[k]['db'], t, 'S'))
    fire = []
    for k in keys:
        prev, q = QQ[k]; t = tok((prev[-1] if prev else '') + ' ' + q); db = META[k]['db']
        best = max((x for x in lib if x[1] != db), key=lambda x: len(t & x[2]) / max(len(t | x[2]), 1))
        if best[3] == 'F': fire.append(k)
    w = sum(lab('e208_e170_lesson', k) and not lab('e170_shapefirst_vhfollow', k) for k in fire)
    l = sum(lab('e170_shapefirst_vhfollow', k) and not lab('e208_e170_lesson', k) for k in fire)
    print(f'## (2) 1-近邻门控:开火 {len(fire)} 轮({100*len(fire)/len(keys):.0f}%);离线近似(开火轮用经验链输出)改对 {w} / 改错 {l};'
          f'未开火轮上经验链的翻转(将被消除)改对 {sum(lab("e208_e170_lesson", k) and not lab("e170_shapefirst_vhfollow", k) for k in keys if k not in set(fire))} / '
          f'改错 {sum(lab("e170_shapefirst_vhfollow", k) and not lab("e208_e170_lesson", k) for k in keys if k not in set(fire))}')
    print(f'   开火轮中 e170 原本答错 {sum(not lab("e170_shapefirst_vhfollow", k) for k in fire)}({100*np.mean([not lab("e170_shapefirst_vhfollow", k) for k in fire]):.0f}%),'
          f'全体 e170 答错率 {100*np.mean([not lab("e170_shapefirst_vhfollow", k) for k in keys]):.0f}%')
    json.dump([list(k) for k in fire], open('src/experiments/e209_selective_lesson/fire_train.json', 'w'))


if __name__ == '__main__':
    main()
