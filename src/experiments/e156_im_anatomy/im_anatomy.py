#!/usr/bin/env python3
"""e156 交互级(IM)缺口解剖(dev,零 GPU)。对象 = 现役部署 72.40 的逐轮提交 SQL(e154 复现的 pred_e154_X.sql)。

逐轮判对 = 官方 test-suite(ex_correct)。对每段对话:
  - 错几轮、错在哪一轮(首轮 / 中间 / 末轮);
  - 只错 1 轮的对话:那一轮池里(8 候选)有没有 TS 对的答案 ⇒ "改一轮就能拿下整段"的头寸;
  - 交互级 oracle:每一轮池里都有 TS 对的答案的对话比例;
  - 与 SOTA IM-TS 55.21 的差距需要多少段对话。
"""
import json, os, sys
from collections import Counter, defaultdict
from concurrent.futures import ProcessPoolExecutor
sys.path.insert(0, 'src/experiments/e149_oracle_anatomy')
import anatomy as A
from t2sql.genutil import ex_correct


def ts(a):
    s, g, db = a
    try: return bool(ex_correct(s, g, db))
    except Exception: return False


def main():
    keys, META, SQL, TSL = A.load('dev')
    R = [json.loads(l) for l in open('src/experiments/e081_contrastive/cache.jsonl', encoding='utf-8')]
    lines = [l.rstrip('\n') for l in open('src/experiments/e154_ts_hedge/out/pred_e154_X.sql', encoding='utf-8')]
    # 预测文件:按对话分块,块间空行;与 cache 的 (dialog_id, turn_id) 顺序对齐
    by = defaultdict(dict)
    for r in R: by[int(r['dialog_id'])][r['turn_id']] = None
    it = iter(lines); pred = {}
    for i in range(max(by) + 1):
        if i > 0: next(it)
        for j in sorted(by.get(i, {})): pred[(str(i), j)] = next(it)
    with ProcessPoolExecutor(max_workers=20) as ex:
        OK = dict(zip(keys, ex.map(ts, [(pred[k], META[k]['gold'], META[k]['db']) for k in keys], chunksize=8)))
    D = defaultdict(list)
    for k in keys: D[k[0]].append(k)
    nd = len(D); full = sum(all(OK[k] for k in ks) for ks in D.values())
    orc = {k: any(TSL[(n, k)] for n in A.NM) for k in keys}
    print(f'dev {len(keys)} 轮 / {nd} 段对话;逐轮 QM-TS {100*sum(OK.values())/len(keys):.2f};IM-TS {100*full/nd:.2f}')
    print(f'  交互级 oracle(每轮池里都有 TS 对答案)的对话 {100*sum(all(orc[k] for k in ks) for ks in D.values())/nd:.2f}%')
    need = int(round(0.5521 * nd)) - full
    print(f'  追平 SOTA IM-TS 55.21 需再拿下 {need} 段对话')
    wrong = Counter(sum(not OK[k] for k in ks) for ks in D.values())
    print('  失败对话按错轮数:' + ' / '.join(f'错 {w} 轮 {c} 段' for w, c in sorted(wrong.items()) if w > 0))
    one = [ks for ks in D.values() if sum(not OK[k] for k in ks) == 1]
    pos = Counter(); fix = 0; pos_fix = Counter()
    for ks in one:
        k = next(k for k in ks if not OK[k]); L = len(ks)
        p = '首轮' if k[1] == 0 else ('末轮' if k[1] == L - 1 else '中间')
        pos[p] += 1
        if orc[k]: fix += 1; pos_fix[p] += 1
    print(f'  只错 1 轮的对话 {len(one)} 段:错在 ' + ' / '.join(f'{p} {v}' for p, v in pos.most_common())
          + f';其中那一轮池里有 TS 对答案 {fix} 段(' + ' / '.join(f'{p} {v}' for p, v in pos_fix.most_common()) + ')')
    two = [ks for ks in D.values() if sum(not OK[k] for k in ks) == 2]
    fix2 = sum(all(orc[k] for k in ks if not OK[k]) for ks in two)
    print(f'  只错 2 轮的对话 {len(two)} 段:两轮池里都有答案 {fix2} 段')
    # 错轮是否连续(级联形态):第一处错之后是否全错
    casc = sum(1 for ks in D.values() if any(not OK[k] for k in ks)
               and all(not OK[k] for k in ks[[OK[k] for k in ks].index(False):]))
    print(f'  失败对话中"第一处错之后全错"的 {casc} 段(级联形态),占失败对话 {100*casc/max(nd-full,1):.0f}%')
    # 逐轮准确率按轮深
    for d in range(4):
        ks = [k for k in keys if min(k[1], 3) == d]
        print(f'    轮{d}{"+" if d==3 else ""}: {len(ks)} 轮 部署 {100*sum(OK[k] for k in ks)/len(ks):.1f}% / 池 oracle {100*sum(orc[k] for k in ks)/len(ks):.1f}%')
    json.dump({f'{k[0]}|{k[1]}': OK[k] for k in keys}, open('src/experiments/e156_im_anatomy/deploy_ts.json', 'w'))


if __name__ == '__main__':
    main()
