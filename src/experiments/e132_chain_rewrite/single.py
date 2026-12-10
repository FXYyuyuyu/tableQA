#!/usr/bin/env python3
"""e132 单链:链式自足改写 vs 参照路线,按深度分层 + IM + 级联条件正确率。"""
import json
from collections import defaultdict
CH = json.load(open('src/experiments/reserve_pool/chan_eval.json', encoding='utf-8'))
R = [json.loads(l) for l in open('src/experiments/e081_contrastive/cache.jsonl', encoding='utf-8')]
N = len(R)
DLG = defaultdict(list)
for t, r in enumerate(R): DLG[str(r['dialog_id'])].append(t)
ts = lambda k, t: bool(CH[k]['ts'].get(str(t), False))
ROWS = [('真·裸基线 (e125a)', 'e125a_bare_think'), ('问题展开 (e118b)', 'e118b_rewrite'),
        ('编辑式 (e117b)', 'e117b_edit'), ('e057 首轮池 (最强单链)', 'e120_e057_fp_embed'),
        ('**A 链式自足改写**', 'e132a_chainrw'), ('**B 链式 + 上轮SQL**', 'e132b_chainrw_prevsql'),
        ('**C = B + 首轮池检索示例**', 'e133c_chainrw_demos'),
        ('**D = B + KEEP 清单**', 'e135a_chainrw_checklist'),
        ('e055 首轮池(原版,对照)', 'e115b_first_pool_form'),
        ('【确定性】B 链式+上轮SQL', 'e139_chainrw_b'), ('【确定性】e057首轮池', 'e138a_full_hist'),
        ('【确定性】e055首轮池', 'e139_e055fp'),
        ('【确定性】B + 改写示例', 'e141_chainrw_rwdemos'),
        ('【确定性】B + 改写示例v2(含难例)', 'e142_chainrw_bankv2'),
        ('e057 去think历史(e129)', 'e129b_e057fp_nothinkhist'), ('e057 保留最近一轮推理(e130)', 'e130a_e057fp_keeplast1')]
IDX = {'全量': list(range(N)), '首轮': [t for t in range(N) if R[t]['turn_id'] == 0],
       '追问轮': [t for t in range(N) if R[t]['turn_id'] > 0], '轮1': [t for t in range(N) if R[t]['turn_id'] == 1],
       '轮2': [t for t in range(N) if R[t]['turn_id'] == 2], '轮3+': [t for t in range(N) if R[t]['turn_id'] >= 3]}
print(f'{"路线":<24}' + ''.join(f'{k:>8}' for k in IDX) + f'{"IM-TS":>8}{"上轮对→本轮":>11}{"上轮错→本轮":>11}')
for nm, k in ROWS:
    if k not in CH: print(f'{nm:<24} (缺)'); continue
    acc = [100 * sum(ts(k, t) for t in v) / len(v) for v in IDX.values()]
    im = 100 * sum(all(ts(k, t) for t in v) for v in DLG.values()) / len(DLG)
    f = IDX['追问轮']
    a = [t for t in f if ts(k, t - 1)]; b = [t for t in f if not ts(k, t - 1)]
    pa = 100 * sum(ts(k, t) for t in a) / len(a); pb = 100 * sum(ts(k, t) for t in b) / len(b)
    print(f'{nm:<24}' + ''.join(f'{x:>8.2f}' for x in acc) + f'{im:>8.2f}{pa:>11.1f}{pb:>11.1f}')
