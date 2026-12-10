#!/usr/bin/env python3
"""e200 / e201:新程式链在 e198 错误轮(SEL 池有解数票错 / GEN 多数链错)上按成分差类别的答对数,对照现役各链与 A7。
类别(自动成分差):投影(投影列多 / 少 / 不同、SELECT 多聚合)、条件 / 取值(条件少 / 多 / 改)、继承(继承丢失 / 多余)、表(表多 / 少)、GROUP/HAVING、集合 / 嵌套。
用法:python by_category.py 链1,链2(train 运行名)"""
import json, os, sys
from collections import Counter, defaultdict
sys.path[:0] = [os.getcwd(), 'src', 'src/experiments/e193_baserate', 'src/experiments/e187_answer_type', 'src/experiments/e149_oracle_anatomy',
                'src/experiments/e164_flip_band', 'src/experiments/e147_train_mirror', 'src/experiments/e184_sync_gate']
import labels as LB

CAT = {'投影': {'投影列多', '投影列少', '投影列不同', 'SELECT 多聚合'}, '条件/取值': {'条件少', '条件多', '条件改(值/运算)'},
       '继承': {'继承丢失', '继承多余'}, '表': {'表多', '表少'}, 'GROUP/HAVING': {'GROUP 差', 'HAVING 差'}, '集合/嵌套': {'集合运算差', '嵌套差', '集合运算内部差'}}
POOL = {'e055首轮池': 'e147_e055fp', '两步规划': 'e147_plan2', '编辑式': 'e147_edit', 'O·e170槽': 'e170_shapefirst_vhfollow', 'e005': 'e147_e005',
        'e007': 'e147_e007', '链式改写v2': 'e147_chainrw_v2', '编辑词表': 'e147_compedit'}


def main():
    new = sys.argv[1].split(',')
    fn = 'src/experiments/e193_baserate/nd_labels_train.json'; ND = json.load(open(fn))
    runs = new + ['e179_opfirst_a7']
    miss = [r for r in runs if f'{r}|0|0' not in ND]
    if miss: ND.update(LB.build('train', miss)); json.dump(ND, open(fn, 'w'))
    C = [json.loads(l) for l in open('src/experiments/e198_error_driven/cases_train.jsonl', encoding='utf-8')]
    cols = list(POOL) + ['A7'] + new
    run_of = lambda n: n if n in POOL else ('e179_opfirst_a7' if n == 'A7' else n)   # 现役链标签按池内名存
    lab = lambda n, k: ND.get(f'{run_of(n)}|{k[0]}|{k[1]}', False)
    for t in ('SEL', 'GEN'):
        S = [c for c in C if c['type'] == t]
        print(f'\n## {t}({len(S)} 轮):各链在该类错误轮上答对数')
        print(f'   {"类别":<12}{"轮":>4}' + ''.join(f'{c[:8]:>10}' for c in cols))
        for cat, ds in list(CAT.items()) + [('全部', None)]:
            ss = [c for c in S if ds is None or set(c['diff']) & ds]
            print(f'   {cat:<12}{len(ss):>4}' + ''.join(f'{sum(lab(n, tuple(c["key"])) for c in ss):>10}' for n in cols))


if __name__ == '__main__':
    main()
