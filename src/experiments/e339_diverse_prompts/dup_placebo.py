#!/usr/bin/env python3
"""e339 对照:第 8 链 = 现有第 k 链的复制(纯加权,不引入任何新结果,无需生成)。
候选作第 8 链的收益若落在这个范围内,就不能归功于候选本身的不同。用法:dup_placebo.py <sparc|cosql> <train|dev>"""
import sys
ds, sp = sys.argv[1], sys.argv[2]
sys.argv = ['x', ds, sp]
src = open('src/experiments/e339_diverse_prompts/div_eval.py').read().split('for nm in names:')[0].replace("ds, sp = sys.argv[1], sys.argv[2]; names = sys.argv[3:]\nsys.argv = ['x', ds, sp]\n", "names = []\n")
exec(src, globals())
for k in range(7):
    c = [t['cands'][k] for t in BASE]
    print(f'  复制 P{k} 作第 8 链 {delta(build(c))}', flush=True)
