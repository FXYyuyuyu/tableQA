"""Render paired ranking, ablation, and write-back-free attribution."""
from pathlib import Path
import json,collections
H=Path(__file__).resolve().parent
def read(s):return json.loads((H/s).read_text())
rows=[(sp,ds,r) for sp in ('train','dev') for ds in ('sparc','cosql') for r in read(f'{sp}_{ds}.json')]
gates=read('probe_flags.json');assert len(gates)==len(rows)
def fmt(v):return ' · '.join('/'.join(map(str,v[k])) for k in ('qm','im'))
def compare(seq):
    groups=collections.defaultdict(list);win=loss=0
    for r,a,b in seq:
        win+=b and not a;loss+=a and not b;groups[r['did']].append((a,b))
    im=[0,0]
    for g in groups.values():
        a,b=map(all,zip(*g))
        if a!=b:im[int(a)]+=1
    return dict(qm=[win,loss],im=im)
ls=['# e500 跨轮候选对比微调','','全量冻结七链及 e422 的实际提交，首问沿用基线。训练 SParC / CoSQL 共 3291 轮，开发集 2210 轮。用数据集内已有的 TS 标签评分，选择端只读当前与已发生的输入。所有簇内和簇间不同 SQL 均可竞争；保留正式提交本身与它的标签。每格为逐轮赢/输 · 整段赢/输。','','| 模型与裁决方式 | SParC 训练库外 | CoSQL 训练库外 | SParC dev | CoSQL dev |','|---|---|---|---|---|']
for arm,name,title in [('full','frozen_raw','冻结全文打分，直接取最大'),('full','head_cal','只微调打分头，校准弃权'),('full','lora_raw','全文末层 LoRA，直接取最大'),('full','lora_cal','全文末层 LoRA，校准弃权'),('diff','vote_cal','票数与摘要相同标志，校准弃权'),('noprobe','contrast_cal','局部差异对，不给扰动摘要'),('diff','contrast_cal','局部差异对，加扰动摘要'),('augnoprobe','contrast_cal','组件负例预训练，不给扰动摘要'),('augdiff','contrast_cal','组件负例预训练，加扰动摘要'),('augnoprobe','contrast_tie','固定同票，不给扰动摘要，有预训练'),('augdiff','contrast_tie','固定同票，给扰动摘要，有预训练')]:
    z=read('result_'+arm+'.json')['scores'][name]
    ls.append('| '+title+' | '+' | '.join(fmt(z['train' if 'train' in z and sp=='oof' else sp][ds]) for sp in ('oof','dev') for ds in ('sparc','cosql'))+' |')
ls+=['','## 训练与隔离','','按数据库名哈希划五折，同一数据库在两语料属于同折。每次用三折训练、一折定阈值、一折回放；最终用四折拟合、一折选阈值，开发库与训练库无交集。阈值按逐轮净收益、整段净收益、较少干预依次选择，允许全部弃权。开发集已经用于项目早期探索。','',
'本地 MiniLM 六层 384 维 cross-encoder，约 2271 万参数。rank-8 LoRA 更新最后一层 value 投影和线性打分头，训练 6528 个参数；显式两侧比较另学 5 个先验权重和 1 个缩放值。两台已运行推理服务的 GPU 各用剩余显存计算冻结编码，缓存 CLS 的逐头加权输入；小参数优化在 CPU 执行。该缓存支持末层 value LoRA 的 CLS 更新；以冻结六层模型的原始输出校验了近似半精度误差。固定种子，未扫 LoRA 层数或秩。','',
'全文对照以当前问句、历史与单条 SQL 打分。局部比较将公共 token 片段压缩为差异两侧，每个候选对交换顺序各编码一次，两次得分相减，加入支持票先验。证据包括原库结果摘要和每表按 rowid 去除约五分之一记录后的执行摘要；扰动库可能打破外键关系，单库实例不能证明用户意图。输入上限 192 tokens。候选结果相同的不同 SQL 仍保留。训练只使用候选间 TS 一对一错的对照，并按轮归一权重。相同支持票数允许簇内比较，也允许不同簇同票。','',
'增强集在训练金标 SQL 上从七槽或前轮提交移植投影、谓词、分组、HAVING、排序、截断或去重，一次只动一项。仅留下在原库或扰动库能执行并与金标产生可观测差异的子代，每轮最多一例。在每个拟合折内再按数据库过滤这些负例；预训练四轮，再以真实候选对微调八轮。扰动消融保留相同的负例和训练预算，只移去裁决输入的扰动结果。','',
'## 实际可区分的成对监督','','| 集合 | 原错池有解（轮） | 原对但有错候选（轮） | 可救候选对 | 可能误选的候选对 |','|---|---:|---:|---:|---:|']
for sp in ('train','dev'):
    for ds in ('sparc','cosql'):
        cnt=collections.Counter()
        for t,d,r in rows:
            if (t,d)!=(sp,ds):continue
            vs=[x for x in r['choices'][1:] if x['y']!=r['base']]
            if vs:cnt['round'+str(r['base'])]+=1;cnt['pair'+str(r['base'])]+=len(vs)
        ls.append('| '+ds+' '+sp+' | '+' | '.join(str(cnt[key]) for key in ('roundFalse','roundTrue','pairFalse','pairTrue'))+' |')
picks=read('aug_dev_picks.json')
ls+=['','## 被扰动显露的分歧与实际增量','','最终增强模型沿用校准选出的同票门。对每次已提议的切换，事后区分原库是否同结果、扰动是否出现新差异。下表进一步将该模型叠加到 e498 的冻结组合选择上，模型提出切换时优先采纳。无生成链被覆写。','','| dev | 对七链 | 仅接受原库同结果且扰动可分 | 叠加后相对 e498 组合 |','|---|---|---|---|']
for ds in ('sparc','cosql'):
    old=json.loads(next(H.parent.glob('e498*/result_'+ds+'.json')).read_text())['flips']['dev']
    prior={(x['did'],x['tid']):x['combined'] for x in old}
    tests=[[],[],[]]; flip=[]
    for i,(sp,d,r) in enumerate(rows):
        if sp!='dev' or d!=ds:continue
        j=picks.get(str(i),0);b=r['base'];new=r['choices'][j]['y'] if j else b;prev=prior.get((r['did'],r['tid']),b)
        gate=gates[i][j-1] if j else {};visible=gate.get('same') and gate.get('split')
        tests[0].append((r,b,new));tests[1].append((r,b,new if visible else b));tests[2].append((r,prev,new if j else prev))
        if new!=b:flip.append(dict(db=r['db'],did=r['did'],tid=r['tid'],q=r['q'],before=r['choices'][0]['sql'],after=r['choices'][j]['sql'],won=new,**gate))
    vals=list(map(compare,tests))
    formal=read('result_augdiff.json')['scores']['contrast_cal']['dev'][ds]
    assert all(vals[0][k]==formal[k] for k in ('qm','im'))
    ls.append('| '+ds+' | '+' | '.join(fmt(v) for v in vals)+' |')
    (H/f'flips_{ds}.json').write_text(json.dumps(flip,indent=1))
ls+=['','配套 JSON 保存数据库折阈值、原始不弃权的对照与病例。训练顺序为 build_pairs、encode、fit；差异输入用 diff、pairfit，增强用 augment、encode、pairfit，去扰动的匹配对照用 strip_probe。diagnose 与 probe_gate 生成最终病例分析所需数据，report 汇总。']
(H/'RESULTS.md').write_text('\n'.join(ls)+'\n')
