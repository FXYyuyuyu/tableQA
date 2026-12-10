"""Dialogue-paired accounting across the entire split, including ungated turns."""
import json
from collections import defaultdict,Counter
from pathlib import Path
from math import comb

HERE=Path(__file__).resolve().parent
out=['# 单组件分歧的配对验收','',
     '| 面板 | 数据 | 触发/轮 | 三链 / 菜单 / 共享 IM-TS | 共享对菜单 QM 赢/输 | 共享对菜单 IM 赢/输 | 共享对三链 IM 赢/输 |',
     '|---|---|---:|---|---:|---:|---:|']
details={}
for panel in ('design','previous','native'):
    for ds in ('sparc','cosql'):
        f=HERE/f'{panel}_{ds}.json'
        if not f.exists():continue
        rows=json.loads(f.read_text())
        groups=defaultdict(list)
        for r in rows:groups[r['did']].append(r)
        im=[{k:all(r[k] for r in rs) for k in ('base','menu','peer')} for rs in groups.values()]
        def tally(data,a,b):
            return [sum(bool(r[a]) and not r[b] for r in data),sum(bool(r[b]) and not r[a] for r in data)]
        fmt=lambda seq:'/'.join(map(str,seq))
        w,l=tally(im,'peer','menu')
        dif=w+l
        p=min(1,2*sum(comb(dif,i) for i in range(min(w,l)+1))/2**dif)
        gate=[r for r in rows if r['trigger']]
        tag=f'{panel}-{ds}'
        details[tag]=dict(turns=len(rows),dialogues=len(im),eligible=len(gate),
            im_peer_menu=[w,l],im_exact_p=p, qm_peer_base=tally(rows,'peer','base'),
            qm_menu_base=tally(rows,'menu','base'),
            decisions={k:dict(Counter(r[k+'_choice'] for r in gate)) for k in ('peer','menu')},
            axis={k:dict(n=len(rs),peer_menu=tally(rs,'peer','menu')) for k in sorted({r['axis'] for r in gate})
                  for rs in [[r for r in gate if r['axis']==k]]},
            im_flips={k:[did for did,m in zip(groups,im) if m['peer']!=m[k]] for k in ('base','menu')})
        out.append('| '+' | '.join([panel,ds,fmt([len(gate),len(rows)]),
            ' / '.join(str(sum(r[k] for r in im)) for k in ('base','menu','peer'))+f'（共 {len(im)} 段）',
            fmt(tally(rows,'peer','menu')),fmt([w,l]),fmt(tally(im,'peer','base'))])+' |')
(HERE/'RESULTS.md').write_text('\n'.join(out)+'\n')
(HERE/'metrics.json').write_text(json.dumps(details,indent=2))
