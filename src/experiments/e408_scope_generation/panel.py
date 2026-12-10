import os
import pickle
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
import hashlib
import re

from run_generate import OUT, SETS, read, write
from run_eval import dev, EXPS

FOLLOW=re.compile(r'\b(?:these|those|they|their|them|it|its|ones|same|instead|also|only|previous|how about|what about|such|which of)\b',re.I)


def main(output=OUT, full=False):
    import importlib.util
    path=EXPS/'e345_dev_fullstack/run.py'
    spec=importlib.util.spec_from_file_location('e408_panel_core',path)
    core=importlib.util.module_from_spec(spec)
    spec.loader.exec_module(core)
    import sel as S
    cache=pickle.loads((EXPS/'e396_dev_history/history/work_cache.pkl').read_bytes())
    for ds in SETS:
        rows=read(EXPS/'e273_select_train'/f'cache_dev_e335ng_{ds[0]}.json')
        formal=core.formal_candidates(ds,rows,S)
        eligible={False:[],True:[]}
        for t in formal:
            if t['tid'] and not FOLLOW.search(t['q']):
                continue
            g=Counter()
            for c in t['cands']:
                if not c['sql']:
                    continue
                packet=cache['execute',(c['sql'],t['db'])]
                assert not packet['error']
                if packet['value']:
                    g[packet['value']['sig']]+=1
            if len(g)>=2 and max(g.values())<=4:
                eligible[bool(t['tid'])].append([str(t['did']),t['tid']])
        selected=[]
        for follow,n in ((False,40),(True,80)):
            ordered = sorted(eligible[follow], key=lambda x: hashlib.sha256(f'e408|{ds}|{x}'.encode()).digest())
            selected.extend(ordered if full else ordered[:n])
        write(output/f'panel_{ds}.json',selected)
        print(ds,len(eligible[False]),len(eligible[True]),len(selected),flush=True)


if __name__=='__main__':
    main()
