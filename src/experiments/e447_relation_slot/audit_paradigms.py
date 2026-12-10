"""Which existing paths contribute beyond their nearest siblings? Full training mirrors."""
from collections import Counter,defaultdict
from pathlib import Path
import json,pickle,re
from sqlglot import exp,parse_one,errors
HERE=Path(__file__).resolve().parent
EXPS=HERE.parent
def read(p):return json.loads(p.read_text())
def main():
    arch=EXPS/'e392_history_factorial'
    cache=pickle.loads((arch/'candidate_cache.pkl').read_bytes())
    out={}
    for ds in ('sparc','cosql'):
        orig={r['did']:r for r in map(json.loads,(arch/f'dialogs_{ds}.jsonl').open())}
        labels=read(EXPS/'e448_cluster_scores'/f'calibration_{ds}.json')
        rows=read(EXPS/'e383_baseline_interface'/f'pool_{ds}_scoped_values.json')
        categories=defaultdict(list);pair=defaultdict(Counter);losses=[];dlg=defaultdict(list)
        for r,ref in zip(rows,labels):
            flags=ref['flags'];assert (r['did'],r['tid'])==(ref['did'],ref['tid'])
            seven=orig[r['did']]['turns'][r['tid']]['arms']['independent']['chains']
            sig=[]
            for k,c in enumerate(seven):
                v=cache[ds,c['pred_sql'],r['gold'],r['db']]['value'];sql=v['sql'];res=v['executions'].get(sql)
                assert sql==ref['sqls'][k]
                sig.append(res['sig'] if res else None)
            for k in range(7):
                for h in range(k+1,7):
                    a=pair[f'P{k+1}/P{h+1}'];a['turns']+=1
                    a['both_valid']+=sig[k] is not None and sig[h] is not None
                    a['agree']+=sig[k] is not None and sig[k]==sig[h]
                    a['both_wrong']+=not flags[k] and not flags[h]
            cats=['all','followup' if r['tid'] else 'first']
            try:s=parse_one(r['gold'],read='sqlite')
            except (ValueError,errors.SqlglotError):s=None
            if s is not None:
                if s.find(exp.Subquery) is not None:cats.append('nested')
                if s.find(exp.Group) is not None:cats.append('group')
                if s.find(exp.Having) is not None:cats.append('having')
            if r['tid'] and re.search(r'\b(those|these|them|their|among)\b',r['q'],re.I):cats.append('reference_word')
            for c in cats:categories[c].append(flags)
            dlg[r['did']].append(flags)
        for i in range(7):
            losses.append(sum(all(any(f) for f in group) and not all(any(f[:i]+f[i+1:]) for f in group) for group in dlg.values()))
        out[ds]=dict(pairwise=pair,dialogue_coverage_loss=losses,categories={c:dict(n=len(fs),
            correct=[sum(f[k] for f in fs) for k in range(7)],unique=[sum(f[k] and sum(f)==1 for f in fs) for k in range(7)],
            uncovered=sum(not any(f) for f in fs)) for c,fs in categories.items()})
    (HERE/'paradigm_audit.json').write_text(json.dumps(out,indent=2))
if __name__=='__main__':main()
