from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import re,sys
H=Path(__file__).resolve().parent
sys.path.insert(0,str(H.parent/'e466_candidate_design'))
from generate_design import g
TEXT={'KEEP':'Exclude it because the earlier restriction still applies.','RESET':'It is eligible under the new request even though it fails the earlier restriction.'}
def assess(r):
    answers=[]
    for order in [('KEEP','RESET'),('RESET','KEEP')]:
        msg=[dict(role='system',content='Decide whether the last user request retains the filter identifying the previously requested records. Consider a record that fails that earlier filter, but satisfies any NEW selection criteria in the follow-up. Could it belong to the population the user wants considered now? Respond only with the letter A or B.'),
             dict(role='user',content='Earlier question: '+r['qs'][0]+'\nFollow-up: '+r['qs'][1]+'\nA. '+TEXT[order[0]]+'\nB. '+TEXT[order[1]])]
        key,packet=g.request('outside_record',msg,10,8017+int(r['did'])%2,H)
        match=re.fullmatch(r'\s*([AB])[.\s]*',packet['text'],re.I)
        answers.append(dict(request=key,decision=order['AB'.index(match[1].upper())] if match else None))
    return dict(section=r['section'],pair=r['pair'],did=r['did'],db=r['db'],qs=r['qs'],target=r['target'],votes=answers,
                decision=answers[0]['decision'] if answers[0]['decision']==answers[1]['decision'] else None)
if __name__=='__main__':
    out={}
    for ds in ('sparc','cosql'):
        records=g.read(H/f'scored_{ds}.json')
        with ThreadPoolExecutor(22) as pool:rows=list(pool.map(assess,records))
        g.write(H/f'boundary_{ds}.json',rows)
        out[ds]={}
        for sec in sorted({r['section'] for r in rows}):
            sub=[r for r in rows if r['section']==sec];groups=defaultdict(list)
            for r in sub:
                if r['pair'] is not None:groups[r['pair']].append(r)
            out[ds][sec]=dict(counts={k:dict(n=sum(r['target']==k for r in sub),correct=sum(r['target']==r['decision']==k for r in sub),absent=sum(r['target']==k and r['decision'] is None for r in sub)) for k in TEXT},
                pairs=len(groups),both=sum(all(r['decision']==r['target'] for r in p) for p in groups.values()))
    g.write(H/'boundary_report.json',out)
