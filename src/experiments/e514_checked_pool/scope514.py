import sys,json
from nextrepair514 import evaluate,HERE,ch
if __name__=='__main__':
    cohorts=[('prospective','prospective')] if 'prospective' in sys.argv else [('fresh','explore'),('confirm','confirm')]
    out=[]
    for folder,key in cohorts:
        records=ch.read((HERE/folder if key=='prospective' else HERE)/'continuation.json')
        out.extend(evaluate(HERE/folder,ch.read(HERE/f'strict_{key}.json'),records,scoped=True))
    target=HERE/'prospective' if cohorts[0][0]=='prospective' else HERE
    (target/'scope.json').write_text(json.dumps(out,indent=1))
