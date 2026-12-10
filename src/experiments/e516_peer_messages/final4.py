"""Run the same frozen e422 submission guard used for published K=7 predictions."""
import pickle,sys
from common516 import HERE,X,read,save
import importlib.util
spec=importlib.util.spec_from_file_location('original429',next(X.glob('e429*/replay.py')))
orig=importlib.util.module_from_spec(spec);spec.loader.exec_module(orig)
folder=HERE/'evaluation'
work=pickle.load(open(folder/'work_cache.pkl','rb'))
for ds in ('sparc','cosql'):
    inp=list(orig.rows('dev',ds));records=read(folder/f'paired_{ds}.json');out=[{} for _ in inp]
    for a in ('ind4','share4'):
        preds=orig.predictions(folder/f'pred_{ds}_{a}.sql',inp)
        state=None
        for i,(r,s,p) in enumerate(zip(inp,preds,records)):
            if not r['tid']:state=None
            new,state,_=orig.submit(r['q'],s,orig.ROOT/'data'/ds/'database'/r['db']/(r['db']+'.sqlite'),state)
            l=p['arms'][a]['final'] if new==s else work.get(('label',(ds,new or 'SELECT *',' '.join(r['gold'].strip('\t ;').split()),r['db'])),{}).get('value')
            if l is None:l=orig.scoring.label('dev',ds,r['db'],new,r['gold'])
            out[i][a]=dict(ts=bool(l['ts']),sql=new)
    save(HERE/f'final4_{ds}.json',out)
