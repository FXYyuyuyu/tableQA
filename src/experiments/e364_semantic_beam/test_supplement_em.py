"""Complete reporting integration without real labels or repository writes."""
import copy,json,pickle,sys,tempfile,types,unittest
from pathlib import Path
from unittest.mock import patch
import supplement_em as M


class SupplementTests(unittest.TestCase):
    def test_all_arms_get_em_without_changing_primary_results(self):
        class Selector:
            def __init__(self):self._E={}
            def set_ctx(self,table):pass
            def select(self,t,**_):return t['cands'][0]
        class Pool:
            def __init__(self,*_,**__):pass
            def __enter__(self):return self
            def __exit__(self,*_):pass
            def map(self,function,values,**_):return map(function,values)
        def metrics(T,flags):return dict(qm=100*sum(flags)/len(flags),im=100*all(flags),n=len(flags),n_dialogues=1)
        row=dict(did='0',tid=0,gold='SELECT 1',db='fixture',cands=[dict(slot=k,sql='SELECT 1',raw='SELECT 1',ok=True,r4=False) for k in range(7)])
        fake=types.SimpleNamespace(load_frozen=lambda:{ds:dict(BASE=[copy.deepcopy(row)],S=Selector()) for ds in ['sparc','cosql']},metrics=metrics,B=types.SimpleNamespace(init_worker=lambda:None),save_cache=lambda p,c:p.write_bytes(pickle.dumps(c)))
        with tempfile.TemporaryDirectory() as directory:
            home=Path(directory);cache={};report=dict(datasets={},gates=dict(append2=dict(pass_gate=False)),dev_position=None)
            tracks={t:dict(sql='SELECT 1') for t in ['A','B']}
            for ds in ['sparc','cosql']:
                (home/f'dialogs_{ds}.jsonl').write_text(json.dumps(dict(did='0',turns=[dict(tid=0,arms={m:dict(tracks=tracks) for m in ['control','semantic']})]))+'\n')
                cache[(ds,'SELECT 1','SELECT 1','fixture')]=dict(value=dict(sql='SELECT 1',r4=False,executions={},labels={'SELECT 1':{p:dict(ts=True,ex=True) for p in ['normal','extended']}}))
                primary=lambda:dict(ts=dict(qm=100.,im=100.),ex=dict(qm=100.,im=100.))
                names=[m+'_'+t for m in ['control','semantic'] for t in ['A','B']]
                out=dict(baseline=primary(),chains={n:primary() for n in names},single_add8={n:primary() for n in names},pools={m+'_'+p:dict(metrics=primary()) for m in ['control','semantic'] for p in ['append2','replace2_add8']},copies={p:[dict(slots=[0,3],metrics=primary())] for p in ['append2','replace2_add8']})
                report['datasets'][ds]={'normal':out}
            (home/'candidate_cache.pkl').write_bytes(pickle.dumps(cache));before=copy.deepcopy(report)
            with patch.object(M,'H',home),patch.object(M,'ProcessPoolExecutor',Pool),patch.object(M,'em_worker',lambda j:(j,dict(value=True,error=None))),patch.dict(sys.modules,{'evaluate':fake}):
                actual=M.supplement(report)
            self.assertEqual(actual['gates'],before['gates']);self.assertIsNone(actual['dev_position'])
            self.assertTrue(actual['auxiliary_em']['complete'])
            for ds,out in actual['datasets'].items():
                out=out['normal'];self.assertEqual(out['baseline']['ts'],before['datasets'][ds]['normal']['baseline']['ts'])
                self.assertEqual(out['chains']['semantic_B']['em']['im'],100.)
                self.assertEqual(out['pools']['semantic_append2']['metrics']['em']['delta_im'],0.)


if __name__=='__main__':unittest.main()
