"""Exercise complete-run diagnostics/publication in a disposable workspace."""
import copy,json,pickle,sys,tempfile,types,unittest
from pathlib import Path
from unittest.mock import patch
import finalize as F

class PublicationTest(unittest.TestCase):
    def test_full_report_and_hashes_without_real_workspace_writes(self):
        with tempfile.TemporaryDirectory() as directory:
            root=Path(directory);home=root/'src/experiments/e364_semantic_beam';home.mkdir(parents=True)
            (root/'docs').mkdir();(root/'docs/EXPERIMENT_LOG.md').write_text('temporary fixture\n')
            guard=root/'src/mtsql/gen/sql_guard.py';guard.parent.mkdir(parents=True);guard.write_text('# fixture\n')
            for name in ['PREREG.md','preparation.json','bank_reviewed.jsonl','demo_drop_union.json']:(home/name).write_text('{}\n')
            cache={};report=dict(datasets={},gates=dict(append2=dict(pass_gate=False),replace2_add8=dict(pass_gate=False)),dev_position=None)
            for ds in ['sparc','cosql']:
                rows=[dict(did='0',tid=i,db='fixture',gold='SELECT 1',q='question') for i in range(2)]
                p=root/f'src/experiments/e340_error_targeted/anat_{ds}_train.pkl';p.parent.mkdir(parents=True,exist_ok=True);p.write_bytes(pickle.dumps(dict(turns=rows)))
                d=root/f'data/{ds}';d.mkdir(parents=True);(d/'train.json').write_text('[]')
                turns=[]
                for i in range(2):
                    tracks={t:dict(sql='SELECT 1',parent='NONE' if not i else t,binding_proofs=[]) for t in ['A','B']}
                    turns.append(dict(tid=i,arms={m:dict(tracks=copy.deepcopy(tracks),direct_fallback=False) for m in ['control','semantic']}))
                (home/f'dialogs_{ds}.jsonl').write_text(json.dumps(dict(did='0',turns=turns,request_counts=dict(successful_calls=4)))+'\n')
                (home/f'cfg_{ds}.yaml').write_text('dataset: '+ds+'\n')
                cache[(ds,'SELECT 1','SELECT 1','fixture')]=dict(value=dict(sql='SELECT 1',labels={'SELECT 1':{k:dict(ts=True,ex=True) for k in ['normal','extended']}}),error=None)
                chains={m+'_'+t:dict(ts=dict(qm=100.,im=100.),ex=dict(qm=100.,im=100.),em=dict(qm=100.,im=100.),mean_error_phi=0.,mean_wrong_same_given_both_wrong_pct=0.,new_covered_turns=0) for m in ['control','semantic'] for t in ['A','B']}
                metrics={k:dict(qm=100.,im=100.,delta_qm=0.,delta_im=0.) for k in ['ts','ex','em']}
                pools={m+'_'+p:dict(metrics=copy.deepcopy(metrics),ts_changes=dict(turn_wins=0,turn_losses=0,dialogue_wins=0,dialogue_losses=0)) for m in ['control','semantic'] for p in ['append2','replace2_add8']}
                report['datasets'][ds]=dict(normal=dict(baseline=copy.deepcopy(metrics),chains=chains,pools=pools))
            (home/'candidate_cache.pkl').write_bytes(pickle.dumps(cache))
            mock_rule=types.SimpleNamespace(features=lambda *_:dict(safe=False))
            with patch.object(F,'H',home),patch.object(F,'R',root),patch.dict(sys.modules,{'rule':mock_rule}):
                completed=F.augment(report);F.publish(completed)
            self.assertEqual(completed['datasets']['sparc']['normal']['chains']['semantic_A']['followup_qm_ts'],100.)
            self.assertTrue(json.loads((home/'verification.json').read_text())['complete'])
            self.assertIn('semantic_replace2_add8',(home/'README.md').read_text())
            self.assertIn('e364 自动完成记录',(root/'docs/EXPERIMENT_LOG.md').read_text())

if __name__=='__main__':unittest.main()
