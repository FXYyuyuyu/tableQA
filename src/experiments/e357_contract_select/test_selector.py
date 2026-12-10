import copy,unittest
from unittest.mock import patch
from selector import Selector
class FakeS:
 @staticmethod
 def exq(sql,db):return {'sig':sql}
 @staticmethod
 def select(t,prune=False,use_route=False,info=None):
  if info is not None:info.update(groups={0:[0],1:[1]},win=0)
  return dict(t['cands'][0])
class SelectionContractTest(unittest.TestCase):
 def setUp(self):self.t={'did':'0','tid':0,'db':'x','q':'How many entities?','cands':[{'slot':0,'sql':'SELECT 1','ok':False},{'slot':6,'sql':'SELECT 2','ok':True}]}
 def test_existing_match_selected_original_indices_and_pool_preserved(self):
  original=copy.deepcopy(self.t);info={}
  with patch('selector.T.E.structural',return_value={'sql':'reference','proof':{}}),patch('selector.T.E.prove',side_effect=lambda s,p,*a:p),patch('selector.aligned',return_value={'SELECT 2'}),patch('selector.T.contract',side_effect=lambda s,*a:{'sql':s}):
   c=Selector(FakeS);selected=c.choose(self.t,info);self.assertEqual(selected['sql'],'SELECT 2');self.assertEqual(info['groups'][info['win']],[1]);self.assertEqual(self.t,original);self.assertEqual(c.ledger['0']['sql'],'SELECT 2')
 def test_no_existing_match_preserves_original_choice(self):
  with patch('selector.T.E.structural',return_value={'sql':'reference','proof':{}}),patch('selector.T.E.prove',side_effect=lambda s,p,*a:p),patch('selector.aligned',return_value=set()),patch('selector.T.contract',return_value=None):
   self.assertEqual(Selector(FakeS).choose(self.t)['sql'],'SELECT 1')
if __name__=='__main__':unittest.main()
