import unittest,copy
from history import intervene,replace_sql
from mtsql.state.dialogue import DialogueState
from mtsql.state.sql_state import extract
class HistoryTest(unittest.TestCase):
 def setup_state(self):
  s=DialogueState();s.commit(0,'q','SELECT 1','PRIVATE\nSQL: SELECT\n 1',extract('SELECT 1'));return s
 def test_sql_only_multiline(self):
  s=self.setup_state();w=copy.deepcopy(s.commits[0]);w.pred_sql='SELECT 2';w.carried_text='OTHER\nSQL: SELECT 2'
  old,did=intervene(s,'sql_prev',[w],0,1,3,False)
  self.assertTrue(did);self.assertEqual(s.commits[0].carried_text,'PRIVATE\nSQL: SELECT 2');self.assertEqual(old[0].pred_sql,'SELECT 1')
 def test_gate(self):
  s=self.setup_state();w=copy.deepcopy(s.commits[0]);w.pred_sql='SELECT 2'
  _,did=intervene(s,'gated_sql_prev',[w],0,1,3,False);self.assertFalse(did)
  _,did=intervene(s,'gated_sql_prev',[w],0,1,4,False);self.assertTrue(did)
 def test_shared(self):
  s=self.setup_state();w=copy.deepcopy(s.commits[0]);w.carried_text='WINNER'
  _,did=intervene(s,'shared_all',[w],0,1,2,False);self.assertEqual(s.commits[0].carried_text,'WINNER');self.assertTrue(did)
 def test_unknown_format(self):
  with self.assertRaises(ValueError):replace_sql('Ambiguous explanation','SELECT 2','SELECT 1')
if __name__=='__main__':unittest.main()
