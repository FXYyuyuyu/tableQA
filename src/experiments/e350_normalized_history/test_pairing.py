import unittest
from generate import replace_sql,PairedClient,FeedbackState
class Client:
 def __init__(self):self.calls=[]
 def chat(self,messages,**kw):
  self.calls.append(kw)
  if len(self.calls)==1 and messages==['unfinished']:return '<think>SELECT x is a draft'
  return 'SQL: SELECT 1'
class PairingTest(unittest.TestCase):
 def test_replace_last_statement_preserves_explanation(self):
  self.assertEqual(replace_sql('SQL: old thought\nINTENT: rows\nSQL: SELECT 2','SELECT 3'),'SQL: old thought\nINTENT: rows\nSQL: SELECT 3')
 def test_identical_prompts_share_and_different_prompts_fork(self):
  c=Client();p=PairedClient(c);self.assertEqual(p.chat(['a']),p.chat(['a']));p.chat(['b']);self.assertEqual(len(c.calls),2);self.assertEqual(p.stats['shared_calls'],1)
 def test_unclosed_thought_does_not_pass_as_final_sql(self):
  c=Client();p=PairedClient(c);r=p.chat(['unfinished']);self.assertIn('DIRECT_FALLBACK',r);self.assertEqual(len(c.calls),2);self.assertEqual(c.calls[-1]['think'],False)
 def test_teacher_enters_sql_and_carried_response(self):
  s=FeedbackState();s.teacher=['SELECT 3'];s.commit(0,'q','SELECT 2','INTENT: q\nSQL: SELECT 2');self.assertEqual(s.commits[-1].pred_sql,'SELECT 3');self.assertIn('SQL: SELECT 3',s.interaction()[0]['query'])
if __name__=='__main__':unittest.main()
