import unittest
from trace_integrity import validate_completed_dialogues
class InferenceIntegrityTest(unittest.TestCase):
 def records(self,response,requests):return [{'did':'0','turns':[{'tid':0,'arms':{a:{'pred_sql':'','response':response,'requests':requests} for a in ['own','pool_raw','pool_norm']}}]}]
 def test_model_abstention_remains_a_real_prediction(self):validate_completed_dialogues(self.records('I cannot answer that question.',[{'shared':False}]))
 def test_missing_response_cannot_be_scored_as_wrong(self):
  with self.assertRaises(RuntimeError):validate_completed_dialogues(self.records('',[]))
if __name__=='__main__':unittest.main()
