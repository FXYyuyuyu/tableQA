import unittest
from rule import propose,grounded_comparison

class ProvenanceTests(unittest.TestCase):
    def setUp(self):
        self.previous=dict(sql="SELECT COUNT(*) FROM journalist WHERE Nationality = 'England' AND Years_working > 1",q='How many journalists from England have worked for over an year?')
    def test_replaced_value_with_collateral_filter_loss(self):
        p=propose("SELECT COUNT(*) FROM journalist WHERE Nationality='Wales'",'news_report','What about Wales?',self.previous)
        self.assertIsNotNone(p);self.assertIn('years_working > 1',p['evidence']['retained_predicate'])
    def test_scope_switch_and_changed_projection_rejected(self):
        self.assertIsNone(propose("SELECT Name FROM journalist WHERE Nationality='Wales'",'news_report','What about Wales?',self.previous))
        self.assertIsNone(propose("SELECT COUNT(*) FROM journalist WHERE Nationality='Wales'",'news_report','What about all journalists from Wales?',self.previous))
    def test_no_independent_source_or_different_direction(self):
        self.assertFalse(grounded_comparison('journalist.Years_working > 1','How many journalists from England?'))
        self.assertFalse(grounded_comparison('journalist.Years_working < 1',self.previous['q']))
    def test_multiple_missing_conditions_and_extra_conditions_rejected(self):
        prev=dict(self.previous,sql=self.previous['sql']+' AND Age > 30')
        self.assertIsNone(propose("SELECT COUNT(*) FROM journalist WHERE Nationality='Wales'",'news_report','What about Wales?',prev))
        self.assertIsNone(propose("SELECT COUNT(*) FROM journalist WHERE Nationality='Wales' AND Age > 30",'news_report','What about Wales?',self.previous))
    def test_grounding_does_not_infer_count_object(self):
        self.assertFalse(grounded_comparison('COUNT(*) > 1','more than one policy'))

if __name__=='__main__':unittest.main()
