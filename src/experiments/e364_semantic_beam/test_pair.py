import unittest
from generate import parse_pair,carried
class PairTests(unittest.TestCase):
    def test_final_fields_not_thought_queries(self):
        p=parse_pair('<think>SQL: SELECT wrong</think>\nA_PARENT: NONE\nA_INTENT: x\nA_SQL: SELECT 1\nB_PARENT: NONE\nB_INTENT: y\nB_SQL: SELECT 2\nSEMANTIC_DIFFERENCE: values')
        self.assertEqual(p['A']['raw_sql'],'SELECT 1');self.assertEqual(p['B']['raw_sql'],'SELECT 2')
    def test_no_sql_abstention_is_not_a_fake_query(self):
        p=parse_pair('A_SQL: NONE\nB_SQL: NONE');self.assertFalse(p['A']['raw_sql']);self.assertFalse(p['B']['raw_sql'])
    def test_both_own_states_carried_without_teacher(self):
        p={t:dict(parent='NONE',intent=t,sql='SELECT '+str(i)) for i,t in enumerate(['A','B'])};text=carried(p)
        self.assertIn('TRACK_A_SQL: SELECT 0',text);self.assertIn('TRACK_B_SQL: SELECT 1',text)
    def test_identifier_closing_backtick_not_stripped(self):
        p=parse_pair('A_SQL: SELECT name FROM `users`\nB_SQL: SELECT 1')
        self.assertEqual(p['A']['raw_sql'],'SELECT name FROM `users`')
    def test_sql_language_fences_removed_without_truncation(self):
        p=parse_pair('A_SQL: ```sql\nSELECT 1\n```\nB_SQL: ```sqlite\nSELECT 2\n```')
        self.assertEqual(p['A']['raw_sql'],'SELECT 1');self.assertEqual(p['B']['raw_sql'],'SELECT 2')
if __name__=='__main__':unittest.main()
