import unittest
from census import shield_extract,normalized_literal


class LiteralIntegrityTest(unittest.TestCase):
    def test_whitespace_is_preserved_inside_string(self):
        s=shield_extract("SQL: SELECT name FROM t WHERE name = 'a  b';")
        self.assertIn("'a  b'",s)
        self.assertEqual(normalized_literal("'a  b'"),"'a b'")

    def test_operator_text_is_detected(self):
        s=shield_extract("<think>SELECT 'wrong'</think>\n```sql\nSELECT name FROM t WHERE name='LEFT JOIN <> ==';\n```")
        self.assertIn("'LEFT JOIN <> =='",s)
        self.assertNotIn('wrong',s)
        self.assertEqual(normalized_literal("'LEFT JOIN <> =='"),"'JOIN != ='")

    def test_escaped_quote_does_not_split(self):
        self.assertIn("'O''Brien  A'",shield_extract("SELECT name FROM t WHERE name='O''Brien  A'"))


if __name__=='__main__':unittest.main()
