import os
import sqlite3
import tempfile
import unittest
from pathlib import Path
from mtsql.gen.parser import structured_postprocess
from mtsql.gen.sql_guard import clean_sql,validate_sql


class GuardTests(unittest.TestCase):
    def setUp(self):
        self.tmp=tempfile.TemporaryDirectory();self.path=Path(self.tmp.name)/'db.sqlite'
        con=sqlite3.connect(self.path)
        con.executescript('CREATE TABLE users(id INTEGER PRIMARY KEY,name TEXT); CREATE TABLE reviews(id INTEGER PRIMARY KEY, user_id INTEGER REFERENCES users(id),score REAL); CREATE TABLE profiles(id INTEGER PRIMARY KEY REFERENCES users(id),note TEXT);')
        con.close()
    def tearDown(self):self.tmp.cleanup()
    def test_no_silent_quantifier_truncation(self):
        s='SELECT score FROM reviews WHERE score > ANY (SELECT score FROM reviews)'
        self.assertEqual(structured_postprocess('SQL: '+s,str(self.path)),'')
    def test_bare_boolean_from_model_is_not_globally_banned(self):
        self.assertTrue(validate_sql('SELECT score FROM reviews WHERE score',self.path).sql)
    def test_left_join_and_qualified_star_preserved(self):
        s='SELECT users.* FROM users LEFT JOIN reviews ON users.id=reviews.user_id'
        got=structured_postprocess('SQL: '+s,str(self.path))
        self.assertIn('LEFT JOIN',got);self.assertIn('users.*',got)
    def test_quoted_values_and_operator_text_preserved(self):
        s="SELECT name FROM users WHERE name = '  A == B <> C  '"
        self.assertIn("'  A == B <> C  '",structured_postprocess('SQL: '+s,str(self.path)))
    def test_fk_equal_inner_join_ambiguous_column_bound(self):
        s='SELECT id FROM users u JOIN profiles p ON u.id=p.id'
        self.assertFalse(validate_sql(s,self.path).sql)
        fixed=validate_sql(s,self.path,'fk')
        self.assertTrue(fixed.sql);self.assertEqual(len(fixed.repairs),1)
    def test_same_name_without_actual_fk_equality_abstains(self):
        s='SELECT id FROM users u JOIN reviews r ON u.id=r.user_id'
        self.assertFalse(validate_sql(s,self.path,'fk').sql)
    def test_outer_join_ambiguity_not_bound(self):
        self.assertFalse(validate_sql('SELECT id FROM users u LEFT JOIN profiles p ON u.id=p.id',self.path,'fk').sql)
    def test_nested_scope_binding(self):
        s='SELECT name FROM users WHERE id IN (SELECT id FROM users u JOIN profiles p ON u.id=p.id)'
        fixed=validate_sql(s,self.path,'fk');self.assertTrue(fixed.sql)
        self.assertIn('SELECT name FROM users WHERE id IN',fixed.sql)
    def test_or_join_condition_does_not_prove_equality(self):
        s='SELECT id FROM users u JOIN profiles p ON u.id=p.id OR u.name=p.note'
        self.assertFalse(validate_sql(s,self.path,'fk').sql)
    def test_statement_and_subquery_syntax_checked(self):
        self.assertFalse(validate_sql('SELECT name FROM users; DELETE FROM users',self.path).sql)
        self.assertFalse(validate_sql('SELECT name FROM users WHERE id IN (SELECT user_id FROM)',self.path).sql)
    def test_missing_database_is_unknown(self):
        with self.assertRaises(FileNotFoundError):validate_sql('SELECT 1',self.path.with_name('missing'))
    def test_comment_cleanup_preserves_string(self):
        self.assertEqual(clean_sql("SELECT '-- literal' -- comment\n FROM users"),"SELECT '-- literal' FROM users")
    def test_unclosed_thought_is_not_a_final_query(self):
        self.assertEqual(structured_postprocess('<think>I might use SQL: SELECT name FROM users',str(self.path)),'')
    def test_missing_train_testsuite_uses_original_schema(self):
        import shutil
        original=Path(self.tmp.name)/'data'/'sparc'/'database'/'x'/'x.sqlite'
        original.parent.mkdir(parents=True);shutil.copy2(self.path,original)
        requested=original.parents[2]/'database-testsuite'/'x'/'x.sqlite'
        self.assertEqual(structured_postprocess('SQL: SELECT name FROM users',str(requested)),'SELECT name FROM users')

if __name__=='__main__':unittest.main()
