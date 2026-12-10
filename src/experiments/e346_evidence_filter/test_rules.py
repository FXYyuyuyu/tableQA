import sqlite3
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch
import rules


class EvidenceRulesTest(unittest.TestCase):
    def setUp(self):
        self.tmp=tempfile.TemporaryDirectory();self.root=Path(self.tmp.name)
        p=self.root/'data/sparc/database/fixture';p.mkdir(parents=True)
        c=sqlite3.connect(p/'fixture.sqlite')
        c.executescript("CREATE TABLE student(id INTEGER PRIMARY KEY,name TEXT,class TEXT);"
                       "INSERT INTO student VALUES(1,'Alpine','A'),(2,'Alpha','B'),(3,'Beta','A');"
                       "CREATE TABLE enrol(student_id INT);INSERT INTO enrol VALUES(1),(NULL);"
                       "CREATE TABLE child(student_fk INT);INSERT INTO child VALUES(1);"
                       "CREATE TABLE event(id INT,date TEXT);INSERT INTO event VALUES(1,'2019-01-01'),(2,'2021-01-01');")
        c.close()
        fields={'student':{'id','name','class'},'enrol':{'student_id'},'child':{'student_fk'},'event':{'id','date'}}
        self.rootpatch=patch.object(rules,'ROOT',self.root);self.rootpatch.start()
        self.metapatch=patch.object(rules,'schema_fields',return_value=(fields,{'student':{'id'}},[('child','student_fk','student','id')]))
        self.metapatch.start()

    def tearDown(self):
        self.metapatch.stop();self.rootpatch.stop();self.tmp.cleanup()

    def test_null_poison_witness(self):
        sql='SELECT id FROM student WHERE id NOT IN (SELECT student_id FROM enrol)'
        p=rules.propose(sql,'fixture','Who is not enrolled?',0)['null_poison']
        self.assertEqual(p['before_rows'],0);self.assertEqual(p['after_rows'],2)

    def test_shadowed_column_uses_unique_fk(self):
        sql='SELECT id FROM student WHERE id NOT IN (SELECT id FROM child)'
        p=rules.propose(sql,'fixture','Who is not in the child records?',0)['shadowed_fk']
        self.assertEqual(p['after_rows'],2)
        self.assertIn('student_fk',p['sql'])

    def test_text_year_affinity(self):
        sql="SELECT id FROM event WHERE STRFTIME('%Y',date)>=2020"
        p=rules.propose(sql,'fixture','Show events since 2020',0)['text_year']
        self.assertEqual(p['before_rows'],2);self.assertEqual(p['after_rows'],1)
        self.assertNotIn('text_year',rules.propose("SELECT id FROM event WHERE STRFTIME('%Y',date)>='2020'",'fixture','Since 2020',0))

    def test_explicit_substring(self):
        p=rules.propose("SELECT name FROM student WHERE name LIKE 'Al'",'fixture',"Find names containing 'Al'",0)['substring']
        self.assertEqual(p['after_rows'],2)
        self.assertFalse(rules.propose("SELECT name FROM student WHERE name LIKE 'Al'",'fixture',"Find names starting with 'Al'",0))

    def test_only_sort_retains_grounded_scope(self):
        p=rules.propose('SELECT name FROM student ORDER BY name','fixture','Sort them by name',1,
                        "SELECT name FROM student WHERE class='A'",['Show students in class A'])['sort_scope']
        self.assertEqual(p['before_rows'],3);self.assertEqual(p['after_rows'],2)
        self.assertNotIn('sort_scope',rules.propose('SELECT name FROM student ORDER BY name','fixture','Only sort them by name',1,
                        "SELECT name FROM student WHERE class='A'",['Show students in class A']))

    def test_literal_swap_requires_unique_domain_and_copied_query(self):
        sql="SELECT id FROM student WHERE name='Alpine'"
        p=rules.propose(sql,'fixture','How about Alpha?',1,sql,['Show Alpine'])['literal_swap']
        self.assertIn("'Alpha'",p['sql'])
        self.assertNotIn('literal_swap',rules.propose(sql,'fixture','How about unknown?',1,sql,['Show Alpine']))
        self.assertNotIn('literal_swap',rules.propose(sql,'fixture','How about Alpha and Beta?',1,sql,['Show Alpine']))


if __name__=='__main__':unittest.main()
