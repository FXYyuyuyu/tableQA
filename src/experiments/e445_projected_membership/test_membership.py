from pathlib import Path
import sqlite3
import tempfile
import unittest
from membership import matches,proposal,vocabulary

class ProjectedValueTest(unittest.TestCase):
    def setUp(self):
        self.tmp=tempfile.TemporaryDirectory()
        self.db=Path(self.tmp.name)/'demo.sqlite'
        self.vocab=vocabulary(dict(table_names_original=['book'],column_names_original=[[0,'category'],[0,'title'],[0,'author']],
                                    column_names=[[0,'category'],[0,'title'],[0,'author']]))
        with sqlite3.connect(self.db) as db:
            db.executescript("CREATE TABLE book(title TEXT, author TEXT, category TEXT); INSERT INTO book VALUES "
                             "('A','Lee','history'),('B','Smith','history'),('C','Lee','art'),('D','Ray','science');")
        self.old="SELECT DISTINCT category FROM book WHERE author='Lee'"
        self.raw="SELECT title FROM book b WHERE b.author='Lee'"
        self.point=matches('Which books belong to those categories?',self.vocab)

    def tearDown(self):
        self.tmp.cleanup()

    def test_different_entities_can_share_a_displayed_value(self):
        alt=proposal(self.old,self.raw,self.point,self.vocab,self.db)
        self.assertEqual(alt['phrase'],'those categories')
        with sqlite3.connect(self.db) as db:
            self.assertEqual(sorted(db.execute(self.raw)),[('A',),('C',)])
            self.assertEqual(sorted(db.execute(alt['proposal'])),[('A',),('B',),('C',)])

    def test_added_filter_and_other_referent_abstain(self):
        self.assertIsNone(proposal(self.old,self.raw+" AND b.title='A'",self.point,self.vocab,self.db))
        self.assertIsNone(proposal(self.old,self.raw,matches('Which of those authors?',self.vocab),self.vocab,self.db))
        self.assertIsNone(proposal(self.old,self.raw,matches('Which of them?',self.vocab),self.vocab,self.db))

    def test_multicolumn_and_aggregate_abstain(self):
        for q in [self.old.replace('DISTINCT category','category, author'),self.old.replace('DISTINCT category','COUNT(*)')]:
            self.assertIsNone(proposal(q,self.raw,self.point,self.vocab,self.db))

if __name__=='__main__':
    unittest.main()
