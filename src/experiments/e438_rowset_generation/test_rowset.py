"""Regression cases for multiplicity, upper bounds, predicate inheritance and resets."""
from pathlib import Path
import sqlite3
from tempfile import TemporaryDirectory
import unittest

from rowset import describe,compile_plan


class RowsetComposition(unittest.TestCase):
    def setUp(self):
        self.temp=TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.db=Path(self.temp.name)/'company.db'
        self.schema={'company':['Name','Sales','Profit']}
        con=sqlite3.connect(self.db)
        con.executescript("CREATE TABLE company(Name TEXT, Sales INTEGER, Profit INTEGER); INSERT INTO company VALUES ('X',300,9),('X',250,5),('Z',100,2);")
        con.commit()
        con.close()

    def run_plan(self,previous,question,op='rows',fields=(),where=None,order=()):
        rel=describe(previous,self.schema)
        packet=dict(op=op,fields=list(fields),where=where,order=list(order))
        return compile_plan(rel,packet,question,self.db)[0]

    def values(self,sql):
        con=sqlite3.connect(self.db)
        try:
            return con.execute(sql).fetchall()
        finally:
            con.close()

    def test_sort_and_count_preserve_membership(self):
        prior='SELECT Name FROM company WHERE Sales > 200'
        sorted_sql=self.run_plan(prior,'Sort them by profit.',order=[dict(field='company.Profit',direction='desc')])
        self.assertEqual(self.values(sorted_sql),[('X',),('X',)])
        count=self.run_plan(sorted_sql,'How many are in the list?',op='count')
        self.assertEqual(self.values(count),[(2,)])

    def test_count_preserves_cardinality_operators(self):
        for prior,n in [('SELECT DISTINCT Name FROM company WHERE Sales>200',1),
                        ('SELECT Name FROM company ORDER BY Sales DESC LIMIT 1 OFFSET 1',1),
                        ('SELECT Name,COUNT(*) FROM company GROUP BY Name',2)]:
            self.assertEqual(self.values(self.run_plan(prior,'How many of these?',op='count')),[(n,)])

    def test_counted_source_remains_filtered(self):
        sql=self.run_plan('SELECT COUNT(*) FROM company WHERE Sales>200','What are their names?',fields=['company.Name'])
        self.assertEqual(self.values(sql),[('X',),('X',)])

    def test_filter_respects_disjunction_and_lexical_evidence(self):
        prior="SELECT Name FROM company WHERE Name='X' OR Name='Z'"
        predicate=dict(field='company.Profit',cmp='gt',value=5)
        sql=self.run_plan(prior,'Of them, which have profit above 5?',where=predicate)
        self.assertEqual(self.values(sql),[('X',)])
        self.assertIsNone(self.run_plan(prior,'Of them, which have profit above 6?',where=predicate))

    def test_topk_cannot_be_refiltered_under_limit(self):
        self.assertIsNone(self.run_plan('SELECT Name FROM company ORDER BY Sales LIMIT 1','Sort them by profit.',order=[dict(field='company.Profit',direction='desc')]))

    def test_rejects_foreign_field_and_nonscope(self):
        self.assertIsNone(self.run_plan('SELECT Name FROM company','What are their names?',fields=['people.Name']))
        self.assertIsNone(describe('SELECT MAX(Sales) FROM company',self.schema))
        self.assertIsNone(describe('SELECT Name FROM company; SELECT Sales FROM company',self.schema))


if __name__=='__main__':
    unittest.main()
