import sqlite3
from pathlib import Path
import tempfile
import unittest
from evidence import Schema,make_delta,render


class EvidenceTest(unittest.TestCase):
    def setUp(self):
        self.tmp=tempfile.TemporaryDirectory()
        path=Path(self.tmp.name)/'test.sqlite'
        meta=dict(table_names_original=['person','visit'],
                  column_names_original=[[0,'id'],[0,'name'],[1,'id'],[1,'city']],
                  column_names=[[0,'id'],[0,'name'],[1,'id'],[1,'city']])
        with sqlite3.connect(path) as db:
            db.executescript("CREATE TABLE person(id INT,name TEXT); CREATE TABLE visit(id INT,city TEXT); "
                             "INSERT INTO person VALUES(1,'Jordan'); INSERT INTO visit VALUES(1,'Jordan'),(2,'Paris');")
        self.schema=Schema(meta,path)

    def tearDown(self):
        self.tmp.cleanup()

    def test_duplicate_cells_are_not_unique(self):
        d=make_delta(self.schema,'Who went to Jordan?','SELECT id FROM person',
                     [('P5',"SELECT id FROM visit WHERE city='Jordan'")],1)
        self.assertEqual(d['peer'],[])

    def test_literal_is_not_an_instruction_to_reuse_the_predicate(self):
        d=make_delta(self.schema,'Who went to Paris?','SELECT id FROM person',
                     [('P5',"SELECT id FROM visit WHERE city <> 'Paris'")],1)
        self.assertEqual(d['peer'],[('literal','Paris','visit.city','unique original-database column','P5')])
        note=render([d],'How many of them?', 'shared')
        self.assertNotIn('SELECT',note)
        self.assertNotIn('<>',note)
        self.assertNotIn('Paris',render([d],'How many of them?', 'own'))
        self.assertEqual(render([d],'Give a list of schools.', 'shared'),'')

    def test_no_vote_and_conflicting_bindings(self):
        q='Was Jordan the name or city?'
        a="SELECT id FROM visit WHERE city='Jordan'"
        b="SELECT id FROM person WHERE name='Jordan'"
        d=make_delta(self.schema,q,'SELECT id FROM person',[('P1',a),('P2',a),('P7',b)],2)
        self.assertFalse(any(f[0]=='literal' for f in d['peer']))
        self.assertNotIn('P2',str(d['peer']))

    def test_ambiguous_column_and_unknown_prior_value(self):
        q='Was it Dublin?'
        sql="SELECT id FROM person JOIN visit ON person.id=visit.id WHERE id='Dublin'"
        self.assertEqual(self.schema.snapshot(sql,q)[1],())
        self.assertEqual(self.schema.snapshot("SELECT id FROM visit WHERE city='Paris'",q)[1],())

    def test_aggregate_and_nested_boundaries(self):
        sql="SELECT name, count(*) FROM person WHERE id NOT IN (SELECT id FROM visit) GROUP BY name HAVING count(*)>1"
        shape,_=self.schema.snapshot(sql,'Names?')
        self.assertEqual(shape['group_keys'],['person.name'])
        self.assertEqual(shape['outputs'],[['column',['person.name']],['count',[]]])
        self.assertIn('nested query',shape['boundaries'])
        self.assertIn('negation',shape['boundaries'])
        self.assertIn('having',shape['outer_clauses'])
        self.assertIn('window',self.schema.snapshot('SELECT rank() OVER (ORDER BY id) FROM person','Rank?',)[0]['boundaries'])

    def test_only_latest_two_committed_turns(self):
        ds=[make_delta(self.schema,'Question','SELECT id FROM person',[],t) for t in (1,2,3)]
        self.assertNotIn('"turn":1',render(ds,'What about them?', 'shared'))
        self.assertEqual(render(ds,'What about them?', 'own'),render(ds,'What about them?', 'shared'))

if __name__=='__main__':
    unittest.main()
