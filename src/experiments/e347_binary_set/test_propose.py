import sqlite3
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch
import propose as P
import rules


class BinaryRepairTest(unittest.TestCase):
    def setUp(self):
        self.tmp=tempfile.TemporaryDirectory();self.root=Path(self.tmp.name)
        p=self.root/'data/sparc/database/fixture';p.mkdir(parents=True)
        self.path=p/'fixture.sqlite'
        with sqlite3.connect(self.path) as c:
            c.executescript("CREATE TABLE entity(id INTEGER PRIMARY KEY,date TEXT);CREATE TABLE child(id INTEGER PRIMARY KEY,entity_id INT,category TEXT);"
                           "INSERT INTO entity VALUES(1,'same'),(2,'same'),(3,'same');"
                           "INSERT INTO child VALUES(1,1,'good'),(2,1,'bad'),(3,2,'good'),(4,2,'bad'),(5,3,'good'),(6,3,'good');")
        self.a=patch.object(rules,'ROOT',self.root);self.a.start()
        self.b=patch.object(P,'schema_fields',return_value=({'entity':{'id','date'},'child':{'id','entity_id','category'}},{'entity':{'id'},'child':{'id'}},[]));self.b.start()

    def tearDown(self):self.b.stop();self.a.stop();self.tmp.cleanup()

    def test_unprojected_key_preserves_duplicate_dates(self):
        old='SELECT e.date FROM entity e JOIN child c ON e.id=c.entity_id GROUP BY e.id HAVING COUNT(DISTINCT c.category)=2'
        p=P.structural(old,'fixture','Entities with both good and bad')
        self.assertEqual(p['encoding'],'key_intersection_then_entity_projection')
        with sqlite3.connect(self.path) as c:
            self.assertEqual(c.execute(old).fetchall(),[('same',),('same',)])
            self.assertEqual(c.execute(p['sql']).fetchall(),[('same',),('same',)])
            self.assertEqual(len(c.execute(old.replace('DISTINCT ','')).fetchall()),3)

    def test_projected_key_can_intersect_directly(self):
        old='SELECT e.id,e.date FROM entity e JOIN child c ON e.id=c.entity_id GROUP BY e.id HAVING COUNT(DISTINCT c.category)=2'
        p=P.structural(old,'fixture','Entities with both good and bad')
        self.assertEqual(p['encoding'],'projected_key_intersection')
        with sqlite3.connect(self.path) as c:self.assertEqual(c.execute(old).fetchall(),c.execute(p['sql']).fetchall())

    def test_ambiguous_domain_and_missing_intent_abstain(self):
        old='SELECT e.id FROM entity e JOIN child c ON e.id=c.entity_id GROUP BY e.id HAVING COUNT(DISTINCT c.category)=2'
        self.assertIsNone(P.structural(old,'fixture','Entities with two categories'))
        with sqlite3.connect(self.path) as c:c.execute("INSERT INTO child VALUES(7,3,'other')")
        self.assertIsNone(P.structural(old,'fixture','Entities with both good and bad'))


if __name__=='__main__':unittest.main()
