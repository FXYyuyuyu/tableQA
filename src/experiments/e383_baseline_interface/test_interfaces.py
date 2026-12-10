import os,sqlite3,tempfile,unittest
from pathlib import Path
from mtsql.schema.scoped_values import snap_literals_scoped,snap_with_evidence
from mtsql.schema.value_index import build_value_map,snap_literals
from mtsql.gen.parser import structured_postprocess,coe_postprocess
from mtsql.gen.output_envelope import unwrap_transport_sql
class Interfaces(unittest.TestCase):
 def setUp(self):
  self.tmp=tempfile.TemporaryDirectory();self.db=Path(self.tmp.name)/'db.sqlite';c=sqlite3.connect(self.db)
  c.executescript('CREATE TABLE drivers(id INTEGER, driverRef TEXT, forename TEXT, code TEXT); CREATE TABLE other(id INTEGER, forename TEXT); CREATE TABLE ambiguous(v TEXT);')
  c.executemany('INSERT INTO drivers VALUES(?,?,?,?)',[(1,'lewis','Jackie','AAA'),(2,'hamilton','Lewis','HAM'),(3,'obrien',"O’Brien",'OBR')]);c.execute("INSERT INTO other VALUES(1,'lewis')");c.executemany('INSERT INTO ambiguous VALUES(?)',[('X',),('x',)]);c.commit();c.close()
 def tearDown(self):self.tmp.cleanup()
 def test_exact_cross_column_preserved(self):
  q="SELECT * FROM drivers WHERE forename = 'Lewis'";self.assertEqual(snap_literals(q,build_value_map(str(self.db))),q)
 def test_column_case_and_reverse_equality(self):
  for q in ["SELECT * FROM drivers d WHERE d.forename='lewis'","SELECT * FROM drivers d WHERE 'lewis'=d.forename"]:self.assertIn("'Lewis'",snap_literals_scoped(q,self.db))
 def test_in_and_no_text_reformat(self):
  q="SELECT  d.id\nFROM drivers d WHERE code IN ('ham', 'aaa')";self.assertEqual(snap_literals_scoped(q,self.db),q.replace("'ham'","'HAM'").replace("'aaa'","'AAA'"))
 def test_ambiguous_unqualified(self):
  q="SELECT d.id FROM drivers d JOIN other o ON d.id=o.id WHERE forename='lewis'";self.assertEqual(snap_literals_scoped(q,self.db),q)
 def test_ambiguous_values_and_exact(self):
  q="SELECT * FROM ambiguous WHERE v='x'";self.assertEqual(snap_literals_scoped(q,self.db),q)
 def test_derived_cte_and_functions_abstain(self):
  for q in ["WITH d AS (SELECT * FROM drivers) SELECT * FROM d WHERE forename='lewis'","SELECT * FROM (SELECT * FROM drivers) d WHERE d.forename='lewis'","SELECT * FROM drivers WHERE lower(forename)='lewis'"]:self.assertEqual(snap_literals_scoped(q,self.db),q)
 def test_select_literal_and_quoted_identifiers_preserved(self):
  q='SELECT \'lewis\', "forename" FROM drivers';self.assertEqual(snap_literals_scoped(q,self.db),q)
 def test_nested_local_scope(self):
  q="SELECT * FROM drivers WHERE id IN (SELECT id FROM other WHERE forename='LEWIS')";self.assertEqual(snap_literals_scoped(q,self.db),q.replace("'LEWIS'","'lewis'"))
 def test_sql_whole_and_envelope(self):
  response='STATE: {}\nSQL: SELECT * FROM drivers;</query>'
  self.assertEqual(structured_postprocess(response,self.db),'SELECT * FROM drivers');self.assertEqual(coe_postprocess(response,0,self.db),'SELECT * FROM drivers')
 def test_invalid_body_not_salvaged(self):
  for q in ['SELECT * FROM drivers WHERE id IN (SELECT;</query>','SELECT * FROM drivers WHERE;</query>','SELECT * FROM drivers; DELETE FROM drivers;</query>']:self.assertEqual(structured_postprocess('SQL: '+q,self.db),'')
 def test_envelope_literals_comments_preserved(self):
  for q in ["SELECT '</query>' FROM drivers",'SELECT * FROM drivers -- </query>','SELECT * FROM drivers /* </query>']:self.assertEqual(unwrap_transport_sql(q),q)
 def test_legacy_explicit_only(self):
  q="SELECT * FROM drivers WHERE forename='Lewis'";os.environ['MTSQL_VALUE_SNAP_POLICY']='legacy'
  try:self.assertEqual(snap_literals(q,build_value_map(str(self.db))),q.replace("'Lewis'","'lewis'"))
  finally:os.environ.pop('MTSQL_VALUE_SNAP_POLICY')
 def test_malformed_sql_abstains(self):
  q="SELECT * FROM drivers WHERE forename='unfinished"
  self.assertEqual(snap_literals_scoped(q,self.db),q)
 def test_missing_dialogue_cannot_score(self):
  from mtsql.pipeline.trace import TraceWriter
  w=TraceWriter(str(Path(self.tmp.name)/'traces'));dialogs=[dict(database_id='db',interaction=[dict(utterance='q')])]
  with self.assertRaises(RuntimeError):w.assert_complete(dialogs)
  row=dict(dialog_id='0',turn_id=0,n_turns=1,db_id='db',question='q',pred_sql='')
  w.finish_dialog('0',[row]);w.assert_complete(dialogs)
  with self.assertRaises(RuntimeError):w.assert_complete([dict(database_id='wrong',interaction=[dict(utterance='q')])])
if __name__=='__main__':unittest.main()
