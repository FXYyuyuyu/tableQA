import unittest
from canonical import canonicalize, evidence

FIELDS={'a':{'id','name'},'b':{'aid','n'}}
FKS=[('b','aid','a','id')]
def c(s):return canonicalize(s,FIELDS,FKS)

class ScopeTests(unittest.TestCase):
    def test_alias_and_confirmed_inner_join_representation(self):
        a=c('SELECT x.name FROM a x JOIN b y ON x.id=y.aid WHERE y.n=3')
        b=c('SELECT a.name FROM b JOIN a ON b.n=3 WHERE b.aid=a.id')
        self.assertTrue(a['safe']);self.assertEqual(a['fingerprint'],b['fingerprint'])
    def test_scope_shadowing_and_correlation(self):
        a=c('SELECT x.name FROM a x WHERE x.id IN (SELECT y.aid FROM b y WHERE y.n=x.id)')
        self.assertTrue(a['safe']);self.assertEqual(a['correlated_columns'],1)
        self.assertIn('__outer1__a.id',a['scopes'][1]['conditions'][0])
    def test_self_join_is_not_collapsed(self):
        self.assertIn('self_join',c('SELECT x.name FROM a x JOIN a y ON x.id=y.id')['reasons'])
    def test_outer_join_and_ambiguous_columns_are_unsupported(self):
        self.assertFalse(c('SELECT a.name FROM a LEFT JOIN b ON a.id=b.aid')['safe'])
        self.assertFalse(canonicalize('SELECT id FROM a JOIN d ON a.id=d.id',{'a':{'id'},'d':{'id'}},[])['safe'])
    def test_literal_source_is_measurement_only(self):
        e=evidence(c("SELECT name FROM a WHERE name='Ford'"),'How about Honda?',['Show Ford'])
        self.assertTrue(e['flags']['has_history_only_literal']);self.assertNotIn('wrong',e['flags'])
    def test_different_conditions_and_set_scopes_remain_different(self):
        self.assertNotEqual(c('SELECT name FROM a WHERE id=1')['fingerprint'],c('SELECT name FROM a WHERE id=2')['fingerprint'])
        self.assertNotEqual(c('SELECT id FROM a EXCEPT SELECT aid FROM b')['fingerprint'],c('SELECT id FROM a INTERSECT SELECT aid FROM b')['fingerprint'])
    def test_offset_and_unhandled_select_clauses_cannot_collapse(self):
        self.assertNotEqual(c('SELECT name FROM a LIMIT 2 OFFSET 1')['fingerprint'],c('SELECT name FROM a LIMIT 2 OFFSET 3')['fingerprint'])
        self.assertFalse(c('WITH x AS (SELECT id FROM a) SELECT id FROM x')['safe'])

if __name__=='__main__':unittest.main()
