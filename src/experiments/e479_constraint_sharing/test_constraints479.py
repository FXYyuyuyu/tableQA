import unittest

from common479 import narrow_scope
from constraints479 import checks
from extended479 import entity_query,extended_checks


class ContractTest(unittest.TestCase):
    db=('sparc','flight_2')
    prior='SELECT Airline FROM airlines WHERE UID = 1'

    def test_exact_bound_predicate_and_subset(self):
        sql="SELECT a.Country FROM airlines AS a WHERE a.UID = 1"
        result=checks(*self.db,self.prior,sql)
        self.assertEqual((result['predicate'],result['membership']),('pass','pass'))

    def test_witness_for_omitted_predicate(self):
        result=checks(*self.db,self.prior,'SELECT Airline FROM airlines')
        self.assertTrue(result['missing_predicate'])
        self.assertEqual((result['predicate'],result['membership']),('fail','fail'))

    def test_empty_cannot_support_the_anchor(self):
        self.assertEqual(checks(*self.db,'SELECT Airline FROM airlines WHERE UID < 0',self.prior)['membership'],'unknown')
        self.assertEqual(checks(*self.db,self.prior,'SELECT Airline FROM airlines WHERE UID < 0')['membership'],'unknown')

    def test_expanded_membership_keeps_entity_grain(self):
        self.assertEqual(extended_checks(*self.db,self.prior,'SELECT COUNT(*) FROM airlines')['membership'],'fail')
        self.assertIsNone(entity_query(*self.db,'SELECT Airline FROM airlines ORDER BY Country LIMIT 1'))
        self.assertIsNotNone(entity_query(*self.db,'SELECT Airline FROM airlines ORDER BY UID LIMIT 1'))

    def test_only_explicit_scope(self):
        self.assertTrue(narrow_scope('Of those, what are their names?'))
        self.assertFalse(narrow_scope('Of those, instead show all the other flights.'))
        self.assertFalse(narrow_scope('Can you give their names?'))
        self.assertFalse(narrow_scope('Of those, give the price. | What are the green products?'))


if __name__=='__main__':
    unittest.main()
