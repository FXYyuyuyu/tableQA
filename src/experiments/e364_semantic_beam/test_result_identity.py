import itertools,unittest
from unittest.mock import Mock
from result_identity import identity_first
from eval.exec_eval import result_eq


class IdentityTests(unittest.TestCase):
    def test_wide_identity_does_not_enumerate_columns(self):
        legacy=Mock(side_effect=AssertionError('unnecessary permutation search'))
        rows=[tuple(range(24)),tuple(range(24)),tuple(reversed(range(24)))]
        self.assertTrue(identity_first(legacy)(rows,list(reversed(rows)),False))
        self.assertTrue(identity_first(legacy)(rows,rows,True))
        legacy.assert_not_called()

    def test_duplicates_and_order_are_not_discarded(self):
        legacy=Mock(return_value=False);compare=identity_first(legacy)
        self.assertFalse(compare([(1,),(1,),(2,)],[(1,),(2,),(2,)],False))
        self.assertFalse(compare([(1,),(2,)],[(2,),(1,)],True))
        self.assertEqual(legacy.call_count,2)

    def test_matches_legacy_on_small_exhaustive_results(self):
        compare=identity_first(result_eq)
        rows=list(itertools.product([None,0,'x'],repeat=2))
        results=[[]]+[[a] for a in rows]+[[a,b] for a in rows for b in rows]
        for a,b,ordered in itertools.product(results,results,[False,True]):
            self.assertEqual(compare(a,b,ordered),result_eq(a,b,ordered),(a,b,ordered))


if __name__=='__main__':unittest.main()
