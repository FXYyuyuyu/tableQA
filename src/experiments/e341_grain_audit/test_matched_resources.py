import sys
import unittest
from pathlib import Path
from unittest.mock import patch

sys.path.insert(0,str(Path(__file__).resolve().parents[3]/'src'))
import matched_resources as m
from mtsql.planning.transition import _TLS


class MatchedResourcesTest(unittest.TestCase):
    def setUp(self):
        self.rows=[dict(db='source',prev_q=[],q='List customers',key=['a',0]),
                   dict(db='source',prev_q=['Who are customers?'],q='List customers',key=['b',1])]
        self.p=patch.object(m,'bank',return_value=self.rows)
        self.p.start()

    def tearDown(self):self.p.stop()

    def test_stage_and_db_exclusion(self):
        self.assertEqual([x['key'] for x in m.retrieve('target','','Show customers')],[['a',0]])
        self.assertEqual([x['key'] for x in m.retrieve('target','Find customers','Show customers')],[['b',1]])
        self.assertEqual(m.retrieve('source','','Show customers'),[])

    def test_boilerplate_does_not_force_examples(self):
        self.assertEqual(m.retrieve('target','','Show all names'),[])
        self.assertEqual(len(m.retrieve('target','','Show customers',3)),1)

    def test_existing_exclusion_is_honored(self):
        old=getattr(_TLS,'exclude_db',None)
        try:
            _TLS.exclude_db='source'
            self.assertEqual(m.retrieve('target','','Show customers'),[])
        finally:_TLS.exclude_db=old

    def test_fallback_is_exact(self):
        import mtsql.gen.structured as s
        old=s._lesson_block
        try:
            s._lesson_block=lambda *a,**kw:'original resource text\n'
            m.install()
            self.assertEqual(s._lesson_block('unused','target','','Show all names',3),'original resource text\n')
        finally:s._lesson_block=old


if __name__=='__main__':unittest.main()
