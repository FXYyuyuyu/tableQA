import hashlib,json,tempfile,unittest
from pathlib import Path
from unittest.mock import patch
import publish_bank as P

class BankGateTests(unittest.TestCase):
    def fixture(self,h,change=False):
        source=dict(case_id='x',db='other',bucket=['sparc','all_wrong','first'],q='q',gold='SELECT 1',previous_questions=[],dataset='sparc')
        parsed=dict(status='SUPPORTED_ERROR',mistake='m',cause='c',lesson='l',applies_when='a');draft=dict(case_id='x',stages={m:dict(parsed=parsed) for m in ['single','pool']})
        review=dict(entries=[dict(case_id='x',approve=True,draft_sha256=P.sha(draft),family='scope',reason='verified source')])
        if change:draft['stages']['pool']['parsed']['lesson']='unreviewed change'
        (h/'source_cases.jsonl').write_text(json.dumps(source)+'\n');(h/'resource_drafts.jsonl').write_text(json.dumps(draft)+'\n');(h/'resource_review.json').write_text(json.dumps(review));(h/'demo_drop_union.json').write_text('[]')
    def test_insufficient_sources_do_not_publish(self):
        with tempfile.TemporaryDirectory() as d:
            h=Path(d);self.fixture(h)
            with patch.object(P,'H',h),self.assertRaisesRegex(AssertionError,'Resource gate failed'):P.main()
            self.assertFalse((h/'bank_manifest.json').exists());self.assertFalse((h/'bank_pool.jsonl').exists())
    def test_changed_reviewed_content_is_rejected(self):
        with tempfile.TemporaryDirectory() as d:
            h=Path(d);self.fixture(h,change=True)
            with patch.object(P,'H',h),self.assertRaisesRegex(AssertionError,'Reviewed draft changed'):P.main()

if __name__=='__main__':unittest.main()
