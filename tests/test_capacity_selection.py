import unittest
from research.capacity_design.online import guard, ranking


class LanguageProtectionTest(unittest.TestCase):
    def setUp(self):
        self.info = {}
        self.runs = {}
        for name in ('incoai', 'original', 'Fast', 'Safe'):
            self.info[name] = {'manifest_sha256': name, 'manifest': dict(draft_sha256=name, draft_config_sha256='c')}
            self.runs[name] = {(lang, t): dict(lang=lang, suite='s', elapsed_ns=1000, n=60, verify=20)
                               for lang in ('zh', 'ja', 'ko', 'en', 'code') for t in range(2)}
        for i in range(2):
            self.runs['Fast']['zh', i]['elapsed_ns'] = 500
        self.runs['Fast']['code', 0]['elapsed_ns'] = 1001

    def test_count_losses_before_score(self):
        names = ['Fast', 'Safe']
        self.assertEqual(guard(self.runs, names), {'Safe': [], 'Fast': ['code']})
        standard = ranking(self.info, self.runs, names, 12)
        self.assertEqual(standard['winner'], 'Fast')
        self.assertNotIn('guard', standard)
        protected = ranking(self.info, self.runs, names, 12, protect=True)
        self.assertEqual(protected['winner'], 'Safe')
        self.assertTrue(protected['guard']['all_preserved'])
        self.runs['Safe']['ja', 1]['elapsed_ns'] += 1
        failed = ranking(self.info, self.runs, names, 12, protect=True)
        self.assertFalse(failed['guard']['all_preserved'])
        self.assertEqual(failed['winner'], 'Fast')

    def test_pool_tokens_and_time_before_comparison(self):
        self.runs['Fast']['code', 1].update(n=63, elapsed_ns=1049)
        self.assertEqual(guard(self.runs, ['Fast']), {'Fast': []})
