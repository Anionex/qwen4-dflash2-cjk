from pathlib import Path
import sys
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'scripts'))
from acceptance_outputs import observe, replay
from common import token_hash


class Decoder:
    table = {1: '今天去北京。', 2: ' with some English words.', 3: '<think>', 4: '</think>',
             5: 'This is a long English sentence with eight different words.', 6: '�', 7: '�'}

    def decode(self, ids, skip_special_tokens=False):
        return ''.join(self.table[t] for t in ids).replace('��', '好')


class AcceptanceOutputsTests(unittest.TestCase):
    def test_language_follows_answer_across_modes_and_repeats(self):
        def record(ids):
            return dict(lang='zh', suite='original', elapsed_ns=200, output_ids=ids,
                        prompt_sha256='same', params={})
        runs = {m: {(i, t): record([1, 6, 7]) for i in ['a', 'b', 'c', 'd'] for t in (0, 1)}
                for m in ['original', 'candidate']}
        runs['candidate']['a', 1] = record([3, 5, 4, 1])
        runs['candidate']['b', 0] = record([5])
        rows, stats, unmarked, common = observe(runs, Decoder())
        self.assertEqual(unmarked, ['b', 'c', 'd'])
        self.assertEqual(common, ['c', 'd'])
        self.assertEqual(stats['candidate']['zh']['markers']['delimited'], 1)
        self.assertEqual(stats['candidate']['zh']['answer']['en'], 1)
        first = rows[0]
        self.assertEqual((first['han_pieces'], first['han_characters'], first['split_han']), (1, 6, 1))
        self.assertEqual(first['elapsed_ns'], 200)
        self.assertEqual(len(rows), 15)

    def test_mismatched_input_is_rejected(self):
        base = dict(lang='zh', suite='original', elapsed_ns=1, output_ids=[1], params={}, prompt_sha256='a')
        with self.assertRaises(ValueError):
            observe({'original': {('1', 0): base}, 'candidate': {('1', 0): dict(base, prompt_sha256='b')}}, Decoder())

    def test_public_labels_bind_original_digest_and_timing(self):
        row = dict(lang='zh', suite='public', elapsed_ns=99, output_ids=[1], prompt_sha256='same', params={})
        runs = {'original': {('a', 0): row}}
        labels = []
        observed = observe(runs, Decoder(), labels)
        row.update(output_ids=[77], output_sha256=token_hash([1]), output_encoding='comparison')
        with self.assertRaisesRegex(ValueError, 'encoded'):
            observe(runs, Decoder())
        self.assertEqual(observed, replay(runs, observed[0], labels))
        row['elapsed_ns'] += 1
        with self.assertRaises(AssertionError):
            replay(runs, observed[0], labels)
        row.update(elapsed_ns=99, output_sha256=token_hash([77]))
        with self.assertRaises(AssertionError):
            replay(runs, observed[0], labels)


if __name__ == '__main__':
    unittest.main()
