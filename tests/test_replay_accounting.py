import itertools
import sys
import unittest
from collections import Counter
from pathlib import Path
from types import SimpleNamespace

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]/'research/capacity_design'))
from analyze_modules import split_contributions
from analyze_scale import folds, out_of_fold
from anchor_coverage import Coverage
from complement import best_path, calls
from full_pass import build, assign
from sparse_schedule import plans
from verification_credit import changes, suffix


class VerificationTests(unittest.TestCase):
    def test_all_small_replays(self):
        for n in range(1, 5):
            possible=list(itertools.product(*(range(min(3,n-i)+1) for i in range(n))))
            for x in possible:
                self.assertEqual(suffix(x)[0],calls(x))
                for y in possible:
                    diff=list(changes(x,y))
                    self.assertEqual(sum(v[-1] for v in diff),calls(x)-calls(y))
                    self.assertTrue(all(k!=l for _,k,l,_ in diff))
                    if n<=3:
                        exhaustive=min(calls(seq) for seq in itertools.product(*zip(x,y)))
                        self.assertEqual(best_path(np.array([x,y])),exhaustive)

    def test_correcting_more_can_cost_a_check(self):
        a=[0,3,0,0,0]
        b=[1,3,0,0,0]
        self.assertEqual(list(changes(a,b)),[(0,0,1,-2)])
        self.assertEqual(best_path(np.array([a,b])),2)
        self.assertGreater(calls(np.maximum(a,b)),2)
        with self.assertRaises(ValueError):suffix([0,2])
        with self.assertRaises(ValueError):list(changes(a,b[:-1]))

    def test_interactions_split_equally_and_add_up(self):
        f=np.array([[int(m&1>0)*8+int(m&3==3)*6, int(m==15)*4] for m in range(16)])
        np.testing.assert_array_equal(split_contributions(f),[[11,1],[3,1],[0,1],[0,1]])
        with self.assertRaises(ValueError):split_contributions(f[:-1])

    def test_cross_fit_excludes_held_answers(self):
        ids=[str(i) for i in range(11)]
        groups=folds(ids)
        self.assertEqual(groups.tolist(),folds(ids[::-1])[::-1].tolist())
        costs=np.full((len(groups),2),8)
        costs[groups==2,1]=1
        test,decisions=out_of_fold(costs,groups)
        self.assertTrue((test[groups==2]==0).all())
        self.assertEqual(decisions,[1,1,0,1,1])
        with self.assertRaises(ValueError):folds(ids+ids)


class ScheduleTests(unittest.TestCase):
    def test_matched_low_dose(self):
        short=[[dict(bucket='le4096',id=i)] for i in range(12)]
        slow=[[dict(bucket='long',id=i+12)] for i in range(2)]
        mixed=short[:1]+slow+short[1:10]
        orders,proof=plans(short,mixed,4)
        self.assertEqual(orders['warm'][:4],mixed[:4])
        self.assertEqual(proof['selected_long_updates'],2)
        self.assertNotEqual(orders['warm'],orders['spread'])
        self.assertEqual(Counter(map(str,orders['warm'])),Counter(map(str,orders['spread'])))
        with self.assertRaises(ValueError):plans(short[::-1],mixed,4)

    def test_full_pass_no_omitted_sample_or_repeat_in_batch(self):
        def bucket(n):return 'short' if n<100 else 'long'
        rows=[SimpleNamespace(id=str(i),length=(300 if i>=16 else 60),lang=('a','b')[i%2],
                             supervised=49) for i in range(24)]
        def draw(data):return build(data,719,12,4,24,dict(a=50,b=50),('short','long'),bucket)
        visits,stats=draw(rows)
        self.assertEqual((visits,stats),draw(rows[::-1]))
        self.assertTrue(all(len(set(batch))==4 for batch in visits))
        self.assertEqual(Counter(i for batch in visits for i in batch),Counter({r.id:2 for r in rows}))
        _,distinct=assign(visits,{r.id:r for r in rows},Coverage(719),24,bucket,[12])
        self.assertEqual(distinct['12']['total'],24*48)
        with self.assertRaises(ValueError):draw(rows[:3])
        with self.assertRaises(ValueError):draw(rows[::2])
