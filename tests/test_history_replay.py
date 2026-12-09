import sys
import unittest
from pathlib import Path
import numpy as np

sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'research/capacity_design'))
from analyze_history import metrics
from first_transitions import report
from expanded_validation import qualify
from verification_time import paired_fit
from han_throughput import paired as han_paired


class HistoryReplayTest(unittest.TestCase):
    def test_repeat_slope_ignores_prompt_and_trial_offsets(self):
        x=np.zeros((4,3,2,2))
        for i in range(4):
            for m in range(3):
                for t in range(2):
                    v=30+i+m+t*(2*i-m)
                    x[i,m,t]=[v,11.5*v+14*i+19*m+t*(37-4*m)]
        slopes,r2=paired_fit(x,np.array([[1.,1.,1.,1.],[0.,1.,3.,0.]]))
        np.testing.assert_allclose(slopes,11.5)
        np.testing.assert_allclose(r2,1.)
        x[:,:,1]=x[:,:,0]
        with self.assertRaises(ValueError):paired_fit(x,np.ones((1,4)))

    def test_character_rates_pool_complete_elapsed_time(self):
        rows=[]
        for mode in ('original','incoai','other'):
            for i in (1,2):
                for t in (0,1):
                    rows.append(dict(mode=mode,id=i,trial=t,tokens=10,han_pieces=3,
                        han_characters=4+(mode=='other'),split_han=0,elapsed_ns=int(i*1e9)))
        result=han_paired(rows,[1,2],draws=50)['modes']['other']
        np.testing.assert_allclose(result['rates'],[40/6,2.,20/6])
        np.testing.assert_allclose(result['pct_vs_original'],[[0.]*3,[0.]*3,[25.]*3])

    def test_answer_weighted_bootstrap_counts_positions(self):
        old=np.array([[1,1,1],[0,0,1],[0,0,0],[1,0,1]],dtype=np.uint8)
        new=np.array([[1,1,1],[1,0,1],[1,0,1],[0,0,1]],dtype=np.uint8)
        draws=np.array([[2,0],[0,2],[1,1]])
        m=metrics(old,new,np.array([0,0,0,1]),draws)
        self.assertEqual((m['selected']['gains'],m['selected']['losses']),(2,1))
        self.assertEqual(m['selected']['pp'][0],25.)
        self.assertEqual((m['selected']['answers_up'],m['selected']['answers_down']),(1,1))
        self.assertEqual(m['covered']['after']-m['covered']['before'],1)
        self.assertEqual(m['unary']['pp'],[0.,0.,0.])

    def test_shortlist_and_ranking_have_different_denominators(self):
        r=report({'a':[(0,2),(1,2),(2,1)],'b':[(0,1),(0,1),(0,1),(1,0)]})
        self.assertEqual(r['entry_hit']['net'],1)
        self.assertEqual(r['rank_hit']['net'],0)
        self.assertEqual(r['admission_only']['net'],2)
        self.assertEqual(r['total']['net'],1)
        self.assertEqual(r['positions'],7)
        self.assertEqual(sum(r['matrix'][0])-sum(row[0] for row in r['matrix']),3)

    def test_qualification_uses_strict_counts_and_appropriate_panel(self):
        data={k:dict(calls=5346,step=4800) for k in ('Tiled9600','Spread','RandomWindows','RadixLong','Guided')}
        data['Guided']['calls']=4988
        self.assertEqual(qualify(data),['Tiled9600'])
        data['Guided']['calls']-=1
        data['Spread'].update(calls=5345,step=3200)
        data['RandomWindows'].update(calls=5345,step=7200)
        data['RadixLong']['calls']-=1
        self.assertEqual(qualify(data),['Tiled9600','Spread','Guided','RadixLong'])
        data['Tiled9600']['calls']-=1
        with self.assertRaises(ValueError):qualify(data)


if __name__=='__main__':unittest.main()
