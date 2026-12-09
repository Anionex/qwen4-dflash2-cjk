"""Synthetic timing fixtures. No corpus or accelerator is needed."""
import sys, unittest
from pathlib import Path

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/'research/flores200'))
sys.path.insert(0,str(ROOT/'scripts'))
from analyze import MODES,aligned,estimate

class ParallelTiming(unittest.TestCase):
    def setUp(self):
        self.langs=['en','zh-Hans']
        self.rows={}
        for mode in MODES:
            for lang in self.langs:
                for n in range(1,101):
                    for t in range(3):
                        tokens=120 if n%2 else 72
                        scale={'ar':1,'incoai':2,'original':2,'Window1600':2.4,'Window4800':2.5,'MixEarly':2}[mode]
                        if mode!='ar' and lang=='en':scale=3
                        seconds=(2 if n%2 else 1)/scale
                        self.rows[mode,lang,n,t]=dict(mode=mode,lang=lang,marker='no_marker',
                            observed=lang,answer='zh' if lang.startswith('zh') else lang,
                            output_tokens=tokens,elapsed_ns=round(seconds*1.e9),input_tokens=64,
                            verifies=0 if mode=='ar' else 30,accepted=0 if mode=='ar' else tokens-30,
                            proposed=0 if mode=='ar' else 210,tail=0,finish='length')

    def test_aggregate_ratio_and_paired_sentence_interval(self):
        q=estimate(self.rows,self.langs,list(range(1,101)),draws=200)
        self.assertEqual(q['languages']['en']['ar']['tps'][0],64.)
        self.assertEqual(q['languages']['en']['ar']['requests'],300)
        self.assertEqual(q['languages']['zh-Hans']['incoai']['al'][0],3.2)
        for v in q['gaps']['zh-Hans']['incoai']['match_english_pct']:self.assertAlmostEqual(v,50.,places=5)
        for v in q['comparisons']['Window1600_original']['zh-Hans']['relative_tps_pct']:
            self.assertAlmostEqual(v,20.,places=5)
        self.assertEqual(q['comparisons']['Window1600_original']['en']['relative_tps_pct'],[0.,0.,0.])

    def test_common_ids_remove_complete_sentence_only(self):
        self.rows['Window1600','zh-Hans',12,2]['observed']='zh-Hant'
        self.rows['ar','en',85,0].update(observed='unknown',answer='unknown')
        strict=aligned(self.rows,self.langs)
        self.assertEqual(set(range(1,101))-set(strict),{12,85})
        self.assertEqual(set(aligned(self.rows,self.langs,strict=False))-set(strict),{12})
        self.assertEqual(estimate(self.rows,self.langs,[])['n'],0)

if __name__=='__main__':unittest.main()
