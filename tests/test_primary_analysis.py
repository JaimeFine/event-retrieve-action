import sys
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "experiments" / "code" / "scored_eval"))

from metrics import aggregate, holm_two, sign_flip


class PrimaryAnalysisTests(unittest.TestCase):
    def test_exact_zeros_ties_and_holm(self):
        self.assertEqual(sign_flip([0,0], 99999, 24786), 1.)
        self.assertEqual(sign_flip([1,1,1,1,0], 99999, 24786), .125)
        self.assertEqual(sign_flip([1,-1], 99999, 24786), 1.)
        self.assertEqual(holm_two([.04,.01]), [.04,.02])
        self.assertEqual(holm_two([.03,.04]), [.06,.06])
        self.assertEqual(holm_two([.8,.8]), [1.,1.])

    def test_both_strata_required_and_sample_sd(self):
        rows=[dict(difficulty=l,scenario=i,arm=a,score=v) for l in ('medium','extreme')
              for i in range(4) for a,v in [('era_ep100',i+1),('bc_il',i)]]
        config=dict(confidence=.95,replicates=100,bootstrap_seed=24785,
                    sign_flip_draws=99999,sign_flip_seeds={'medium':24786,'extreme':24787})
        expected={l:list(range(4)) for l in ('medium','extreme')}
        result=aggregate(rows,expected,config)
        self.assertEqual(result,aggregate(rows[::-1],expected,config))
        for r in result.values():
            self.assertAlmostEqual(r['by_arm']['era_ep100']['sample_sd'],(5/3)**.5)
            self.assertEqual(r['sample_sd'],0.)
            self.assertEqual(r['paired_sign_flip_p'],.125)
            self.assertEqual(r['holm_adjusted_p'],.25)
        incomplete=aggregate(rows[:-1],expected,config)
        self.assertIsNone(incomplete['medium']['holm_adjusted_p'])
        self.assertIsNone(incomplete['extreme']['paired_sign_flip_p'])

    def test_monte_carlo_plus_one_and_repeatability(self):
        self.assertEqual(sign_flip([1.]*80,999,24786),.001)
        values=[1.,1.,-1.]*25
        self.assertEqual(sign_flip(values,9999,24786),sign_flip(values,9999,24786))
