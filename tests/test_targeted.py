"""Hard-example selection and promotion criteria."""
from unittest import TestCase

from ml.train_targeted import cards, error_group


class Selection(TestCase):
    def test_pairs_and_layers(self):
        self.assertEqual(cards([0, 0, 1, 4, 4]), {0:2, 1:1, 4:1})
        self.assertEqual(error_group(cards([0,1,4,4]), cards([0,1,4])), "ordinary")
        self.assertEqual(error_group(cards([0,1]), cards([1])), "layer")

    def test_group_missed_or_extra(self):
        self.assertEqual(error_group(cards([0,2]), cards([3])), "onepiece")
        self.assertEqual(error_group(cards([3]), cards([0,2])), "onepiece")
        self.assertEqual(error_group(cards([0,5]), cards([0])), "bag")
        self.assertEqual(error_group(cards([2]), cards([2,4])), "other")

    def test_promotion_requires_improvement_and_no_count_regression(self):
        from ml.evaluate_targeted import qualifies
        base = dict(miou=.78, typed_hits=.89, count=180, exact=166)
        better = dict(base, miou=.79)
        self.assertTrue(qualifies(base, better))
        self.assertFalse(qualifies(base, base))
        for key in ("typed_hits","count","exact"):
            self.assertFalse(qualifies(base, dict(better, **{key:base[key]-1})))
