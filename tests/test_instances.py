"""Offline Fashionpedia conversion and one-look counting regressions."""
import unittest
import numpy as np
from pycocotools import mask
from ml.prepare_instances import points, IDS
from ml.evaluate_instances import cards, summary, SHOE


class InstanceTests(unittest.TestCase):
    def test_annotation_mapping(self):
        self.assertEqual(IDS[23],SHOE)
        self.assertNotIn(22,IDS)  # socks
        self.assertNotIn(31,IDS)  # sleeves
        self.assertNotEqual(IDS[4],IDS[6])

    def test_rle_and_multipart(self):
        a=np.zeros((60,80),np.uint8)
        a[10:35,20:60]=1
        rle=mask.encode(np.asfortranarray(a))
        rle["counts"]=rle["counts"].decode()
        pts=np.fromstring(points(rle,80,60),sep=" ").reshape(-1,2)
        self.assertAlmostEqual(pts[:,0].min(),.25)
        with self.assertRaises(ValueError):
            points(rle,60,80)
        xy=points([[0,0,5,0,5,5],[20,30,80,35,25,60]],80,60)
        self.assertIn("1.000000",xy)
        self.assertIsNone(points([],80,60))

    def test_pairs_are_one_item(self):
        self.assertEqual(cards([SHOE,SHOE,2])[SHOE],1)
        report=summary([([SHOE,SHOE,2],[(SHOE,.8),(SHOE,.85),(2,.6),(0,.2)])],.4)
        self.assertEqual(report["correct_count"],1)
        self.assertEqual(report["exact_categories"],1)
        self.assertEqual(report["pairs_with_one_shoe_card"],1)

