"""Guard segmentation settings and pixel-level evaluation."""
from collections import Counter, defaultdict
from unittest import TestCase

import numpy as np
from PIL import Image
from pycocotools import mask
from backend import instance_scan
from ml.evaluate_masks import measure, metrics, semantic, truth


class DetailMasks(TestCase):
    def test_clean_cutout_preserves_original_rgb_and_thin_straps(self):
        region = Image.new("RGBA", (80,80), (25,30,40,255))
        alpha = np.zeros((80,80), dtype=np.uint8)
        alpha[20:70,10:70] = 255
        alpha[:21,40] = 255
        region.putalpha(Image.fromarray(alpha))
        result = instance_scan.clean_cutout(region, (800,1000))
        self.assertEqual(result.getpixel((40,4))[3], 255)
        self.assertEqual(result.getpixel((10,35)), (25,30,40,0))
        self.assertEqual(region.getpixel((10,35))[3], 255)
        self.assertIs(instance_scan.clean_cutout(region, (200,300)), region)

    def test_thin_object_preserved(self):
        alpha = Image.new("L", (6,100), 255)
        self.assertEqual(instance_scan.refine_alpha(alpha).tobytes(), alpha.tobytes())

    def test_pair_annotation_and_extra_region(self):
        left = np.zeros((32,32), dtype=np.uint8)
        left[2:10,2:10] = 1
        right = left[:,::-1]
        actual = truth([({"height":32,"width":32},
                         {"category_id":23,"segmentation":mask.encode(np.asfortranarray(x))})
                        for x in (left,right)])
        self.assertEqual(len(actual), 1)
        shoe = dict(name="shoe", mask=left | right)
        result = metrics(measure(actual, [shoe, shoe]))
        self.assertAlmostEqual(result["typed_hits"], 2/3, places=4)
        self.assertFalse(result["exact"])

    def test_mislabel_and_empty(self):
        a = np.ones((16,16), dtype=np.uint8, order="F")
        target = [("top", mask.encode(a))]
        wrong = [dict(name="bottom", mask=a)]
        result = metrics(measure(target, wrong))
        self.assertEqual((result["any"],result["typed"]), (1,0))
        self.assertEqual(metrics(measure(target, []))["typed_hits"], 0)
        pixels = defaultdict(Counter)
        semantic(target, wrong, pixels)
        self.assertEqual(pixels["top"]["intersection"], 0)
        self.assertEqual(pixels["bottom"]["union"], 256)

    def test_partial_overlap(self):
        a = np.ones((16,16), dtype=np.uint8, order="F")
        b = a.copy()
        b[:8] = 0
        actual = [("top", mask.encode(a))]
        predicted = [dict(name="top", mask=b)]
        result = metrics(measure(actual, predicted))
        self.assertEqual(result["typed"], .5)
        self.assertEqual(result["typed_hits"], 1)
        pixels = defaultdict(Counter)
        semantic(actual, predicted, pixels)
        self.assertEqual(pixels["top"], {"intersection":128, "union":256})
