"""Crop routing regression tests with deterministic category evidence."""
from unittest import TestCase
from unittest.mock import patch
from PIL import Image
from backend.auto_scan import regions


class Routing(TestCase):
    def run_scan(self, *labels, cut=None):
        with patch("backend.palette.estimate",return_value=.53), \
             patch("backend.auto_scan.classify",side_effect=[(x,True) if isinstance(x,str) else x for x in labels]):
            return regions(Image.new("RGB",(300,400)),cut,{"split":.35})

    def test_joggers_and_sneakers(self):
        waist, pieces = self.run_scan("Bottom","Footwear")
        self.assertIsNone(waist)
        self.assertEqual(pieces,[((0,0,300,212),"Bottom"),((0,212,300,400),"Footwear")])

    def test_single_piece_overrides_parser(self):
        for part in ("Bottom","Top","Footwear"):
            self.assertEqual(self.run_scan(part,part,part),(None,[((0,0,300,400),part)]))

    def test_weak_second_region(self):
        weak=("Bottom",False)
        self.assertEqual(len(self.run_scan("Top",weak,"Top",weak,"Top")[1]),1)

    def test_three_pieces(self):
        waist, pieces = self.run_scan("Top","Bottom","Footwear","Bottom")
        self.assertEqual(waist,.53)
        self.assertEqual([p for _,p in pieces],["Top","Bottom","Footwear"])
        self.assertEqual(pieces[1][0][3],pieces[2][0][1])

    def test_flat_lay(self):
        cut=Image.new("RGBA",(300,400),"white")
        cut.paste((0,0,0,0),(130,0,170,400))
        waist, pieces=self.run_scan("Bottom","Top",cut=cut)
        self.assertIsNone(waist)
        self.assertEqual(pieces[0][0][2],pieces[1][0][0])


class ShoeMasks(TestCase):
    def setUp(self):
        import numpy as np
        self.image=Image.new("RGB",(128,192))
        self.y=np.zeros((192,128),dtype=np.uint8)
        self.y[20:82,40:88]=1
        self.y[85:158,40:88]=2
        self.y[165:182,40:60]=4
        self.y[165:182,68:88]=4
        self.conf=np.ones_like(self.y,dtype=float)

    def route(self,shoe="Footwear"):
        from backend.shoe_regions import separate
        return separate(self.image,lambda x:(shoe,True),self.y,self.conf)

    def test_pair_becomes_one_review(self):
        split,pieces=self.route()
        self.assertTrue(.4<split<.5)
        self.assertEqual([p for _,p,_ in pieces],["Top","Bottom","Footwear"])
        self.assertEqual(pieces[-1][2].sum(),680)

    def test_ambiguous_footwear_falls_back(self):
        self.assertIsNone(self.route("Bottom"))
        self.conf[self.y==4]=.4
        self.assertIsNone(self.route())

    def test_missing_legs_inverted_geometry_and_dress(self):
        self.y=self.y[::-1]
        self.assertIsNone(self.route())
        self.y=self.y[::-1]
        self.y[self.y==1]=3
        self.assertIsNone(self.route())
        self.y[self.y!=4]=0
        self.assertIsNone(self.route())
