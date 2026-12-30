"""Small deterministic tests. No images, checkpoints or database required."""
import unittest
from unittest.mock import patch
from PIL import Image
import numpy as np
from backend import garment_masks as gm
from pathlib import Path
from tempfile import TemporaryDirectory
from ml.evaluate_phone import manifest,summarize


class PhoneBenchmark(unittest.TestCase):
    def test_private_protocol(self):
        with TemporaryDirectory() as d:
            folder=Path(d)
            csv="garment,condition,mode,type,file\n"
            for name in ("plain","busy","dim"):
                (folder/(name+".jpg")).write_bytes(name.encode())
                csv+=f"tee1,{name},Top,T-shirt,{name}.jpg\n"
            labels=folder/"labels.csv"
            labels.write_text(csv)
            self.assertEqual(len(manifest(folder)),3)
            for invalid in (csv.replace("busy.jpg","plain.jpg"),csv.replace("dim.jpg","../outside.jpg"),
                            csv.replace("busy,Top","plain,Top"),csv.replace("dim,Top","dim,Bottom")):
                labels.write_text(invalid)
                with self.assertRaises(ValueError):manifest(folder)
        report=summarize([("plain","Shirt","Shirt"),("busy","Shirt","T-shirt"),("dim","Shirt","Unknown")])
        self.assertEqual(report["plain"]["accuracy"],1)
        self.assertEqual(report["busy"]["accuracy"],0)
        self.assertIsNone(report["dim"]["accepted_accuracy"])


class Garments(unittest.TestCase):
    def setUp(self):
        self.labels=np.zeros((100,64),np.uint8)
        self.labels[15:40,15:50]=1
        self.labels[45:95,20:48]=2
        self.conf=np.ones_like(self.labels,dtype=float)
        self.image=Image.fromarray(np.array([[0,0,0],[255,0,0],[0,0,255]],np.uint8)[self.labels])

    def test_geometry(self):
        parsed=gm.interpret(self.labels,self.conf)
        self.assertTrue(.40<=parsed["split"]<=.45)
        self.assertEqual([p[0] for p in gm.garment_colors(self.image,parsed)],["Red","Blue"])
        self.assertIsNone(gm.interpret(self.labels[::-1],self.conf))
        self.assertIsNone(gm.interpret(self.labels,self.conf*.55))
        self.assertIsNone(gm.interpret(np.zeros_like(self.labels),self.conf))
        self.labels[:10]=3
        self.assertIsNone(gm.interpret(self.labels,self.conf))

    def test_manual_and_single(self):
        with patch.object(gm,"parse",side_effect=AssertionError("Unexpected inference")):
            self.assertEqual(gm.analyze(self.image,None,"Outfit",.37)[0],.37)
            self.assertEqual(len(gm.analyze(self.image,None,"Top")[1]),1)

    def test_auto_and_fallback(self):
        with patch.object(gm,"parse",return_value=None):
            split,palette,parsed=gm.analyze(self.image,None,"Outfit")
            self.assertEqual((split,len(palette),parsed),(.53,2,None))
        with patch.object(gm,"parse",return_value=gm.interpret(self.labels,self.conf)):
            split,palette,parsed=gm.analyze(self.image,None,"Outfit")
            self.assertEqual(split,parsed["split"])
            self.assertEqual([p[0] for p in palette],["Red","Blue"])


if __name__=="__main__":
    unittest.main()
