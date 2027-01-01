"""Regression checks for multi-piece type refinement."""
from unittest import TestCase
from unittest.mock import patch

from backend import worn


class WornTypes(TestCase):
    def test_uncertain_with_agreement(self):
        for group, alt, label in [("Bottom", "Jeans", "Pants"), ("Top", "Tank", "Top"),
                                  ("Outerwear", "Blazer", "Jacket")]:
            self.assertEqual(worn.suggestion(group, "Unknown", alt,
                                             dict(label=label, margin=.25)), alt)

    def test_do_not_invent_subtypes_or_switch_family(self):
        for group, old, alt, label in [
            ("Bottom", "Unknown", "Skirt", "Pants"),
            ("Top", "Unknown", "Shirt", "Top"),
            ("Top", "Unknown", "Jacket", "Jacket"),
            ("Outerwear", "Blazer", "Coat", "Jacket"),
            ("Bottom", "Jeans", None, "Skirt"),
            ("Footwear", "Sneakers", "Boots", "Jacket"),
        ]:
            self.assertIsNone(worn.suggestion(group, old, alt, dict(label=label, margin=.8)))

    def test_preserve_evidence_and_offer_correction(self):
        values, alt, evidence = {"Type":"Shorts"}, {"Type":"Skirt"}, {}
        with patch.object(worn, "load", return_value=True), patch.object(
                worn.product_scan, "predict", return_value=dict(label="Skirt", margin=.5)):
            worn.refine(None, "Bottom", values, ["Skirt", "Shorts"], alt, evidence)
        self.assertEqual(values["Type"], "Skirt")
        self.assertEqual(alt["Type"], "Shorts")
        self.assertEqual(evidence["Worn type"]["original"], "Shorts")

    def test_missing_weights(self):
        values = {"Type":"Dress"}
        with patch.object(worn, "load", return_value=None):
            worn.refine(None, "One piece", values, ["Dress","Jumpsuit"], {}, {})
        self.assertEqual(values["Type"], "Dress")

    def test_no_changes_on_close_vote(self):
        self.assertIsNone(worn.suggestion("Bottom", "Skirt", "Shorts",
                                         dict(label="Shorts", margin=.29)))

    def test_off_switch_skips_loading(self):
        with patch.dict("os.environ", DS_WORN_TYPES="0"), patch.object(worn, "load") as load:
            worn.refine(None, "Top", {}, [], {}, {})
            load.assert_not_called()

    def test_scoring_does_not_double_count(self):
        from ml.evaluate_outfits import score
        hits, exact, missing, extra = score(["Pants", "Shoes"], ["Jeans", "Joggers", "Unknown"])
        self.assertEqual((hits, exact), (1, False))
        self.assertEqual(missing, {"Shoes":1})
        self.assertEqual(extra, {"Pants":1, "Unknown":1})
