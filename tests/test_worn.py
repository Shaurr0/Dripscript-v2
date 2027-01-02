"""Regression checks for multi-piece type refinement."""
from unittest import TestCase
from unittest.mock import patch

import torch

from backend import worn


class WornTypes(TestCase):
    def test_uncertain_with_agreement(self):
        for alt, label in [("Jeans", "Pants"), ("Tank", "Top"), ("Blazer", "Jacket")]:
            self.assertEqual(worn.suggestion("Unknown", alt, dict(label=label, margin=.1), [], 1), alt)

    def test_subtype_follows_clip_order(self):
        ranked = ["Kurta", "Polo", "Tank", "T-shirt"]
        self.assertEqual(worn.suggestion("Unknown", "Polo", dict(label="Top", margin=.1), ranked, 1), "Tank")

    def test_replace_only_on_a_clear_vote(self):
        for margin, expected in [(.99, None), (1, "Skirt")]:
            self.assertEqual(worn.suggestion("Shorts", None, dict(label="Skirt", margin=margin),
                                             ["Shorts", "Skirt"], 1), expected)

    def test_keep_matching_subtypes_and_kurtas(self):
        ranked = ["Tank", "T-shirt", "Jeans", "Chinos"]
        for old, label in [("Jeans", "Pants"), ("Blazer", "Jacket"), ("Kurta", "Top")]:
            self.assertIsNone(worn.suggestion(old, None, dict(label=label, margin=9), ranked, 1))

    def test_vote_stays_inside_the_detected_family(self):
        # Dress scores highest overall, but this region is a bottom.
        head = torch.zeros(512, len(worn.LABELS))
        head[0, worn.LABELS.index("Dress")] = 9
        head[0, worn.LABELS.index("Skirt")] = 3
        head[0, worn.LABELS.index("Shorts")] = 1
        feature = torch.zeros(512)
        feature[0] = 1
        result = worn.vote(feature, "Bottom", dict(head=head, center=torch.zeros(512)))
        self.assertEqual((result["label"], result["margin"]), ("Skirt", 2))

    def test_preserve_evidence_and_offer_correction(self):
        values, alt, evidence = {"Type":"Shorts"}, {"Type":"Skirt"}, {}
        with patch.object(worn, "load", return_value=dict(threshold=1)), patch.object(
                worn, "vote", return_value=dict(label="Skirt", margin=2)), patch.object(
                worn, "rank", return_value=["Shorts", "Skirt"]):
            worn.refine(None, "Bottom", values, ["Skirt", "Shorts"], alt, evidence)
        self.assertEqual(values["Type"], "Skirt")
        self.assertEqual(alt["Type"], "Shorts")
        self.assertEqual(evidence["Worn type"]["original"], "Shorts")

    def test_other_families_are_ignored(self):
        with patch.object(worn, "load") as load:
            worn.refine(None, "Footwear", {"Type":"Sneakers"}, [], {}, {})
            load.assert_not_called()

    def test_missing_weights(self):
        values = {"Type":"Dress"}
        with patch.object(worn, "load", return_value=None):
            worn.refine(None, "One piece", values, ["Dress","Jumpsuit"], {}, {})
        self.assertEqual(values["Type"], "Dress")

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
