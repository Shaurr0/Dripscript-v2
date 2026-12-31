"""Guard the catalog classifier and its handoff to the scan editor."""
from unittest import TestCase
from unittest.mock import patch
from pathlib import Path
from tempfile import TemporaryDirectory

from backend.auto_scan import apply_garment_type
from backend.garment_types import GROUPS, LABELS
from backend import product_scan
from ml.train_types import category


def sample(old, alternative=None):
    return dict(predicted={"Type":old}, evidence={}, menus={"Type": [*LABELS, "Henley"]},
                alternatives={"Type":alternative} if alternative else {})


class GarmentTypes(TestCase):
    def test_weak_labels(self):
        def label(code, title, group="tops"):
            return category(dict(semantic_category=group, category_id=code, title=title, url_name=""))
        self.assertEqual(label(4496, "hoodie sweatshirt"), "Hoodie")
        self.assertEqual(label("19", "crew-neck sweatshirt"), "Sweatshirt")
        self.assertEqual(label("21", "Henley"), "Other")
        self.assertEqual(label("25", "tailored blazer", "outerwear"), "Blazer")
        self.assertIsNone(label("21", "tee", "bags"))

    def test_preserve_confident_and_unsupported(self):
        for old, alt in (("Henley","Sweater"), ("Sweatshirt",None), ("Tank","Shirt")):
            row = sample(old,alt)
            apply_garment_type(row, dict(label="Sweater", margin=.70), "Top")
            self.assertEqual(row, sample(old,alt))

    def test_unknown_and_close_call(self):
        for old in ("Unknown","Sweatshirt"):
            row = sample(old,"Sweater")
            apply_garment_type(row,dict(label="Sweater",margin=.31), "Top")
            self.assertEqual(row["predicted"]["Type"], "Sweater")
            self.assertEqual(row["evidence"]["Garment type"]["original"], old)
            self.assertEqual(row["alternatives"].get("Type"), None if old=="Unknown" else old)

    def test_margin_family_and_other(self):
        for label, gap in (("Sweater",.20), ("Jeans",.7), ("Other",.9)):
            row = sample("Shirt",label)
            apply_garment_type(row,dict(label=label,margin=gap), "Top")
            self.assertEqual(row,sample("Shirt",label))

    def test_clear_irrelevant_cut(self):
        row = sample("Jeans","Skirt")
        row["predicted"]["Cut"] = "Slim"
        row["evidence"]["Cut"] = dict(label="Slim")
        apply_garment_type(row,dict(label="Skirt",margin=.5),"Bottom")
        self.assertEqual(row["predicted"]["Cut"],"Unknown")
        self.assertNotIn("Cut",row["evidence"])

    def test_missing_head_is_optional(self):
        with TemporaryDirectory() as folder, patch.object(product_scan,"WEIGHTS",Path(folder)/"product.pt"):
            product_scan.garment_head.cache_clear()
            self.addCleanup(product_scan.garment_head.cache_clear)
            self.assertIsNone(product_scan.garment_head())

    def test_all_supported_labels_have_menus(self):
        from backend.attributes import SPECIAL, TOP, BOTTOM
        for group, choices in (("Top",TOP),("Bottom",BOTTOM),("Outerwear",SPECIAL["Outerwear"][1])):
            self.assertTrue(set(GROUPS[group]) <= set(choices))
