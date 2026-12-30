import unittest
from backend import outfits
from backend import stylist


def garment(kind,part="Item"):
    return dict(id=kind,part=part,image="sample",labels=dict(Type=kind,Color="Grey"))


class Experience(unittest.TestCase):
    def test_legacy_conflict(self):
        row=garment("Sweatshirt","Top")
        row.update(predicted=dict(Type="Sweatshirt"),evidence={"Category":dict(label="trousers",accepted=True)})
        self.assertIsNone(outfits.slot(row))
        row["labels"]["Type"]="Joggers"
        self.assertEqual(outfits.slot(row),"Bottom")

    def test_shoes(self):
        def unexpected(*args):
            raise AssertionError("Inventory lookup requested a model")
        q=stylist.Question(question="what shoes do i have")
        rows=[garment("Joggers","Top"),garment("Sneakers"),garment("Boots")]
        a=stylist.ask(q,rows,unexpected,unexpected,unexpected)
        self.assertEqual(len(a["sources"]),2)
        self.assertIn("2 saved pairs",a["answer"])
        self.assertIn("saved as shoes",stylist.ask(q,rows[:1],unexpected,unexpected,unexpected)["answer"])
        self.assertIn("empty",stylist.ask(q,[],unexpected,unexpected,unexpected)["answer"])

    def test_product_check_takes_precedence_over_old_category_probe(self):
        row=garment("Jeans","Bottom")
        row.update(predicted=dict(Type="Jeans"),evidence={"Category":dict(label="sweatshirt",accepted=True)})
        self.assertIsNone(outfits.slot(row))
        row["evidence"]["Product"] = dict(label="Bottom",accepted=True)
        self.assertEqual(outfits.slot(row),"Bottom")

    def test_shoe_types_remain_searchable(self):
        rows=[garment("Slippers"),garment("Flats"),garment("Loafers")]
        for row in rows:
            self.assertEqual(outfits.slot(row),"Shoes")
        q=stylist.Question(question="what shoes do i have")
        a=stylist.ask(q,rows,None,None,None)
        self.assertEqual(len(a["sources"]),3)
