"""Fashionpedia garment IDs 0 through 11, in annotation order."""
from functools import lru_cache
import os
from backend import product_scan

LABELS = ["Shirt", "Top", "Sweater", "Cardigan", "Jacket", "Vest",
          "Pants", "Shorts", "Skirt", "Coat", "Dress", "Jumpsuit"]

FAMILIES = {
    "Top": ("Top", "Shirt", "Sweater"),
    "Bottom": ("Pants", "Shorts", "Skirt"),
    "One piece": ("Dress", "Jumpsuit"),
    "Outerwear": ("Jacket", "Coat", "Vest"),
}
BROAD = {
    "Top": ("T-shirt", "Long sleeve tee", "Tank", "Sweatshirt", "Henley", "Hoodie"),
    "Pants": ("Jeans", "Chinos", "Dress pants", "Cargo pants", "Joggers", "Track pants", "Leggings"),
    "Jacket": ("Jacket", "Blazer"),
    "Shirt": ("Shirt", "Polo"),
}


@lru_cache(1)
def load():
    return product_scan._load(product_scan.WEIGHTS.with_name("worn-type.pt"), LABELS)


def suggestion(group, old, alternate, match):
    """Respect detector families and preserve subtypes the head cannot distinguish."""
    label = match["label"]
    if label not in FAMILIES.get(group, ()):
        return None
    compatible = BROAD.get(label, (label,))
    if old in compatible:
        return None
    if old != "Unknown" and (not alternate or match["margin"] < .30):
        return None
    if alternate in compatible:
        return alternate
    if label not in ("Pants", "Top") and (old == "Unknown" or match["margin"] >= .45):
        return label
    return None


def refine(feature, group, values, choices, alternatives, evidence):
    if group not in FAMILIES or os.getenv("DS_WORN_TYPES") == "0":
        return
    state = load()
    if not state:
        return
    match = product_scan.predict(feature, state)
    if not match:
        return
    old = values["Type"]
    new = suggestion(group, old, alternatives.get("Type"), match)
    if new not in choices:
        return
    values["Type"] = new
    if old != "Unknown":
        alternatives["Type"] = old
    elif alternatives.get("Type") == new:
        alternatives.pop("Type")
    evidence["Worn type"] = dict(match, original=old, selected=new)
