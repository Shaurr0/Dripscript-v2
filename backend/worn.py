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


def vote(feature, group, state):
    """Compare only the types this detected garment can be."""
    family = FAMILIES[group]
    scores = (feature.float().cpu() - state["center"]) @ state["head"]
    best = scores[[LABELS.index(label) for label in family]].topk(2)
    return dict(label=family[int(best.indices[0])], accepted=True,
                margin=round(float(best.values[0] - best.values[1]), 4))


def suggestion(old, alternate, match, ranked, threshold):
    """Fill an uncertain type, or replace a different one on a clear vote."""
    compatible = BROAD.get(match["label"], (match["label"],))
    # Fashionpedia has no kurta label, so a vote against one means nothing.
    if old == "Kurta" or old in compatible:
        return None
    if old != "Unknown" and match["margin"] < threshold:
        return None
    if alternate in compatible:
        return alternate
    # The head only knows broad types. CLIP's own order picks the subtype.
    return next((label for label in ranked if label in compatible), None)


def rank(feature, choices):
    from backend.phone import prompts
    scores = (feature @ prompts(tuple(choices.values())).T).tolist()
    return [label for _, label in sorted(zip(scores, choices), reverse=True)]


def refine(feature, group, values, choices, alternatives, evidence):
    if group not in FAMILIES or os.getenv("DS_WORN_TYPES") == "0":
        return
    state = load()
    if not state:
        return
    match = vote(feature, group, state)
    old = values["Type"]
    new = suggestion(old, alternatives.get("Type"), match, rank(feature, choices), state["threshold"])
    if new not in choices:
        return
    values["Type"] = new
    if old != "Unknown":
        alternatives["Type"] = old
    elif alternatives.get("Type") == new:
        alternatives.pop("Type")
    evidence["Worn type"] = dict(match, original=old, selected=new)
