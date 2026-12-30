"""Map CLIP labels to scan menus. Margins are cosine gaps, not probabilities."""

def family(name):
    if name in ("T-shirt", "button-up shirt", "kurta", "jacket", "sweatshirt"):
        return "Top"
    if name in ("jeans", "trousers", "shorts"):
        return "Bottom"
    if name in ("shoes", "sandals"):
        return "Footwear"
    return "Single item"


def family_scores(names, scores):
    groups = {}
    for label, score in zip(names, scores):
        key = family(label)
        groups[key] = max(score, groups.get(key, -1))
    first, second = sorted(groups, key=groups.get, reverse=True)[:2]
    return first, groups[first] - groups[second]


# The original bank has "backpack" but no purse or handbag. Compare these
# against other product descriptions with the same CLIP prompt templates.
PRODUCT_LABELS = ("a handbag or shoulder bag", "a purse or clutch", "a tote bag",
                  "a backpack", "a pair of shoes", "a shirt or sweater",
                  "a coat or jacket", "a dress", "pants or jeans", "a skirt")


def bag_margin(scores):
    return max(scores[:4]) - max(scores[4:])


def verified_part(detected, candidate, gap, probe, bag_gap=0, crop_group=None):
    """Only reconsider an isolated mask, before restricting its type choices."""
    if bag_gap >= .035 and (candidate == "Single item" or gap < .035):
        return "Bag"
    if candidate == detected or candidate == "Single item":
        return detected
    # A flat T-shirt often looks like a dress to the detector. Require the
    # trained product head, the catalog probe and the CLIP crop to agree.
    if (detected == "One piece" and candidate == crop_group == "Top" and gap >= .055
            and probe and probe["accepted"] and probe["label"] in ("T-shirt","sweatshirt","button-up shirt")):
        return "Top"
    # The small CLIP vocabulary lacks fine equivalents for these groups.
    if detected in ("Outerwear", "One piece", "Bag") and candidate != "Footwear":
        return detected
    if probe and probe["accepted"]:
        if family(probe["label"]) != candidate:
            return detected
        threshold = .035
    else:
        threshold = .055
    return candidate if gap >= threshold else detected
