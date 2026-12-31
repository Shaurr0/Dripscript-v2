"""Supported product subtypes and abstention class."""


GROUPS = {
    "Top": ("T-shirt", "Tank", "Sweater", "Sweatshirt", "Hoodie", "Shirt"),
    "Bottom": ("Jeans", "Shorts", "Skirt", "Leggings"),
    "Outerwear": ("Jacket", "Coat", "Blazer"),
}
LABELS = [kind for group in GROUPS.values() for kind in group] + ["Other"]
