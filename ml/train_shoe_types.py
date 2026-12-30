"""Learn shoe types using unambiguous terms in Polyvore listing titles."""
import re

from backend.attributes import FOOTWEAR
from ml.train_products import train


def shoe_label(row):
    if row['semantic_category'] != 'shoes':
        return None
    text = (row['title'] + ' ' + row['url_name']).lower().replace('-', ' ').replace('_', ' ')
    rules = {
        'Sneakers': r'\b(sneakers?|trainers?|running shoes?|tennis shoes?)\b',
        'Boots': r'\b(boots?|booties?)\b',
        'Loafers': r'\b(loafers?|moccasins?)\b',
        'Sandals': r'\b(sandals?|flip flops?|slides?)\b',
        'Heels': r'\b(pumps?|stilettos?|high heels?)\b',
        'Dress shoes': r'\b(oxfords?|derb(y|ies)|brogues?)\b',
        'Flats': r'\b(flats|ballerinas?)\b',
        'Slippers': r'\b(slippers?)\b',
    }
    matches = [name for name, pattern in rules.items() if re.search(pattern, text)]
    return matches[0] if len(matches) == 1 else None


if __name__ == "__main__":
    descriptions = {**FOOTWEAR, "Flats": "ballet flats", "Slippers": "house slippers"}
    train("shoe-type", list(descriptions), {"train": 85, "valid": 17, "test": 90},
          shoe_label, tuple(descriptions.values()), .95)
