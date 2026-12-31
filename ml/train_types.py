"""Learn a selective product subtype classifier from Polyvore weak labels."""
import re

from backend.garment_types import LABELS


def category(row):
    code = str(row["category_id"])
    title = re.sub(r"[-_]+", " ", (row["title"]+" "+row["url_name"]).lower())
    if row["semantic_category"] == "tops":
        if code == "4496" or re.search(r"\bhoodie\b", title):
            return "Hoodie"
        if re.search(r"\bsweatshirt\b", title):
            return "Sweatshirt"
        if re.search(r"\b(polo|henley|kurta|tunic|camisole|vest|bustier)\b", title) or code in ("15","26"):
            return "Other"
        if code == "21" and not re.search(r"\blong sleeve", title):
            return "T-shirt"
        if code == "104" and re.search(r"\btank\b", title):
            return "Tank"
        if code == "19":
            return "Sweater"
        if code == "17" and re.search(r"\b(shirt|blouse)\b", title):
            return "Shirt"
    elif row["semantic_category"] == "bottoms":
        if code in ("27","237","238","239","240"):
            return "Jeans"
        if code == "29":
            return "Shorts"
        if code in ("7","8","9","10"):
            return "Skirt"
        if re.search(r"\bleggings\b", title):
            return "Leggings"
        if code == "28":
            return "Other"
    elif row["semantic_category"] == "outerwear":
        if code == "236" or re.search(r"\bblazer\b", title):
            return "Blazer"
        if code == "24":
            return "Coat"
        if code == "25":
            return "Jacket"
        if code == "18":
            return "Other"
    return None


SIZES = {"train": 160, "valid": 30, "test": 90}


def dataset():
    import torch
    from backend import phone
    from backend.attributes import SPECIAL
    from ml.train_products import DATA, features, samples
    cache = DATA / "garment-type-v1.pt"
    if not cache.exists():
        descriptions = {**phone.TOP, **phone.BOTTOM, **SPECIAL["Outerwear"][1],
                        "Other": "a different garment such as a cardigan, tunic or trousers"}
        data, prompts = features(samples(LABELS, SIZES, category),
                                 tuple(descriptions[k] for k in LABELS))
        torch.save((data, prompts, LABELS, SIZES), cache)
    data, prompts, labels, sizes = torch.load(cache, map_location="cpu", weights_only=True)
    if labels != LABELS or sizes != SIZES:
        raise ValueError("Rebuild the garment feature cache")
    keys = [k for split in data.values() for k in split[2]]
    if len(keys) != len(set(keys)) or len(keys) != len(labels)*sum(sizes.values()):
        raise ValueError("Invalid split or repeated listing")
    return data, prompts


def main():
    import argparse
    import json
    import torch
    from ml.train_products import ROOT, fit
    parser = argparse.ArgumentParser(description="Fit an image-only garment type classifier")
    parser.add_argument("--install", action="store_true", help="Enable the fitted head for local scans")
    args = parser.parse_args()
    torch.set_num_threads(4)
    data, prompts = dataset()
    state, report = fit(data, prompts, LABELS, SIZES, .90)
    # The shared benchmark includes Other. In the app it always defers to the crop.
    for split in ("valid", "test"):
        x, y, _ = data[split]
        best = ((x-state["center"]) @ state["head"]).topk(2)
        guess = best.indices[:, 0]
        keep = (guess != LABELS.index("Other")) & (
            best.values[:, 0]-best.values[:, 1] >= state["threshold"])
        report[split+"_supported"] = dict(count=int(keep.sum()),
            correct=int((guess[keep] == y[keep]).sum()), total=len(y))
    report.pop("combined")
    report["source"] = "Polyvore listing categories and titles, disjoint IDs and thumbnail hashes"
    report["features"] = "OpenCLIP ViT-B-32, mean of two image views"
    output = ROOT / "runs"
    output.mkdir(exist_ok=True)
    candidate = output / "garment-type-candidate.pt"
    torch.save(state, candidate)
    (ROOT / "reports/garment-type.json").write_text(
        json.dumps(report, indent=2, allow_nan=False)+"\n", encoding="utf8")
    for name in ("baseline", "classifier"):
        print(name, report[name]["accuracy"], report[name]["macro_f1"])
    print("margin", state["threshold"], "supported", report["test_supported"])
    if args.install:
        candidate.replace(output / "garment-type.pt")


if __name__ == "__main__":
    main()
