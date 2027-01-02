"""Verify published numbers from saved reports without model weights or user data."""
import json
from pathlib import Path
from math import isclose
from ml.evaluate_challenge import CHALLENGE
from backend.language import route
import hashlib
ROOT=Path(__file__).resolve().parent

def read(name):
    return json.loads((ROOT/"reports"/name).read_text(encoding="utf8"))

def check_classifier(file, expected, per_class):
    report = read(file)
    n = len(report["labels"])
    assert report["per_group"]["test"] == per_class
    scores = []
    for kind in ("baseline","classifier"):
        result = report[kind]
        cm = result["confusion"]
        assert len(cm) == n and all(len(r) == n and sum(r) == per_class for r in cm)
        hits = sum(cm[i][i] for i in range(n))
        assert isclose(hits / (n * per_class), result["accuracy"], abs_tol=1e-6)
        f1 = sum(2 * cm[i][i] / (per_class + sum(row[i] for row in cm)) for i in range(n)) / n
        assert isclose(f1, result["macro_f1"], abs_tol=1e-6)
        scores.append(round(f1,3))
    assert scores == expected
    accepted = report["test_accepted"]
    assert 0 < accepted["count"] <= per_class * n
    assert isclose(accepted["correct"] / accepted["count"], accepted["accuracy"], abs_tol=1e-6)
    print(file, n * per_class, "test products, prompt and learned macro F1", *scores)


def check_mask_boundaries():
    report = read("mask-boundaries.json")
    for split in ("repeat", "additional"):
        pair = report[split]
        for field in ("photos", "annotated", "predicted", "count", "exact"):
            assert pair["before"][field] == pair["after"][field]
        for version in ("before", "after"):
            row = pair[version]
            assert row["photos"] == 120 and len(row["pixels"]) == 6
            for group, counts in row["pixels"].items():
                assert 0 <= counts["intersection"] <= counts["union"]
                assert isclose(row["iou"][group], counts["intersection"] / counts["union"])
            assert isclose(row["miou"], sum(row["iou"].values()) / 6)
        print(split, "mask mIoU", *(format(pair[k]["miou"], ".2%") for k in ("before","after")))


def check_targeted():
    report = read("targeted-segmentation.json")
    assert sum(report["mined"].values()) == 1280
    assert report["errors"] == 1280 - report["mined"]["ordinary"]
    assert report["training"] == 768 and report["validation"] == 128
    for side in ("before","after"):
        row = report[side]
        assert row["photos"] == 240 and len(row["pixels"]) == 6
        assert 0 <= row["exact"] <= row["count"] <= row["photos"]
        for key, values in row["pixels"].items():
            assert isclose(values["intersection"]/values["union"], row["iou"][key])
        assert isclose(sum(row["iou"].values())/6, row["miou"])
        matched = row["annotated"] - sum(row["missed_"+k] for k in row["pixels"])
        assert matched == row["predicted"] - sum(row["extra_"+k] for k in row["pixels"])
    a, b, pairs = report["before"], report["after"], report["paired"]
    for field in ("exact", "count"):
        assert b[field]-a[field] == pairs[field+"_won"]-pairs[field+"_lost"]
    assert report["qualified"] == (b["miou"] > a["miou"] and all(
        b[key] >= a[key] for key in ("typed_hits", "exact", "count")))
    print("Targeted detector mIoU", format(a["miou"], ".2%"), format(b["miou"], ".2%"))


def check():
    check_targeted()
    check_mask_boundaries()
    from ml.build_dashboard import OUTPUT, bundle
    check_classifier("garment-type.json", [.784,.850], 90)
    scan = read("garment-scanner.json")
    for field, count in scan["total"].items():
        assert count == sum(r.get(field, 0) for r in scan["per_class"].values())
    total = scan["total"]
    assert total["after"] == total["before"] + total["gained"] - total["lost"]
    assert OUTPUT.read_text(encoding="utf8") == bundle(), "Run python -m ml.build_dashboard"
    check_classifier("product-results.json", [.867,.956], 150)
    check_classifier("shoe-type-results.json", [.699,.841], 90)
    worn = read("worn-outfits.json")
    counts = worn["counts"]
    assert counts["photos"] == 120 and worn["training_crops"] == 75838
    assert sum(worn["missing"].values()) == counts["annotated"] - counts["matched_after"]
    assert sum(worn["extra"].values()) == counts["predicted"] - counts["matched_after"]
    assert counts["improved"] + counts["worse"] <= sum(worn["changes"].values())
    for phase in ("before", "after"):
        assert 0 <= counts["exact_" + phase] <= counts["photos"]
        assert 0 <= counts["matched_" + phase] <= min(counts["annotated"], counts["predicted"])
    print("Worn outfits, exact category sets out of 120", counts["exact_before"], counts["exact_after"])
    test=read("parsing-robust-results.json")["test"]
    cm=test["confusion"]
    assert sum(map(sum,cm))==test["n"]*128*192
    ious=[]
    for j,name in enumerate(["other","upper","lower","dress"]):
        hit=cm[j][j]
        union=sum(cm[j])+sum(row[j] for row in cm)-hit
        ious.append(hit/union)
        assert isclose(ious[-1],test["iou"][name])
    miou=sum(ious[1:])/3
    assert isclose(miou,test["mean_clothing_iou"]) and round(miou*100,2)==56.17
    print(f"ATR on {test['n']} images, clothing mIoU {miou:.2%}")
    base=read("ranking-dedup.json")
    result=read("conditional-results.json")[str(base["seed"])]
    assert base["queries"]==result["queries"]==1984 and base["candidates"]==10
    assert isclose(base["pair_model"]["recall@3"],result["baseline"]["recall3"])
    values=[3/base["candidates"],base["cosine"]["recall@3"],result["baseline"]["recall3"],result["conditional"]["recall3"]]
    assert [round(v*100,2) for v in values]==[30,51.11,54.18,58.87]
    print("10-way Recall@3, random / cosine / original / conditional",*(f"{v:.2%}" for v in values))
    challenge=read("challenge-results.json")
    digest=hashlib.sha256((ROOT/"backend/language.py").read_text(encoding="utf8").encode()).hexdigest()
    assert digest==challenge["router_sha256"],"Router changed. Preserve the original report and use fresh prompts."
    cases=[(q,goal,route(q)[0]) for goal,qs in CHALLENGE.items() for q in qs]
    assert cases==[(r["question"],r["expected"],r["predicted"]) for r in challenge["results"]]
    assert len(cases)==challenge["count"]==32
    assert sum(g==p for _,g,p in cases)==challenge["correct"]==25
    assert sum(p is None for _,_,p in cases)==challenge["abstained"]==5
    print("Router 25 correct, 5 abstentions, 2 errors")

if __name__=="__main__":
    if not __debug__:raise SystemExit("Run with assertions enabled")
    check()
