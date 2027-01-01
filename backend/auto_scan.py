"""Locate clothes, check product and isolated crop categories, then infer details."""
from PIL import Image, ImageOps
import numpy as np

from backend.category_routing import family, family_scores


def classify(image):
    from backend.phone import scan_model, torch, names
    from backend.probes import decide
    model, prep, bank = scan_model()
    with torch.inference_mode():
        padded = ImageOps.pad(image, (384,384), color=(128,128,128))
        views = torch.stack([prep(image), prep(padded)]).to(bank.device)
        feature = model.encode_image(views, normalize=True).mean(0)
        probe = decide("category", feature)
        scores = (feature @ bank.T).tolist()
    first, margin = family_scores(names, scores)
    agreed = probe and probe["accepted"] and family(probe["label"]) == first
    # Margins are heuristics for accepting a split, never probabilities.
    return first, margin >= (.008 if agreed else .035)


def gap(cut):
    """Find a clear vertical gutter between side-by-side flat lays."""
    if cut is None:
        return None
    a = np.asarray(cut.getchannel("A").resize((128,128))) > 150
    occupied = np.flatnonzero(a.any(axis=0))
    if len(occupied)<2:
        return None
    i = np.diff(occupied).argmax()
    l, r = occupied[i:i+2]
    if r-l >= 5 and min(a[:,:l+1].mean(),a[:,r:].mean())>.08:
        return float(l+r)/256
    return None


def regions(image, cut, parsed=None):
    from backend.palette import estimate
    w,h = image.size
    consistent = None
    def pair(x=None, y=None, masks=None):
        nonlocal consistent
        boxes = [(0,0,x or w,y or h),(x or 0,y or 0,w,h)]
        if any(min(r-l,b-t)<24 for l,t,r,b in boxes):
            return []
        labels = []
        for i,box in enumerate(boxes):
            region = image.crop(box)
            if masks is not None:
                # Reduce background, face and footwear bias in full-length shots.
                mask = Image.fromarray(masks[i]).resize(image.size,Image.Resampling.NEAREST)
                bounds = mask.crop(box).getbbox()
                if bounds:
                    region = region.crop(bounds)
            labels.append(classify(region))
        if not all(ok for _,ok in labels):
            return []
        a,b = [part for part,_ in labels]
        if not x and a==b:
            consistent = a
        if x:
            if a==b or "Single item" in (a,b):
                return []
        elif (a,b) not in (("Top","Bottom"),("Bottom","Footwear")):
            return []
        return list(zip(boxes,(a,b)))

    gutter = gap(cut)
    if gutter:
        result = pair(x=round(gutter*w))
        if result:
            return None, result

    split = estimate(cut)
    proposals = [(split,None)]
    if parsed and .22 <= parsed["split"] <= .78:
        proposals.append((parsed["split"],parsed.get("masks")))
    for boundary, masks in proposals:
        y = round(boundary*h)
        result = pair(y=y, masks=masks)
        if not result:
            if consistent:
                break
            continue
        if result[1][1]=="Bottom" and h-y>=100:
            # Only detach shoes if the remaining legs still read as bottoms.
            lower = cut.crop(result[1][0]) if cut else None
            ankle = estimate(lower)
            z = y+round((ankle if .65<=ankle<=.9 else .8)*(h-y))
            legs,feet = (0,y,w,z),(0,z,w,h)
            if h-z>=24 and classify(image.crop(feet))==("Footwear",True) and classify(image.crop(legs))==("Bottom",True):
                result[1:] = [(legs,"Bottom"),(feet,"Footwear")]
        return (y/h if result[0][1]=="Top" else None), result
    part, confident = classify(image)
    return None, [((0,0,w,h),part if confident else "Single item")]


def detect(image, cut, full):
    from backend.instance_scan import propose as locate
    from backend.palette import remove
    from backend.product_scan import load_head, verify
    crops = locate(image)
    product = verify(image, crops, load_head())
    if product:
        return None, describe_product(image, crops, product, full)
    if crops:
        from backend.instance_scan import clean_cutout
        rows = describe(crops, full)
        for row in rows:
            row["region"] = clean_cutout(row["region"], image.size)
        return None, rows
    if cut is None:
        cut = remove(image)
    return legacy(image, cut, full)


def describe_product(image, crops, product, full):
    """Keep the original detector mask where possible and use the verified menu."""
    from backend.attributes import attributes
    from backend.palette import colors, remove, footwear_color
    from backend.cutouts import attach, restore_product_detail
    part = product["label"]
    if len(crops) == 1:
        row, = describe(crops, full, product_part=part)
    else:
        # For a missed product or verified shoe pair, retain the whole photo.
        # The individual crop rectangles no longer have their original offsets.
        cut = remove(image)
        row, = attributes(image,part,.5,full,colors(cut or image),cut)
        attach([row],image,cut,None)
    if len(crops) == 1:
        row["region"] = restore_product_detail(row["region"])
    row["evidence"]["Product"] = {k:v for k,v in product.items() if k not in ("shoe", "subtype")}
    if product.get("subtype"):
        apply_garment_type(row, product["subtype"], part)
    if part == "Footwear":
        color = row["predicted"]["Color"]
        revised = footwear_color(row["region"], color)
        if revised != color:
            row["predicted"]["Color"] = revised
            row["alternatives"]["Color"] = color
    if part == "Footwear" and product.get("shoe"):
        apply_shoe_type(row, product["shoe"])
    return [row]


def apply_garment_type(row, match, group):
    from backend.garment_types import GROUPS
    old = row["predicted"]["Type"]
    label = match["label"]
    if label not in GROUPS.get(group, ()) or label not in row["menus"]["Type"]:
        return
    # Keep specialized labels outside the training vocabulary, e.g. Henley.
    if old != "Unknown" and old not in GROUPS[group]:
        return
    # Only break a close call when the crop already offered this alternative.
    if old not in ("Unknown", label) and (
            row["alternatives"].get("Type") != label or match["margin"] < .30):
        return
    row["evidence"]["Garment type"] = dict(match, original=old)
    row["predicted"]["Type"] = label
    if old not in ("Unknown", label):
        row["alternatives"]["Type"] = old
    elif row["alternatives"].get("Type") == label:
        row["alternatives"].pop("Type")
    if label in ("Skirt", "Shorts", "Leggings") and "Cut" in row["predicted"]:
        row["predicted"]["Cut"] = "Unknown"
        row["alternatives"].pop("Cut", None)
        row["evidence"].pop("Cut", None)


def apply_shoe_type(row, match):
    """Retain the crop prediction for review when the whole photo disagrees."""
    from backend.product_scan import SHOE_TYPES
    old = row["predicted"]["Type"]
    label = match["label"]
    row["menus"]["Type"] = [*SHOE_TYPES, "Shoes"]
    row["evidence"]["Footwear"] = dict(match, original=old)
    if old == label:
        row["alternatives"].pop("Type", None)
    else:
        row["predicted"]["Type"] = label
        if old not in ("Unknown", "Shoes"):
            row["alternatives"]["Type"] = old
        elif row["alternatives"].get("Type") == label:
            row["alternatives"].pop("Type")


def describe(crops, full, *, product_part=None):
    from backend.attributes import attributes
    from backend.palette import colors
    records = []
    for part, confidence, region in crops:
        # Hide other clothes from the classifier but preserve original RGB for review.
        flat = Image.new("RGB", region.size, (190,190,190))
        flat.paste(region, mask=region.getchannel("A"))
        row, = attributes(flat, product_part or part, .5, full, colors(region), region,
                          verify_family=product_part is None and len(crops) == 1,
                          worn=product_part is None and len(crops) > 1)
        row["region"] = region
        if (part == "One piece" and region.info.get("upper_edge") and not product_part
                and "Routing" not in row["evidence"]):
            # The upper half of a dress and the waistband of a skirt can both
            # be out of frame. Do not infer hidden sleeves or neckline.
            row["evidence"]["Partial"] = dict(label="Upper edge cropped", accepted=False)
            row["menus"]["Type"] = ["Skirt", "Dress", "Jumpsuit"]
            for field in ("Neckline", "Sleeves", "Fit"):
                row["predicted"].pop(field, None)
                row["menus"].pop(field, None)
                row["alternatives"].pop(field, None)
                row["evidence"].pop(field, None)
        row["evidence"]["Segmentation"] = dict(label="YOLO11s-seg / "+part,
                                              confidence=confidence, accepted=True)
        records.append(row)
    return records


def legacy(image, cut, full):
    from backend.attributes import attributes
    from backend.palette import colors
    from backend.cutouts import attach
    from backend.garment_masks import parse, masked
    from backend.shoe_regions import propose
    proposed = propose(image,classify)
    if proposed is not None:
        split, pieces = proposed
    else:
        parsed = parse(image)
        split, raw = regions(image, cut, parsed)
        aligned = parsed and split is not None and abs(split-parsed["split"]) <= .04
        pieces = [(box,part,parsed["masks"][i] if aligned and i<2 else None)
                  for i,(box,part) in enumerate(raw)]
    records = []
    for box, part, mask in pieces:
        rgb = image.crop(box)
        segment = cut.crop(box) if cut else None
        if mask is not None:
            candidate = masked(image,mask).crop(box)
            if candidate.getchannel("A").getbbox():
                segment = candidate
        rows = attributes(rgb,part,.5,full,colors(segment or rgb),segment)
        attach(rows,rgb,segment,None)
        records.extend(rows)
    return split, records
