from backend.phone import TOP, BOTTOM, FITS, names, scan, prompts, torch, scan_model, ImageOps
from backend.probes import decide
from backend.category_routing import PRODUCT_LABELS, bag_margin, family, family_scores, verified_part

FOOTWEAR = {
    "Sneakers": "athletic sneakers or running shoes",
    "Boots": "ankle boots or tall boots",
    "Sandals": "open toe sandals or flip flops",
    "Loafers": "slip on loafers",
    "Dress shoes": "formal oxford shoes",
    "Heels": "high heel shoes",
}

SPECIAL = {
    "Outerwear": ("Top", {"Jacket":"a jacket", "Coat":"a long coat", "Blazer":"a blazer", "Vest":"a vest"}),
    "Bag": ("Item", {"Bag":"a handbag or shoulder bag", "Backpack":"a backpack"}),
    "One piece": ("Item", {"Dress":"a dress", "Jumpsuit":"a jumpsuit or romper"}),
}

OPTIONS = {
    "Pattern": ["Solid", "Striped", "Checked", "Graphic print", "Floral", "Abstract", "Camouflage", "Polka dot"],
    "Neckline": ["Crew neck", "V-neck", "Henley button placket", "Polo collar", "Turtleneck", "Hood", "Shirt collar", "Scoop neck"],
    "Sleeves": ["Sleeveless", "Short sleeves", "Three-quarter sleeves", "Long sleeves"],
    "Fit": ["Oversized", "Regular", "Slim", "Relaxed"],
    "Style": ["Casual", "Formal", "Sportswear", "Streetwear", "Traditional"],
    "Season": ["Summer", "Winter", "Spring / autumn", "All seasons"],
    "Color": "Black|White|Grey|Navy|Blue|Blue grey|Light blue|Turquoise|Teal|Purple|Green|Yellow|Orange|Pink|Red|Beige|Brown".split("|")
}


def field_choices(noun, field):
    prefix = {"Pattern":"a fabric pattern", "Neckline":"a neckline",
              "Sleeves":"sleeve length"}.get(field, field.lower())
    return {v:f"{noun} with {prefix} of {v}" for v in OPTIONS[field]}


@torch.inference_mode()
def attributes(photo, mode, waist, full, palette, cutout=None, *, verify_family=False, worn=False):
    width, height = photo.size
    y = round(height*waist)
    if mode == "Outfit":
        pieces = [("Top", photo.crop((0,0,width,y))), ("Bottom", photo.crop((0,y,width,height)))]
    else:
        pieces = [(mode,photo)]
    model, prep, bank = scan_model()
    records = []
    for index,(part,region) in enumerate(pieces):
        short = index == 1 and waist > .82 and not full
        evidence={}
        values = {"Color":palette[index][0]}
        menus = {"Color":OPTIONS["Color"]}
        alternatives = {}
        if not short:
            padded = ImageOps.pad(region,(384,384),color=(128,128,128))
            views = torch.stack([prep(region),prep(padded)]).to(bank.device)
            feature = model.encode_image(views,normalize=True).mean(0)
            original=feature
            coarse=decide("category",original)
            if coarse:evidence["Category"]=coarse
            if verify_family:
                # Reuse the two image views already encoded for attributes.
                candidate, gap = family_scores(names, (feature @ bank.T).tolist())
                bag_gap = bag_margin((feature @ prompts(PRODUCT_LABELS).T).tolist())
                crop_group = None
                if part == "One piece" and candidate == "Top" and gap >= .055:
                    from backend.product_scan import load_head, predict as predict_group
                    head = load_head()
                    result = predict_group(feature, head) if head is not None else None
                    if result:
                        crop_group = result["label"]
                chosen = verified_part(part, candidate, gap, coarse, bag_gap, crop_group)
                if chosen != part:
                    evidence["Routing"] = dict(label=f"{part} to {chosen}", part=chosen, accepted=True,
                                               margin=round(bag_gap if chosen == "Bag" else gap, 4))
                    part = chosen
            elif part=="Single item":
                label=coarse["label"] if coarse and coarse["accepted"] else scan(photo)[0][0]
                part = family(label)
                if part == "Single item":
                    part = "Item"
        footwear = part=="Footwear"
        if footwear:
            part="Item"
        choices = FOOTWEAR if footwear else TOP if part=="Top" else BOTTOM if part=="Bottom" else dict(zip(names,names))

        if part in SPECIAL:
            part, choices = SPECIAL[part]
        detail = None
        if cutout is not None and not short:
            segment = cutout
            if len(pieces)==2:
                segment = cutout.crop((0,0,width,y) if index==0 else (0,y,width,height))
            alpha = segment.getchannel("A")
            bounds = alpha.point(lambda v: 255 if v>150 else 0).getbbox()
            if bounds:
                from PIL import Image
                flat = Image.new("RGB",segment.size,(190,190,190))
                flat.paste(segment,mask=alpha)
                detail = ImageOps.pad(flat.crop(bounds),(384,384),color=(190,190,190))
        def predict(key, candidates, enabled=True):
            menus[key] = list(candidates)
            values[key] = "Unknown"
            if short or not enabled:
                return
            scores = feature @ prompts(tuple(candidates.values())).T
            best,second = scores.argsort(descending=True)[:2].tolist()
            values[key] = menus[key][best]
            gap=float(scores[best]-scores[second])
            if gap < .02:
                alternatives[key] = menus[key][second]
            if key=="Type":
                choice=None
                if coarse and coarse["accepted"]:
                    name=coarse["label"]
                    choice=name if part=="Item" else {"button-up shirt":"Shirt"}.get(name,name.capitalize() if name!="T-shirt" else name)
                # A coarse label cannot distinguish a Henley from a tee, for example.
                if choice in candidates and (part=="Item" or (gap<.02 and choice==menus[key][second])):
                    if choice!=values[key]:alternatives[key]=values[key]
                    values[key]=choice
                elif gap<.004 and choice!=values[key]:
                    alternatives[key]=values[key]
                    values[key]="Unknown"
            if key in ("Fit","Cut"):
                probe=decide(key.lower(),original)
                if not probe:return
                evidence[key]=probe
                old=values[key]
                if old in ("Regular","Relaxed","Baggy") and gap>=.02:
                    return
                if probe["accepted"]:
                    values[key]=probe["label"]
                    if old!=values[key]:alternatives[key]=old
                elif gap<.02:
                    values[key]="Unknown"
                    alternatives[key]=old

        predict("Type", choices)
        if worn and not short:
            from backend.worn import refine
            refine(original, mode, values, choices, alternatives, evidence)
        if footwear:
            from backend.product_scan import SHOE_TYPES
            menus["Type"] = [*SHOE_TYPES, "Shoes"]
            if values["Type"] == "Unknown":
                values["Type"] = "Shoes"
        if detail is not None:
            feature = model.encode_image(prep(detail)[None].to(bank.device),normalize=True)[0]
        fields = ["Pattern"]
        if part=="Top" or values["Type"].lower()=="dress":
            fields += ["Neckline","Sleeves","Fit"]
        if part!="Item":
            fields += ["Style","Season"]
        for field in fields:
            if field in ("Style","Season"):
                menus[field] = OPTIONS[field]
                values[field] = "Unknown"
                continue
            noun = "shoes" if footwear else "top" if part=="Top" else "bottoms" if part=="Bottom" else "garment"
            predict(field,field_choices(noun, field))
        if part=="Bottom":
            predict("Cut",{k:f"pants, {v}" for k,v in FITS.items()},
                    full and values["Type"] not in ("Unknown","Shorts","Skirt","Leggings"))
        records.append(dict(part=part, region=region, predicted=values, menus=menus,
                            alternatives=alternatives, evidence=evidence, hex=palette[index][1]))
    return records
