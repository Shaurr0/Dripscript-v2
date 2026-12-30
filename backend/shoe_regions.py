"""Optional supplementary parser for outfits with visible footwear."""
from PIL import Image
from backend.garment_masks import boundary, predict_pixels, SHOE_WEIGHTS


def propose(image, classify, path=SHOE_WEIGHTS, minimum=None):
    pixels=predict_pixels(image,path,True,minimum)
    if pixels is None:
        return None
    return separate(image, classify, *pixels)


def separate(image, classify, labels, confidence):
    # Only route upright, separated garments. Leave dresses and ambiguous
    # single-piece photos to the generic scanner.
    top,legs,dress,feet = [labels==i for i in (1,2,3,4)]
    if legs.mean()<.012 or feet.mean()<.003 or dress.mean()>=.012:
        return None
    masks=[legs,feet]
    parts=["Bottom","Footwear"]
    if top.mean()>=.012:
        masks.insert(0,top)
        parts.insert(0,"Top")
    if any(confidence[m].mean()<.72 for m in masks):
        return None
    boundaries=[0]
    for above,below in zip(masks,masks[1:]):
        split,error=boundary(above,below)
        row=round(split*image.height)
        if error>.12 or row<=boundaries[-1]:
            return None
        boundaries.append(row)
    boundaries.append(image.height)
    pieces=[]
    for m,part,y,z in zip(masks,parts,boundaries,boundaries[1:]):
        alpha=Image.fromarray(m).resize(image.size, Image.Resampling.NEAREST)
        bounds=alpha.crop((0,y,image.width,z)).getbbox()
        if not bounds:
            return None
        l,t,r,b=bounds
        if min(r-l,b-t)<8:
            return None
        pad=max(2,round(max(r-l,b-t)*.06))
        box=(max(0,l-pad),max(y,y+t-pad),min(image.width,r+pad),min(z,y+b+pad))
        pieces.append((box,part,m))
    # A shoe mask alone can mistake a trouser hem for footwear.
    if classify(image.crop(pieces[-1][0]))!=("Footwear",True):
        return None
    if len(pieces)==2 and classify(image.crop(pieces[0][0]))!=("Bottom",True):
        return None
    return (boundaries[1]/image.height if len(parts)==3 else None),pieces
