from functools import lru_cache
from pathlib import Path
import colorsys
import numpy as np
from PIL import Image


@lru_cache(1)
def session():
    import onnxruntime as ort
    path = Path(__file__).parent.parent/"data/u2netp.onnx"
    opts = ort.SessionOptions()
    opts.intra_op_num_threads = 2
    opts.enable_cpu_mem_arena = False
    return ort.InferenceSession(str(path), sess_options=opts, providers=["CPUExecutionProvider"])


def remove(image):
    model = session()
    rgb = np.asarray(image.convert("RGB").resize((320,320)), dtype=np.float32)
    data = (rgb/max(1.,rgb.max()) - [.485,.456,.406]) / [.229,.224,.225]
    feed = {model.get_inputs()[0].name: data.transpose(2,0,1)[None].astype("float32")}
    mask = model.run([model.get_outputs()[0].name], feed)[0][0,0]
    if (mask>.6).mean() < .02:
        return None
    alpha = Image.fromarray((mask.clip(0,1)*255).astype("uint8")).resize(image.size)
    cut = image.convert("RGBA")
    cut.putalpha(alpha)
    return cut


def name(rgb):
    h,s,v = colorsys.rgb_to_hsv(*(rgb/255))
    h *= 360
    if v < .18: return "Black"
    if s < .17: return "White" if v>.87 else "Grey"
    if 190<h<250 and s < .21 and .4 < v < .75: return "Blue grey"
    if h<15 or h>=345: return "Pink" if s<.55 and v>.75 else "Red"
    if h<48: return "Beige" if s<.38 else ("Brown" if v<.7 else "Orange")
    if h<70: return "Yellow"
    if h<168: return "Green"
    if h<195: return "Turquoise" if v>.65 else "Teal"
    if h<250: return "Navy" if v<.44 else ("Light blue" if v>.68 and s<.55 else "Blue")
    return "Purple" if h<300 else "Pink"


def dominant(region):
    im = region.convert("RGBA")
    im.thumbnail((160,160))
    a = np.asarray(im)
    y,x = np.indices(a.shape[:2])
    weight = np.exp(-4*((x/im.width-.5)**2+(y/im.height-.5)**2))
    valid = a[:,:,3]>160
    if valid.sum()<20:
        return ("Unclear","#808080")
    p,w = a[valid,:3].astype(float),weight[valid]
    # Deterministic weighted k-means, then combine shades by colour family.
    centers = p[np.argsort(p.mean(1))[np.linspace(0,len(p)-1,6,dtype=int)]]
    for _ in range(10):
        group = ((p[:,None]-centers)**2).sum(2).argmin(1)
        for i in range(len(centers)):
            sel = group==i
            if sel.any():
                centers[i] = np.average(p[sel],axis=0,weights=w[sel])
    mass = np.bincount(group,weights=w,minlength=len(centers))
    labels = np.array([name(c) for c in centers])
    label = max(dict.fromkeys(labels),key=lambda key: mass[labels==key].sum())
    sel = labels==label
    rgb = np.average(centers[sel],axis=0,weights=mass[sel])
    return str(label), "#%02X%02X%02X" % tuple(rgb.round().astype(int))


def shoe_neutral(label, brightness):
    """Separate shaded whites and blacks from grey on foreground shoe pixels."""
    if label == "Grey" and len(brightness) == 5:
        _, q25, median, q75, q90 = brightness
        if median >= 195 and q75 >= 210 and q90 >= 220:
            return "White"
        if q25 <= 50 and median <= 70 and q75 < 120:
            return "Black"
    return label


def footwear_color(region, original):
    if original != "Grey" or region.mode != "RGBA":
        return original
    pixels = np.asarray(region)
    rgb = pixels[pixels[:,:,3] > 160, :3]
    if len(rgb) < 20:
        return original
    return shoe_neutral(original, np.percentile(rgb.mean(1), [10,25,50,75,90]))


def colors(image, waist=None):
    if waist is None:
        return [dominant(image)]
    w,h = image.size
    y = round(waist*h)
    # Restrict sampling to the body, excluding transparent margins and head.
    if image.mode=="RGBA":
        bounds = image.getchannel("A").point(lambda v: 255 if v>160 else 0).getbbox()
        if bounds:
            l,t,r,b = bounds
            t += int(max(0,y-t)*.30)
            if t < y < b:
                sample = image.crop((l,t,r,b))
                a = np.array(sample)
                visible = a[:,:,:3][a[:,:,3]>160]
                if len(visible)>100:
                    # Correct mild colour casts only when bright neutral highlights exist.
                    white = np.percentile(visible,92,axis=0)
                    if white.min()>205 and white.max()>240:
                        a[:,:,:3] = np.clip(a[:,:,:3]*(255/white),0,255)
                        sample = Image.fromarray(a)
                image = sample
                y -= t
                w,h = image.size
    return [dominant(image.crop((0,0,w,y))),dominant(image.crop((0,y,w,h)))]


def estimate(cut):
    """Find a strong horizontal colour change inside the foreground."""
    if cut is None:
        return .53
    im = cut.copy()
    im.thumbnail((400,400))
    a = np.asarray(im)
    mask = a[:,:,3]>160
    ys,xs = np.where(mask)
    if len(xs)<100:
        return .53
    start,end = np.percentile(ys,[1,99]).astype(int)
    height = end-start
    center = np.median(xs)
    width = max(3,int(np.std(xs)*.85))
    core = mask & (abs(np.arange(im.width)-center)<width)
    radius = max(2,int(height*.045))
    best = (0,.53)
    for y in range(start+int(.39*height),start+int(.88*height)):
        above = a[y-radius:y,:,:3][core[y-radius:y]]
        below = a[y:y+radius,:,:3][core[y:y+radius]]
        if min(len(above),len(below))<radius*width:
            continue
        contrast = np.linalg.norm(np.median(above,0)-np.median(below,0))
        if contrast>best[0] and contrast>35:
            best = contrast,y/im.height
    return best[1]


