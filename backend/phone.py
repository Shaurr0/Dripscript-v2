from functools import lru_cache
import hashlib
import json
import logging
import os
import sys
from backend.scanner import ROOT, ImageOps, torch

names = ["T-shirt", "button-up shirt", "kurta", "dress", "jeans", "trousers",
         "shorts", "jacket", "sweatshirt", "shoes", "sandals", "backpack"]
templates = ["a photo of a {}", "a {} lying flat on a bed", "a close-up photo of a {}"]


TEXT_CACHE = ROOT / "runs/scan-text.safetensors"
CHECKPOINT = ROOT / "data/clip.safetensors"
DETAIL_TEMPLATES = ("a person wearing {}", "a photo of {}")


def text_key(values, forms):
    data = json.dumps(["ViT-B-32-v1", values, forms], ensure_ascii=True)
    return hashlib.sha256(data.encode("ascii")).hexdigest()


def checkpoint_digest():
    stat = CHECKPOINT.stat()
    return _digest(CHECKPOINT, stat.st_size, stat.st_mtime_ns)


@lru_cache(1)
def _digest(path, size, modified):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


@lru_cache(1)
def fixed_text():
    """Read only precomputed public scanner menus. Never persist a request."""
    if not TEXT_CACHE.is_file():
        return {}
    from safetensors import safe_open
    try:
        if TEXT_CACHE.stat().st_size > 2_000_000:
            raise ValueError("Oversized text cache")
        with safe_open(TEXT_CACHE, framework="pt", device="cpu") as store:
            if (store.metadata() or {}).get("checkpoint") != checkpoint_digest():
                raise ValueError("Different CLIP checkpoint")
            result = {k:store.get_tensor(k).clone() for k in store.keys()}
        for matrix in result.values():
            if (matrix.dtype != torch.float32 or matrix.ndim != 2 or matrix.size(1) != 512
                    or not torch.isfinite(matrix).all()):
                raise ValueError("Invalid text vectors")
        return result
    except Exception as exc:
        logging.getLogger(__name__).warning("Recomputing scan text (%s)", type(exc).__name__)
        return {}


@lru_cache(1)
def tokenizer():
    import open_clip
    return open_clip.get_tokenizer("ViT-B-32")


def text_vectors(model, device, values, forms):
    # Only the desktop CPU path uses the precomputed vectors. Keep training unchanged.
    if torch.device(device).type == "cpu":
        cached = fixed_text().get(text_key(values, forms))
        if cached is not None and cached.size(0) == len(values):
            return cached
    texts = [form.format(v) for v in values for form in forms]
    tokens = tokenizer()(texts).to(device)
    encoded = encode_batch(model, tokens).reshape(len(values), len(forms), -1)
    return torch.nn.functional.normalize(encoded.mean(1))


def encode_batch(model, tokens):
    if not hasattr(model, "encode_text"):
        model, _, _ = load_model()
    return torch.cat([model.encode_text(chunk, normalize=True) for chunk in tokens.split(4)])


@lru_cache(maxsize=1)
@torch.no_grad()
def load_model():
    _fast_vision.cache_clear()
    import open_clip
    device = "cuda" if torch.cuda.is_available() else "cpu"
    checkpoint = str(CHECKPOINT)
    if sys.platform == "win32" and device == "cpu":
        # The native ViT-B-32 file matches the model exactly. On low-commit
        # Windows machines avoid mapping a second full copy of its storage.
        from safetensors import safe_open
        model, _, preprocess = open_clip.create_model_and_transforms(
            "ViT-B-32", pretrained=checkpoint, load_weights=False, device=device)
        with safe_open(checkpoint, framework="pt", backend="pread") as weights:
            params = model.state_dict()
            if set(params) != set(weights.keys()):
                raise RuntimeError("Expected the local ViT-B-32 checkpoint")
            for name, target in params.items():
                value = weights.get_tensor(name)
                if target.shape != value.shape:
                    raise RuntimeError("Unexpected shape for "+name)
                target.copy_(value)
                del value
    else:
        model, _, preprocess = open_clip.create_model_and_transforms(
            "ViT-B-32", pretrained=checkpoint, device=device)
    model.eval()
    return model, preprocess, text_vectors(model, device, names, templates)


@lru_cache(1)
def _fast_vision():
    try:
        from backend import fast_clip
        bank = fixed_text().get(text_key(names, templates))
        if (bank is not None and bank.size(0) == len(names)
                and checkpoint_digest() == fast_clip.SHA256):
            return fast_clip.Encoder(CHECKPOINT), fast_clip.preprocess, bank
    except Exception as exc:
        logging.getLogger(__name__).warning("Using full CLIP (%s)", type(exc).__name__)
    return None


def scan_model():
    if (sys.platform == "win32" and os.getenv("DS_FAST_SCAN") != "0"
            and not load_model.cache_info().currsize and not torch.cuda.is_available()):
        fast = _fast_vision()
        if fast is not None:
            return fast
    return load_model()


@torch.inference_mode()
def scan(image):
    model, preprocess, text = scan_model()
    image = ImageOps.exif_transpose(image).convert("RGB")
    views = torch.stack([preprocess(image.rotate(angle,expand=True)) for angle in (0,90,180,270)])
    embeddings = model.encode_image(views.to(text.device), normalize=True)
    scores = (embeddings @ text.T).mean(0)
    return [(names[i], scores[i].item()) for i in scores.argsort(descending=True)[:3]]

TOP = {
    "Henley": "collarless Henley shirt with a short row of buttons below the neckline",
    "Sweatshirt": "plain long sleeve crewneck sweatshirt with ribbed cuffs and waistband",
    "Long sleeve tee": "thin long sleeve T-shirt",
    "T-shirt": "short sleeve T-shirt",
    "Polo": "polo shirt with a folded collar",
    "Shirt": "button down collared shirt",
    "Hoodie": "hooded sweatshirt",
    "Sweater": "knitted sweater",
    "Jacket": "outerwear jacket",
    "Kurta": "long Indian kurta tunic",
    "Tank": "sleeveless tank top",
}
BOTTOM = {
    "Jeans": "denim jeans with denim seams and pockets",
    "Chinos": "cotton chino pants",
    "Dress pants": "tailored formal trousers",
    "Cargo pants": "cargo pants with large thigh pockets",
    "Joggers": "sweatpants or jogger pants",
    "Track pants": "athletic track pants",
    "Leggings": "stretch leggings",
    "Shorts": "shorts",
    "Skirt": "skirt",
}
FITS = {
    "Skinny": "skin tight from thigh to ankle",
    "Slim": "slim fitting with narrow legs",
    "Straight": "straight cut with constant width from knee to hem",
    "Baggy": "oversized baggy loose through thighs and legs",
    "Relaxed": "relaxed fit with roomy thighs",
    "Wide-leg": "wide leg from hip to hem",
    "Tapered": "tapered leg narrowing toward ankle",
    "Bootcut": "bootcut fitted at the knee with slightly wider hems",
    "Flared": "bell bottoms flaring dramatically below the knee",
}


@lru_cache(maxsize=24)
def prompts(values):
    net, _, bank = scan_model()
    return text_vectors(net, bank.device, values, DETAIL_TEMPLATES)


@torch.inference_mode()
def rank(region, options):
    net, prep, bank = scan_model()
    padded = ImageOps.pad(region, (384,384), color=(128,128,128))
    views = torch.stack([prep(region),prep(padded)]).to(bank.device)
    scores = net.encode_image(views,normalize=True).mean(0) @ prompts(tuple(options.values())).T
    return sorted(zip(options,scores.tolist()), key=lambda pair: -pair[1])


def summary(title, ranked):
    (a,x),(b,y) = ranked[:2]
    return f"{title} · {a}" + (f"  /  {b} ?" if x-y < .02 else "")


def describe(image, outfit, waist, full, bottom_only=False):
    w,h = image.size
    rows = []
    if outfit:
        cut = round(h*waist)
        rows.append(summary("Top",rank(image.crop((0,0,w,cut)),TOP)))
        if waist > .82 and not full:
            return "\n".join(rows + ["Bottom unclear · Include more of the legs"])
        lower = image.crop((0,cut,w,h))
    elif bottom_only:
        lower = image
    else:
        coarse = scan(image)
        label = coarse[0][0]
        if label in ("T-shirt","sweatshirt","button-up shirt","kurta","jacket"):
            return summary("Top",rank(image,TOP))
        if label not in ("jeans","trousers","shorts"):
            return summary("Item",coarse)
        lower = image
    pants = rank(lower,BOTTOM)
    rows.append(summary("Bottom",pants))
    if pants[0][0] not in ("Skirt","Shorts","Leggings"):
        if full:
            fabric = "jeans" if pants[0][0]=="Jeans" else "pants"
            rows.append(summary("Possible cut",rank(lower,{k:f"{fabric}, {v}" for k,v in FITS.items()})))
        else:
            rows.append("Cut unknown · Show both legs down to the hems")
    return "\n".join(rows)


