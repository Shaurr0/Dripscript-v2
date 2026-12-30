import re
from functools import lru_cache

FIELDS = ("Brand","Purchased from","Made in","Size","Material","Product code")
PATTERNS = {
    "Brand": r"^BRAND\s*[:.-]?\s+(.{2,60})$",
    "Made in": r"^(?:MADE|MANUFACTURED)\s*IN\s*[:.-]?\s*([A-Z][A-Z .'-]{1,35})$",
    "Size": r"^(?:SIZE\s*[:.-]?\s*)?(XXXS|XXS|XS|S|M|L|X{1,4}L|[2-6]XL)$",
    "Product code": r"^(?:SKU|STYLE|ARTICLE|ART|ITEM|PRODUCT CODE)\s*[.:#-]?\s*([A-Z0-9][-A-Z0-9./]{3,30})$",
}
FIBER = r"(100|[1-9]?\d)\s*%\s*(COTTON|POLYESTER|ELASTANE|SPANDEX|LINEN|WOOL|NYLON|RAYON|SILK|VISCOSE|ACRYLIC|MODAL|LYCRA)\b"


def parse(lines):
    hints = {}
    fibers = []
    for line in lines:
        s = line.strip().upper()
        for key,pattern in PATTERNS.items():
            m = re.match(pattern,s)
            if m:
                hints.setdefault(key,m[1].strip())
        if re.fullmatch(r"SIZE\s*[:.-]?\s*\d{1,3}",s):
            hints["Size"] = re.search(r"\d+",s)[0]
        fibers.extend(re.findall(FIBER,s))
    if fibers and sum(int(n) for n,_ in fibers)==100:
        hints["Material"] = ", ".join(f"{n}% {f.title()}" for n,f in fibers)
    return hints


@lru_cache(1)
def engine():
    from rapidocr_onnxruntime import RapidOCR
    return RapidOCR()


def read_tag(image):
    import numpy as np
    rows,_ = engine()(np.asarray(image)[:,:,::-1].copy())
    lines = [r[1] for r in rows or []]
    return {"lines":lines,"suggestions":parse(lines)}
