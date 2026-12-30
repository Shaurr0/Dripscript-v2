"""Display-only derivatives. Never replace the original used for recognition."""
import io
from PIL import Image


def attach(records, image, cut, parsed):
    """Carry the alpha channel through the private PNG draft, preserving its RGB."""
    from backend.garment_masks import masked
    for i, record in enumerate(records):
        source = masked(image, parsed["masks"][i]) if parsed else cut
        if source is None:
            continue
        region = record["region"]
        y = image.height - region.height if i else 0
        alpha = source.getchannel("A").crop((0, y, region.width, y + region.height))
        if alpha.getextrema()[1] > 150:
            record["region"] = region.convert("RGBA")
            record["region"].putalpha(alpha)


def restore_product_detail(region):
    """Repair tiny enclosed mask holes only on verified bright-background products."""
    if region.mode != "RGBA":
        return region
    import cv2
    import numpy as np
    rgba = np.asarray(region)
    missing = np.uint8(rgba[:,:,3] == 0)
    count, ids, stats, _ = cv2.connectedComponentsWithStats(missing, connectivity=8)
    if count <= 1:
        return region
    # Exterior background and real white gaps between laces or straps stay clear.
    x, y, width, height, area = stats.T
    inside = (x > 0) & (y > 0) & (x+width < region.width) & (y+height < region.height)
    limited = inside & (area <= .01 * missing.size)
    limited[0] = False
    if not limited.any():
        return region
    dark = np.bincount(ids[rgba[:,:,:3].min(axis=2) < 225], minlength=count)
    fill = limited & (dark >= .95 * area)
    if not fill.any() or area[fill].sum() > .025 * missing.size:
        return region
    result = region.copy()
    alpha = rgba[:,:,3].copy()
    alpha[fill[ids]] = 255
    result.putalpha(Image.fromarray(alpha))
    return result


def render(region):
    if region.mode != "RGBA":
        return None
    alpha = region.getchannel("A")
    bounds = alpha.point(lambda v: 255 if v > 100 else 0).getbbox()
    if not bounds:
        return None
    result = region.crop(bounds)
    result.paste((0, 0, 0, 0), mask=result.getchannel("A").point(lambda v: 255 if v < 24 else 0))
    result.info.clear()
    buf = io.BytesIO()
    result.thumbnail((900, 900))
    result.save(buf, "PNG")
    return buf.getvalue()
