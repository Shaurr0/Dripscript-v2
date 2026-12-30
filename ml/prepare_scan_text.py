"""Precompute the fixed public scan menus once, without reading any photos."""
import os
import sys
from pathlib import Path
from unittest.mock import patch

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / ".venv/cpu"))
os.environ["CUDA_VISIBLE_DEVICES"] = ""

from safetensors.torch import save_file, load_file
from backend.attributes import FOOTWEAR, SPECIAL, field_choices
from backend.category_routing import PRODUCT_LABELS
from backend import phone


def menus():
    yield PRODUCT_LABELS
    for options in (phone.TOP, phone.BOTTOM, FOOTWEAR):
        yield tuple(options.values())
    for _, options in SPECIAL.values():
        yield tuple(options.values())
    yield tuple(phone.names)
    yield tuple("pants, "+value for value in phone.FITS.values())
    for noun in ("top", "bottoms", "shoes", "garment"):
        yield tuple(field_choices(noun, "Pattern").values())
        if noun in ("top","garment"):
            for field in ("Neckline", "Sleeves", "Fit"):
                yield tuple(field_choices(noun, field).values())


@phone.torch.inference_mode()
def main():
    phone.torch.set_num_threads(4)
    with patch.object(phone,"fixed_text",return_value={}):
        _, _, bank = phone.load_model()
        assert bank.device.type == "cpu"
        cache = {phone.text_key(phone.names,phone.templates):bank}
        for values in menus():
            cache[phone.text_key(values,phone.DETAIL_TEMPLATES)] = phone.prompts(values)
    target = phone.TEXT_CACHE
    target.parent.mkdir(exist_ok=True)
    tmp = target.with_suffix(".tmp")
    save_file(cache, tmp, metadata={"checkpoint":phone.checkpoint_digest()})
    saved = load_file(tmp)
    assert all(phone.torch.equal(saved[k],v) for k,v in cache.items())
    tmp.replace(target)
    print("Saved", len(cache), "public menus", target.stat().st_size, "bytes")


if __name__ == "__main__":
    main()
