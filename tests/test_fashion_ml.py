"""Integration checks against local model files and an ATR validation image."""
import io
from pathlib import Path
import sys

ROOT=Path(__file__).resolve().parent.parent
sys.path.insert(0,str(ROOT/".venv/cpu"))
from PIL import Image
import torch
import torch.nn.functional as F
from backend import garment_masks as gm
from backend import pairing
from tests.test_docker import outfit_fixture


def check_parser():
    raw=outfit_fixture()
    with Image.open(io.BytesIO(raw)) as image:
        result=gm.parse(image)
        assert result is not None,"Expected an accepted two-piece validation image"
        assert .12<=result["split"]<=.88 and result["confidence"]>=gm.MIN_CONFIDENCE
        assert not (result["masks"][0]&result["masks"][1]).any()
        assert all(c!="Unclear" for c,_ in gm.garment_colors(image,result))
        print("Validation fixture parsed",round(result["split"],3))
        assert gm.analyze(image,None,"Outfit",.71)[0]==.71


def check_pairs():
    torch.manual_seed(3)
    tops=F.normalize(torch.randn(5,512))
    bottoms=F.normalize(torch.randn(259,512))
    base=torch.load(ROOT/"runs/pair.pt",weights_only=True,map_location="cpu")
    enhanced=pairing.load()
    assert enhanced.get("version")==pairing.VERSION
    for model in (dict(weight=base),enhanced):
        matrix=pairing.matrix(tops,bottoms,model)
        for i,x in enumerate(tops):
            expected=pairing.aligned(x.expand_as(bottoms),bottoms,model)
            torch.testing.assert_close(matrix[i],expected,rtol=1e-4,atol=1e-5)
        torch.testing.assert_close(matrix.flip([0,1]),pairing.matrix(tops.flip(0),bottoms.flip(0),model),
                                   rtol=1e-4,atol=1e-5)
    print("Both pair models agree with per-item scores across 3 chunks and reversed inventories")


if __name__=="__main__":
    torch.set_num_threads(3)
    check_parser()
    check_pairs()
