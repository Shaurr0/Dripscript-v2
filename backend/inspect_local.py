"""Short-lived local workers keep extra model weights out of the web process."""
from pathlib import Path
import io, json, os, sys, tempfile
from PIL import Image

ROOT=Path(__file__).resolve().parent.parent
sys.path.insert(0,str(ROOT/".venv/cpu"))
os.environ.update(OMP_NUM_THREADS="4",OPENBLAS_NUM_THREADS="2",HF_HUB_OFFLINE="1",
    YOLO_CONFIG_DIR=str(ROOT/"data/yolo-config"),YOLO_OFFLINE="true",YOLO_AUTOINSTALL="false")


def inspect(photo, method):
    if method=="fashion":
        from backend.fashion_model import predict
        return {"categories":predict(photo)}
    if method=="logo":
        from backend.logo_models import candidates
        return {"logos":[hit for hit in candidates(photo) if hit["accepted"]][:4]}
    if method=="describe":
        from backend.local_vlm import describe_file,vision_name
        with tempfile.TemporaryDirectory(dir=ROOT/"data") as tmp:
            photo.thumbnail((448,448))
            path=Path(tmp)/"item.jpg"
            photo.save(path,quality=94)
            return {"description":describe_file(path),"model":vision_name()}
    raise ValueError(method)


if __name__=="__main__":
    photo=Image.open(io.BytesIO(sys.stdin.buffer.read())).convert("RGB")
    print(json.dumps(inspect(photo,sys.argv[1])))
