"""Train on real masked clothing using the same two CLIP views as Auto."""
from collections import Counter, defaultdict
import numpy as np
from PIL import Image, ImageDraw, ImageOps
from pycocotools import mask
import torch
from backend import phone
from backend.worn import LABELS
from ml.prepare_instances import SOURCE, ROOT, records


def regions():
    folder = SOURCE / "yolo-2048-256/images/train"
    files = {int(p.stem): p for p in folder.glob("*.jpg")}
    if len(files) != 2048:
        raise ValueError("Run python -m ml.prepare_instances with defaults first")
    annotations = defaultdict(list)
    for ann in records(SOURCE / "instances_attributes_train2020.json", "annotations"):
        if (ann["image_id"] in files and ann["category_id"] < len(LABELS)
                and not ann["iscrowd"] and ann["area"] >= 1500):
            annotations[ann["image_id"]].append(ann)
    for key in sorted(annotations):
        with Image.open(files[key]) as src:
            image = src.convert("RGB")
        for ann in annotations[key]:
            poly = ann["segmentation"]
            if isinstance(poly, dict):
                if isinstance(poly["counts"], list):
                    poly = mask.frPyObjects(poly, image.height, image.width)
                alpha = Image.fromarray(mask.decode(poly).astype(np.uint8)*255)
            else:
                alpha = Image.new("L", image.size)
                draw = ImageDraw.Draw(alpha)
                for points in poly:
                    if len(points) >= 6:
                        draw.polygon(points, fill=255)
            box = alpha.getbbox()
            if box:
                flat = Image.new("RGB", alpha.crop(box).size, (190,)*3)
                flat.paste(image.crop(box), mask=alpha.crop(box))
                yield flat, ann["category_id"]


@torch.inference_mode()
def train():
    torch.set_num_threads(4)
    model, prep, bank = phone.load_model()
    print(bank.device, flush=True)
    features, labels, batch = [], [], []

    def encode():
        x = torch.stack(batch).to(bank.device)
        features.append(model.encode_image(x, normalize=True).reshape(-1, 2, 512).mean(1).cpu())
        batch.clear()

    for image, label in regions():
        batch.extend([prep(image), prep(ImageOps.pad(image, (384,384), color=(128,)*3))])
        labels.append(label)
        if len(batch) == 64:
            encode()
        if len(labels) % 512 == 0:
            print(len(labels), flush=True)
    if batch:
        encode()
    x = torch.cat(features).float()
    y = torch.nn.functional.one_hot(torch.tensor(labels), len(LABELS)).float()
    center = x.mean(0)
    x -= center
    head = torch.linalg.solve(x.T @ x + .5 * torch.eye(512), x.T @ y)
    state = dict(head=head, center=center, labels=LABELS, threshold=.15, samples=len(labels))
    print(len(labels), Counter(labels), flush=True)
    target = ROOT / "runs/worn-type.pt"
    target.parent.mkdir(exist_ok=True)
    torch.save(state, target.with_suffix(".tmp"))
    target.with_suffix(".tmp").replace(target)


if __name__ == "__main__":
    train()
