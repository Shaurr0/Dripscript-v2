"""Train on real masked clothing using the same two CLIP views as Auto."""
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor
import numpy as np
from PIL import Image, ImageDraw, ImageOps
from pycocotools import mask
import torch
from backend import phone
from backend.worn import LABELS
from ml.prepare_instances import SOURCE, ROOT, records

PHOTOS = SOURCE / "yolo-0-0/images/train"


def annotations():
    files = {int(p.stem) for p in PHOTOS.glob("*.jpg")}
    if len(files) != 45623:
        raise ValueError("Run python -m ml.prepare_instances --train 0 --val 0 first")
    rows = defaultdict(list)
    for ann in records(SOURCE / "instances_attributes_train2020.json", "annotations"):
        if (ann["image_id"] in files and ann["category_id"] < len(LABELS)
                and not ann["iscrowd"] and ann["area"] >= 1500):
            rows[ann["image_id"]].append((ann["category_id"], ann["segmentation"]))
    return sorted(rows.items())


def regions(key, garments):
    with Image.open(PHOTOS / f"{key}.jpg") as src:
        image = src.convert("RGB")
    for label, poly in garments:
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
            yield flat, label


@torch.inference_mode()
def encode():
    model, prep, bank = phone.load_model()
    print(bank.device, flush=True)
    rows, features, labels = annotations(), [], []

    def views(row):
        return [(torch.stack([prep(flat), prep(ImageOps.pad(flat, (384,384), color=(128,)*3))]), label)
                for flat, label in regions(*row)]

    with ThreadPoolExecutor(8) as pool:
        # Small blocks keep decoded photos from piling up in memory.
        for start in range(0, len(rows), 256):
            block = [pair for found in pool.map(views, rows[start:start+256]) for pair in found]
            for i in range(0, len(block), 128):
                x = torch.cat([pair for pair, _ in block[i:i+128]]).to(bank.device)
                features.append(model.encode_image(x, normalize=True).reshape(-1, 2, 512).mean(1).float().cpu())
            labels.extend(label for _, label in block)
            if start % 5120 == 0:
                print(start, len(labels), flush=True)
    return torch.cat(features), torch.tensor(labels)


def fit(x, y, *, epochs=30, batch=1024, scale=8.):
    torch.manual_seed(7)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    center = x.mean(0)
    z, target = ((x-center)*scale).to(device), y.to(device)
    net = torch.nn.Linear(512, len(LABELS)).to(device)
    optimizer = torch.optim.AdamW(net.parameters(), lr=.02, weight_decay=.1)
    schedule = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, epochs*(len(y)//batch+1))
    for _ in range(epochs):
        for rows in torch.randperm(len(y), device=device).split(batch):
            loss = torch.nn.functional.cross_entropy(net(z[rows]), target[rows])
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
            schedule.step()
    head = net.weight.detach().cpu().double().T * scale
    # The saved format has no bias term. Moving the center gives the same scores.
    shift = torch.linalg.lstsq(head.T, net.bias.detach().cpu().double()[:,None]).solution[:,0]
    return head.float(), (center.double()-shift).float()


def train(target=ROOT / "runs/worn-type.pt"):
    torch.set_num_threads(4)
    x, y = encode()
    head, center = fit(x, y)
    # threshold: how clearly the head must win before it replaces a confident type.
    state = dict(head=head, center=center, labels=LABELS, threshold=1., samples=len(y))
    print(len(y), Counter(y.tolist()), flush=True)
    target.parent.mkdir(exist_ok=True)
    torch.save(state, target.with_suffix(".tmp"))
    target.with_suffix(".tmp").replace(target)


if __name__ == "__main__":
    train()
