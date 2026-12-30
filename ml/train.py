from pathlib import Path
import argparse
import json
import torch
from torch import nn
from torch.utils.data import DataLoader, random_split
from torchvision.datasets import FashionMNIST
from torchvision.transforms import ToTensor

ROOT = Path(__file__).resolve().parent.parent


def model():
    return nn.Sequential(
        nn.Conv2d(1, 16, 3, padding=1), nn.ReLU(), nn.MaxPool2d(2),
        nn.Conv2d(16, 32, 3, padding=1), nn.ReLU(), nn.MaxPool2d(2),
        nn.Flatten(), nn.Linear(32 * 7 * 7, 10)
    )


def train(epochs, download):
    torch.manual_seed(42)
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA unavailable. Use the project .venv interpreter.")
    print(torch.__version__, torch.cuda.get_device_name(), flush=True)
    dataset = FashionMNIST(ROOT / "data", train=True, download=download, transform=ToTensor())
    fit, valid = random_split(dataset, [54000, 6000], generator=torch.Generator().manual_seed(42))
    net = model().cuda()
    optimizer = torch.optim.Adam(net.parameters(), lr=0.001)
    out = ROOT / "runs"
    out.mkdir(exist_ok=True)
    history = []
    for epoch in range(epochs):
        net.train()
        for x, y in DataLoader(fit, batch_size=256, shuffle=True):
            optimizer.zero_grad()
            loss = nn.functional.cross_entropy(net(x.cuda()), y.cuda())
            loss.backward()
            optimizer.step()
        net.eval()
        matrix = torch.zeros(10, 10, dtype=torch.long)
        with torch.no_grad():
            for x, y in DataLoader(valid, batch_size=256):
                pred = net(x.cuda()).argmax(1).cpu()
                matrix += torch.bincount(10*y + pred, minlength=100).reshape(10, 10)
        f1 = 2*matrix.diag() / (matrix.sum(0)+matrix.sum(1)).clamp_min(1)
        metrics = dict(epoch=epoch+1, validation_accuracy=matrix.diag().sum().item()/len(valid),
                       macro_f1=f1.mean().item())
        print(metrics, flush=True)
        history.append(dict(**metrics, confusion=matrix.tolist()))
        (out / "validation.json").write_text(json.dumps(dict(classes=dataset.classes, history=history), indent=2))
        torch.save(net.state_dict(), out / "baseline.pt")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--epochs", type=int, default=1)
    parser.add_argument("--download", action="store_true")
    args = parser.parse_args()
    train(args.epochs, args.download)
