from pathlib import Path
from PIL import Image, ImageOps
import torch
from torch import nn
from torchvision import transforms as T
from torchvision.models import mobilenet_v3_small

ROOT = Path(__file__).resolve().parent.parent
transform = T.Compose([T.Resize((160, 160)), T.ToTensor(),
                       T.Normalize([.485,.456,.406],[.229,.224,.225])])


def pixels(image):
    return transform(ImageOps.exif_transpose(image).convert("RGB"))


def network(classes):
    net = mobilenet_v3_small()
    net.classifier = nn.Linear(576, classes)
    return net


def scan(image):
    state = torch.load(ROOT/"runs/photo.pt", map_location="cpu", weights_only=True)
    net = network(len(state["labels"]))
    net.load_state_dict(state["weights"])
    net.eval()
    with torch.no_grad():
        scores = net(pixels(image)[None]).softmax(1)[0]
    return [(state["labels"][i], scores[i].item()) for i in scores.argsort(descending=True)[:3]]


if __name__ == "__main__":
    import sys
    for label, score in scan(Image.open(sys.argv[1])):
        print(f"{label}: {score:.1%}")
