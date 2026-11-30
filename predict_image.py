#predict your own 32x32 image, 
#can take any color as long as there is a clear letter distinguished from the background


import os
import sys
import glob

import numpy as np
import torch
from torchvision.transforms import v2
from PIL import Image, ImageOps

from main import Net, get_device
from dataloaderMain import trainset

HERE = os.path.dirname(os.path.abspath(__file__))
CKPT_DIR = os.path.join(HERE, "checkpoints")
classes = trainset.classes
device = get_device()

transform = v2.Compose([
    v2.ToImage(),
    v2.Grayscale(num_output_channels=3),
    v2.ToDtype(torch.float32, scale=True),
    v2.Normalize((0.5, 0.5, 0.5), (0.5, 0.5, 0.5)),
])


def load_latest(net):
    candidates = sorted(glob.glob(os.path.join(CKPT_DIR, "*.pt")))
    if not candidates:
        candidates = [os.path.join(HERE, "arabic_net.pt")]
    path = candidates[-1]
    obj = torch.load(path, map_location=device, weights_only=True)
    state = obj["model_state"] if isinstance(obj, dict) and "model_state" in obj else obj
    net.load_state_dict(state)
    return path


def crop_to_ink(img, margin=0.15):
    g = np.asarray(img.convert("L"))
    dark_on_light = g.mean() > 128
    mask = (g < 128) if dark_on_light else (g > 128)
    ys, xs = np.where(mask)
    if len(xs) == 0:
        return img
    x0, x1, y0, y1 = xs.min(), xs.max(), ys.min(), ys.max()
    pad = int(margin * max(x1 - x0, y1 - y0)) + 1
    box = (max(0, x0 - pad), max(0, y0 - pad), min(img.width, x1 + pad + 1), min(img.height, y1 + pad + 1))
    return img.crop(box)


net = Net().to(device)
model_path = load_latest(net)
net.eval()


def predict(img, label):
    x = transform(img.resize((32, 32), Image.BILINEAR)).unsqueeze(0).to(device)
    with torch.no_grad():
        probs = torch.softmax(net(x), dim=1)[0]
    top = torch.topk(probs, 3)
    print(f'  [{label}]')
    for idx, pr in zip(top.indices.tolist(), top.values.tolist()):
        print(f'      {classes[idx]:12s} {pr * 100:6.2f}%')
    return classes[top.indices[0]]


if __name__ == "__main__":
    path = sys.argv[1] if len(sys.argv) > 1 else r"C:\Users\winsi\OneDrive\Pictures\TestKhaa.jpg"
    img = ImageOps.exif_transpose(Image.open(path)).convert("RGB")
    cropped = crop_to_ink(img)

    print(f"Image: {path}")
    print(f"Weights: {model_path}")
    predict(cropped, "cropped")
    predict(ImageOps.invert(cropped), "cropped + inverted")
