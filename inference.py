import os
import time
import glob

import torch
import torchvision
from torch.utils.data import DataLoader, random_split
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from main import Net, get_device
import dataloaderMain as ds

HERE = os.path.dirname(os.path.abspath(__file__))
CKPT_DIR = os.path.join(HERE, "checkpoints")

test_batch_size = 4
display_batch_size = 10

device = get_device()
classes = ds.evalset.classes

n_total = len(ds.evalset)
n_test = n_total // 10
n_train = n_total - n_test
_, testset = random_split(
    ds.evalset, [n_train, n_test],
    generator=torch.Generator().manual_seed(42))
testloader = DataLoader(testset, batch_size=test_batch_size, shuffle=True)
display_loader = DataLoader(testset, batch_size=display_batch_size, shuffle=True)


def load_latest(net):
    candidates = sorted(glob.glob(os.path.join(CKPT_DIR, "*.pt")))
    if not candidates:
        candidates = [os.path.join(HERE, "arabic_net.pt")]
    path = candidates[-1]
    obj = torch.load(path, map_location=device, weights_only=True)
    state = obj["model_state"] if isinstance(obj, dict) and "model_state" in obj else obj
    net.load_state_dict(state)
    return path


net = Net().to(device)
model_path = load_latest(net)
net.eval()


def save_grid(img):
    name = "predictions_" + time.strftime("%Y%m%d_%H%M%S") + ".png"
    save_path = os.path.join(HERE, name)
    img = img * 0.5 + 0.5
    npimg = img.cpu().numpy()
    fig = plt.figure(figsize=(10, 3))
    plt.imshow(np.transpose(npimg, (1, 2, 0)))
    plt.axis("off")
    fig.savefig(save_path, bbox_inches="tight")
    plt.close(fig)
    return save_path


if __name__ == "__main__":
    print(f"Loaded weights from {model_path}")
    dataiter = iter(display_loader)
    disp_images, disp_labels = next(dataiter)

    with torch.no_grad():
        outputs = net(disp_images.to(device))
        _, predicted = torch.max(outputs, 1)
    predicted = predicted.cpu()

    print("GroundTruth: ", " ".join(f"{classes[disp_labels[j]]:12s}" for j in range(len(disp_labels))))
    print("Predicted:   ", " ".join(f"{classes[predicted[j]]:12s}" for j in range(len(disp_labels))))

    correct = 0
    total = 0
    with torch.no_grad():
        for images, labels in testloader:
            outputs = net(images.to(device))
            _, predicted = torch.max(outputs, 1)
            total += labels.size(0)
            correct += (predicted.cpu() == labels).sum().item()
    print(f"Accuracy on held-out split: {100 * correct / total:.2f}%")

    path = save_grid(torchvision.utils.make_grid(disp_images, nrow=5))
    print(f"Saved image grid to {path}")
    try:
        os.startfile(path)
    except Exception:
        pass
