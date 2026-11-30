import os

import torch
import torchvision
from torchvision.transforms import v2
from torch.utils.data import DataLoader, ConcatDataset

data_dir = os.path.join(os.path.dirname(os.path.abspath(__file__)), "data", "ArabicHandwrittenLetters")
inverted_dir = os.path.join(os.path.dirname(os.path.abspath(__file__)), "data", "ArabicHandwrittenLetters_inverted")

batch_size = 512
num_workers = 8

normalize = v2.Normalize((0.5, 0.5, 0.5), (0.5, 0.5, 0.5))

train_transform = v2.Compose([
    v2.ToImage(),
    v2.Grayscale(num_output_channels=3),
    v2.Pad(4, padding_mode="reflect"),
    v2.RandomAffine(degrees=10, translate=(0.06, 0.06), scale=(0.95, 1.05), fill=0),
    v2.CenterCrop((32, 32)),
    v2.ToDtype(torch.float32, scale=True),
    normalize,
])

eval_transform = v2.Compose([
    v2.ToImage(),
    v2.Grayscale(num_output_channels=3),
    v2.ToDtype(torch.float32, scale=True),
    normalize,
])

original = torchvision.datasets.ImageFolder(root=data_dir, transform=train_transform)
inverted = torchvision.datasets.ImageFolder(root=inverted_dir, transform=train_transform)
trainset = ConcatDataset([original, inverted])
trainset.classes = original.classes
trainloader = DataLoader(trainset, batch_size=batch_size, shuffle=True,
                         num_workers=num_workers, pin_memory=True,
                         persistent_workers=num_workers > 0)

eval_original = torchvision.datasets.ImageFolder(root=data_dir, transform=eval_transform)
eval_inverted = torchvision.datasets.ImageFolder(root=inverted_dir, transform=eval_transform)
evalset = ConcatDataset([eval_original, eval_inverted])
evalset.classes = eval_original.classes

if __name__ == "__main__":
    print("classes (" + str(len(original.classes)) + "): " + str(original.classes))
    print("train images: " + str(len(trainset)) + " (original " + str(len(original)) + " + inverted " + str(len(inverted)) + ")")
    print("eval images: " + str(len(evalset)))
    images, labels = next(iter(trainloader))
    print("batch: " + str(images.shape) + " " + str(images.dtype) + ", labels: " + str(labels))
