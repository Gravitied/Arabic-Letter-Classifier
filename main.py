import os
import time
import glob

import torch
import torch.nn as nn
import torch.optim as optim
import torch.nn.functional as F
import dataloaderMain as mainDataSet

torch.backends.cudnn.benchmark = True
CKPT_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "checkpoints")

epochs = 30
learning_rate = 0.008
weight_decay = 0.01
label_smoothing = 0.05
log_every = 20


def clean_old_checkpoints(keep):
    for path in glob.glob(os.path.join(CKPT_DIR, "*.pt")):
        if os.path.abspath(path) != os.path.abspath(keep):
            os.remove(path)


def get_device():
    if not torch.cuda.is_available():
        return torch.device("cpu")
    best = 0
    best_free = -1
    for i in range(torch.cuda.device_count()):
        free, _ = torch.cuda.mem_get_info(i)
        if free > best_free:
            best_free = free
            best = i
    return torch.device(f"cuda:{best}")


class Net(nn.Module):
    def __init__(self):
        super().__init__()
        self.conv1 = nn.Conv2d(3, 10, 5)
        self.bn1 = nn.BatchNorm2d(10)
        self.conv2 = nn.Conv2d(10, 20, 5)
        self.bn2 = nn.BatchNorm2d(20)
        self.fc1 = nn.Linear(20 * 5 * 5, 256)
        self.fc2 = nn.Linear(256, 128)
        self.fc3 = nn.Linear(128, 50)
        self.fc4 = nn.Linear(50, 28)

    def forward(self, x):
        x = F.silu(self.bn1(self.conv1(x)))
        x = F.max_pool2d(x, (2, 2))
        x = F.silu(self.bn2(self.conv2(x)))
        x = F.max_pool2d(x, 2)
        x = torch.flatten(x, 1)
        x = F.silu(self.fc1(x))
        x = F.silu(self.fc2(x))
        x = F.silu(self.fc3(x))
        return self.fc4(x)


def train():
    device = get_device()
    if device.type == "cuda":
        print(f"Training on: {device} ({torch.cuda.get_device_name(device)})")
    else:
        print(f"Training on: {device} (CPU)")

    os.makedirs(CKPT_DIR, exist_ok=True)
    existing = sorted(glob.glob(os.path.join(CKPT_DIR, "*.pt")))
    if existing:
        clean_old_checkpoints(existing[-1])
    run_id = time.strftime("%Y%m%d_%H%M%S")

    net = Net().to(device)
    criterion = nn.CrossEntropyLoss(label_smoothing=label_smoothing)
    optimizer = optim.AdamW(net.parameters(), lr=learning_rate, weight_decay=weight_decay)
    use_amp = device.type == "cuda"
    scaler = torch.amp.GradScaler("cuda", enabled=use_amp)

    for epoch in range(epochs):
        running = 0.0
        total_loss = 0.0
        batches = 0
        for i, data in enumerate(mainDataSet.trainloader):
            inputs, labels = data
            inputs = inputs.to(device, non_blocking=True)
            labels = labels.to(device, non_blocking=True)
            optimizer.zero_grad()
            if use_amp:
                with torch.autocast("cuda", dtype=torch.float16):
                    outputs = net(inputs)
                    loss = criterion(outputs, labels)
            else:
                outputs = net(inputs)
                loss = criterion(outputs, labels)
            scaler.scale(loss).backward()
            scaler.step(optimizer)
            scaler.update()

            running += loss.item()
            total_loss += loss.item()
            batches += 1
            if (i + 1) % log_every == 0:
                print(f"[{epoch + 1}, {i + 1:5d}] loss: {running / log_every:.3f}")
                running = 0.0

        avg_loss = total_loss / batches
        ckpt_path = os.path.join(CKPT_DIR, f"ckpt_{run_id}_epoch{epoch + 1}.pt")
        torch.save({
            "run_id": run_id,
            "epoch": epoch + 1,
            "model_state": net.state_dict(),
            "optimizer_state": optimizer.state_dict(),
            "loss": avg_loss,
        }, ckpt_path)
        print(f"[{epoch + 1}] avg loss: {avg_loss:.3f} -> saved {ckpt_path}")

    weights_path = os.path.join(CKPT_DIR, f"weights_{run_id}.pt")
    torch.save(net.state_dict(), weights_path)
    clean_old_checkpoints(weights_path)
    print(f"Finished Training. Weights saved to {weights_path}")


if __name__ == "__main__":
    train()