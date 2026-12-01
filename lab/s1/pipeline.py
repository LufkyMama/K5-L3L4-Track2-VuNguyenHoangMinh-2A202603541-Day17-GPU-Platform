"""Section 1 · the pipeline you optimise.

This file trains ResNet-18 for one epoch on 10k parcel-sized images and then
serves batched predictions. It is correct, and it is slow ON PURPOSE in
several places. Do not guess which: profile first (`python run.py s1 profile`),
name the bottleneck, change ONE thing, re-measure (`python run.py s1 bench --tag ...`).

Contract with the frozen benchmark (lab/s1/bench.py) — keep these names:
    build_model() -> nn.Module
    make_optimizer(model) -> torch.optim.Optimizer
    train_loader() / infer_loader() -> iterable of (x, y)   x: uint8 or float, any layout
    train_one_epoch(model, opt, loader, device) -> list[float]  (per-step losses)
    prepare_for_inference(model, device) -> nn.Module
    infer_step(model, x_on_device) -> logits   (x already moved by the bench)
"""
from __future__ import annotations

import os

import numpy as np
import torch
import torch.nn.functional as F
import torchvision
import torchvision.transforms as T
from PIL import Image

from lab.common import DATA

# One switch per optimisation so each bench tag changes exactly one thing on top of the previous.
# Example:  LAB_S1_OPTS=gpupre,noitem  python run.py s1 bench --tag noitem
#   gpupre   : ship uint8 32x32 to the GPU, resize+normalise there (no PIL per image on CPU)
#   noitem   : no loss.item() every step (one CPU<->GPU sync per step removed)
#   batch    : bigger batches (train 64, infer 256)
#   amp      : fp16 autocast + GradScaler for train, autocast for inference (T4 tensor cores)
#   cl       : channels_last memory format (only pays off with fp16)
#   workers  : DataLoader num_workers=2 + pin_memory
OPTS = {o.strip() for o in os.environ.get("LAB_S1_OPTS", "").split(",") if o.strip()}

IMAGE_SIZE = 64          # the camera crop size used at the sorting station
BATCH_SIZE = 64 if "batch" in OPTS else 16
INFER_BATCH = 256 if "batch" in OPTS else 16
NUM_WORKERS = 2 if "workers" in OPTS else 0
PIN = "workers" in OPTS
MEAN, STD = (0.491, 0.482, 0.447), (0.247, 0.243, 0.262)


class ParcelImages(torch.utils.data.Dataset):
    def __init__(self, split: str):
        d = np.load(DATA / "cifar10k.npz")
        self.x, self.y = d[f"x_{split}"], d[f"y_{split}"]
        self.tf = T.Compose([T.ToTensor(), T.Normalize(MEAN, STD)])
        if "gpupre" in OPTS:
            self.xt = torch.from_numpy(self.x).permute(0, 3, 1, 2).contiguous()   # N,3,32,32 uint8

    def __len__(self):
        return len(self.y)

    def __getitem__(self, i):
        if "gpupre" in OPTS:
            return self.xt[i], int(self.y[i])
        img = Image.fromarray(self.x[i]).resize((IMAGE_SIZE, IMAGE_SIZE), Image.BILINEAR)
        return self.tf(img), int(self.y[i])


_MEAN_T: dict = {}


def _gpu_preprocess(x):
    """uint8 N,3,32,32 on device -> normalised float N,3,64,64 (same as PIL bilinear + Normalize)."""
    if x.dtype != torch.uint8:
        return x
    key = x.device
    if key not in _MEAN_T:
        _MEAN_T[key] = (torch.tensor(MEAN, device=x.device).view(1, 3, 1, 1),
                        torch.tensor(STD, device=x.device).view(1, 3, 1, 1))
    m, s = _MEAN_T[key]
    x = x.float().div_(255)
    x = F.interpolate(x, size=(IMAGE_SIZE, IMAGE_SIZE), mode="bilinear", align_corners=False)
    x = (x - m) / s
    if "cl" in OPTS:
        x = x.contiguous(memory_format=torch.channels_last)
    return x


def build_model() -> torch.nn.Module:
    m = torchvision.models.resnet18(num_classes=10)
    if "cl" in OPTS:
        m = m.to(memory_format=torch.channels_last)
    return m


def make_optimizer(model):
    return torch.optim.SGD(model.parameters(), lr=0.05, momentum=0.9, weight_decay=5e-4)


def train_loader():
    return torch.utils.data.DataLoader(ParcelImages("train"), batch_size=BATCH_SIZE,
                                       shuffle=True, num_workers=NUM_WORKERS, pin_memory=PIN,
                                       persistent_workers=NUM_WORKERS > 0)


def infer_loader():
    return torch.utils.data.DataLoader(ParcelImages("test"), batch_size=INFER_BATCH,
                                       shuffle=False, num_workers=NUM_WORKERS, pin_memory=PIN,
                                       persistent_workers=NUM_WORKERS > 0)


def train_one_epoch(model, opt, loader, device) -> list[float]:
    model.train()
    use_amp = "amp" in OPTS and torch.device(device).type == "cuda"
    scaler = torch.amp.GradScaler("cuda", enabled=use_amp)
    losses, dev_losses = [], []
    for step, (x, y) in enumerate(loader):
        x, y = x.to(device, non_blocking=PIN), y.to(device, non_blocking=PIN)
        x = _gpu_preprocess(x)
        with torch.autocast(device_type=torch.device(device).type, dtype=torch.float16, enabled=use_amp):
            loss = F.cross_entropy(model(x), y)
        opt.zero_grad(set_to_none=True)
        scaler.scale(loss).backward()
        scaler.step(opt)
        scaler.update()
        if "noitem" in OPTS:
            dev_losses.append(loss.detach())
            if step % 100 == 0:
                print(f"  step {step:4d}")
        else:
            losses.append(loss.item())
            if step % 100 == 0:
                print(f"  step {step:4d}  loss {np.mean(losses[-100:]):.3f}")
    if dev_losses:
        losses = torch.stack(dev_losses).float().cpu().tolist()   # one sync at the end
    return losses


def prepare_for_inference(model, device):
    model = model.to(device).eval()
    if "cl" in OPTS:
        model = model.to(memory_format=torch.channels_last)
    return model


@torch.no_grad()
def infer_step(model, x):
    x = _gpu_preprocess(x)
    if "amp" in OPTS and x.device.type == "cuda":
        with torch.autocast(device_type="cuda", dtype=torch.float16):
            return model(x)
    return model(x)
