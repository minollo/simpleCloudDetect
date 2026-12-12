"""Train a 384px five-class student from the current class folders."""
import argparse
import copy
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
from PIL import Image
import torch
from torch import nn
from torchvision.models import MobileNet_V3_Small_Weights, mobilenet_v3_small

from preprocess import prepare_frame
from training_data import CLASSES, MANUAL_WEIGHT, training_samples

SEED = 384


class Encoder(nn.Module):
    def __init__(self):
        super().__init__()
        self.blocks = mobilenet_v3_small(weights=MobileNet_V3_Small_Weights.DEFAULT).features
        self.register_buffer("mean", torch.tensor([0.485, 0.456, 0.406])[None, :, None, None])
        self.register_buffer("std", torch.tensor([0.229, 0.224, 0.225])[None, :, None, None])

    def early(self, rgb):
        x = (rgb.permute(0, 3, 1, 2).float() / 255 - self.mean) / self.std
        features = []
        for i in range(9):
            x = self.blocks[i](x)
            if i in (3, 8):
                features.append(nn.functional.adaptive_avg_pool2d(x, (2, 2)).flatten(1))
        return x, torch.cat(features, dim=1)

    def late(self, x, early_features):
        for i in range(9, len(self.blocks)):
            x = self.blocks[i](x)
        return torch.cat((early_features, nn.functional.adaptive_avg_pool2d(x, (2, 2)).flatten(1)), dim=1)

    def forward(self, rgb):
        return self.late(*self.early(rgb))


def read_frame(path):
    with Image.open(path) as image:
        if image.mode == "RGB" and image.size == (384, 384):
            return np.array(image)
        return np.array(prepare_frame(image))


def training_loss(logits, targets, weights):
    losses = nn.functional.cross_entropy(logits, targets, reduction="none")
    return (losses * weights).mean()


def fit_head(x, y, weights, train, valid, epochs):
    torch.manual_seed(SEED)
    net = nn.Sequential(nn.Linear(x.shape[1], 192), nn.ReLU(), nn.Dropout(.25), nn.Linear(192, len(CLASSES)))
    optimizer = torch.optim.AdamW(net.parameters(), lr=.0007)
    best_loss, best_epoch = float("inf"), 0
    for epoch in range(1, epochs+1):
        net.train()
        for ids in train[torch.randperm(len(train))].split(128):
            loss = training_loss(net(x[ids]), y[ids], weights[ids])
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
        if valid is not None:
            net.eval()
            with torch.no_grad():
                logits = net(x[valid])
                loss = nn.functional.cross_entropy(logits, y[valid]).item()
                if loss < best_loss:
                    best_loss, best_epoch = loss, epoch
                    agreement = (logits.argmax(1) == y[valid].argmax(1)).float().mean().item()
    if valid is not None:
        print(f"December date holdout: best epoch={best_epoch}, loss={best_loss:.4f}, agreement={agreement:.4f}", flush=True)
    return net.eval(), best_epoch


def tune(encoder, head, maps, summaries, targets, weights, train, valid, device, epochs):
    torch.manual_seed(SEED)
    encoder = copy.deepcopy(encoder).to(device)
    head = copy.deepcopy(head).to(device)
    late = list(encoder.blocks.children())[9:]
    optimizer = torch.optim.AdamW([
        {"params": [p for block in late for p in block.parameters()], "lr": .00008},
        {"params": head.parameters(), "lr": .0002},
    ])
    def logits(ids):
        return head(encoder.late(maps[ids].to(device).float(), summaries[ids].to(device)))
    def evaluate():
        encoder.eval()
        head.eval()
        with torch.no_grad():
            v = torch.cat([logits(ids).cpu() for ids in valid.split(64)])
        return nn.functional.cross_entropy(v, targets[valid]).item(), (v.argmax(1) == targets[valid].argmax(1)).float().mean().item()

    best, best_epoch = float("inf"), 0
    if valid is not None:
        best, _ = evaluate()
    for epoch in range(1, epochs+1):
        head.train()
        for ids in train[torch.randperm(len(train))].split(48):
            loss = training_loss(logits(ids), targets[ids].to(device), weights[ids].to(device))
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
        if valid is not None:
            loss, agree = evaluate()
            print(f"Tune epoch {epoch}: holdout loss={loss:.4f}, agreement={agree:.4f}", flush=True)
            if loss < best:
                best, best_epoch = loss, epoch
        else:
            print(f"Final tune epoch {epoch}/{epochs}", flush=True)
    return encoder.eval().cpu(), head.eval().cpu(), best_epoch


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("dataset", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    torch.manual_seed(SEED)
    torch.set_num_threads(4)
    rows = training_samples(args.dataset)
    weights = torch.tensor([row.weight for row in rows])
    manual = int((weights == MANUAL_WEIGHT).sum())
    print(f"Training set: {manual} manual at {MANUAL_WEIGHT:g}x, {len(rows) - manual} original at 1x", flush=True)
    holdout = torch.tensor([row.date in {"20261203", "20261208"} for row in rows], dtype=torch.bool)
    if not holdout.any() or holdout.all():
        raise ValueError("The date split requires both holdout and training frames")
    device = "mps" if torch.backends.mps.is_available() else "cpu"
    encoder = Encoder().eval().to(device)
    parts, maps, summaries = [], [], []
    with ThreadPoolExecutor(6) as pool, torch.inference_mode():
        for start in range(0, len(rows), 32):
            files = [row.path for row in rows[start:start+32]]
            rgb = torch.from_numpy(np.stack(list(pool.map(read_frame, files))))
            early_map, summary = encoder.early(rgb.to(device))
            parts.append(encoder.late(early_map, summary).cpu())
            maps.append(early_map.cpu().half())
            summaries.append(summary.cpu())
            if start % 1024 == 0:
                print("Encoded", start, "/", len(rows), flush=True)
    x = torch.cat(parts)
    maps, summaries = torch.cat(maps), torch.cat(summaries)
    y = torch.tensor([row.target for row in rows])
    y = y / y.sum(dim=1, keepdim=True)
    train, valid = torch.where(~holdout)[0], torch.where(holdout)[0]
    # Normalize once per training split so the ratio is independent of batch composition.
    train_weights = weights / weights[train].mean()
    _, epochs = fit_head(x, y, train_weights, train, valid, 40)
    warm_head, _ = fit_head(x, y, train_weights, train, None, epochs)
    _, _, tune_epochs = tune(encoder, warm_head, maps, summaries, y, train_weights, train, valid, device, 6)
    print(f"Selected {epochs} head epochs and {tune_epochs} fine-tune epochs using December only", flush=True)
    all_ids = torch.arange(len(rows))
    full_weights = weights / weights.mean()
    head, _ = fit_head(x, y, full_weights, all_ids, None, epochs)
    encoder, head, _ = tune(encoder, head, maps, summaries, y, full_weights, all_ids, None, device, tune_epochs)
    model = nn.Sequential(encoder.cpu(), head, nn.Softmax(dim=1)).eval()
    torch.onnx.export(model, torch.zeros(1,384,384,3,dtype=torch.uint8), args.output,
                      input_names=["rgb"], output_names=["probabilities"], opset_version=17,
                      dynamic_axes={"rgb": {0:"batch"}, "probabilities": {0:"batch"}}, dynamo=False)


if __name__ == "__main__":
    main()
