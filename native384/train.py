"""Train a 384px five-class student from the Chromium-labelled PNG manifest."""
import argparse
import csv
import copy
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
from PIL import Image
import torch
from torch import nn
from torchvision.models import MobileNet_V3_Small_Weights, mobilenet_v3_small

CLASSES = ["Clear", "Wisps", "Mostly Cloudy", "Overcast", "Rain"]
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


def read_png(path):
    with Image.open(path) as image:
        if image.size != (384, 384) or image.mode != "RGB":
            raise ValueError(f"Expected 384px RGB PNG: {path}")
        return np.array(image)


def fit_head(x, y, train, valid, epochs):
    torch.manual_seed(SEED)
    net = nn.Sequential(nn.Linear(x.shape[1], 192), nn.ReLU(), nn.Dropout(.25), nn.Linear(192, len(CLASSES)))
    optimizer = torch.optim.AdamW(net.parameters(), lr=.0007)
    best_loss, best_epoch = float("inf"), 0
    for epoch in range(1, epochs+1):
        net.train()
        for ids in train[torch.randperm(len(train))].split(128):
            loss = nn.functional.cross_entropy(net(x[ids]), y[ids])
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


def tune(encoder, head, maps, summaries, targets, train, valid, device, epochs):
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
            loss = nn.functional.cross_entropy(logits(ids), targets[ids].to(device))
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
    with (args.dataset / "manifest.csv").open() as f:
        rows = list(csv.DictReader(f))
    assert all(r["chromium_class"] in CLASSES for r in rows)
    device = "mps" if torch.backends.mps.is_available() else "cpu"
    encoder = Encoder().eval().to(device)
    parts, maps, summaries = [], [], []
    with ThreadPoolExecutor(6) as pool, torch.inference_mode():
        for start in range(0, len(rows), 32):
            files = [args.dataset/r["training_path"] for r in rows[start:start+32]]
            rgb = torch.from_numpy(np.stack(list(pool.map(read_png, files))))
            early_map, summary = encoder.early(rgb.to(device))
            parts.append(encoder.late(early_map, summary).cpu())
            maps.append(early_map.cpu().half())
            summaries.append(summary.cpu())
            if start % 1024 == 0:
                print("Encoded", start, "/", len(rows), flush=True)
    x = torch.cat(parts)
    maps, summaries = torch.cat(maps), torch.cat(summaries)
    y = torch.tensor([[float(r["chromium_"+c.lower().replace(" ", "_")+"_prob"]) for c in CLASSES] for r in rows])
    y = y / y.sum(dim=1, keepdim=True)
    holdout = torch.tensor([r["relative_path"][:8] in {"20261203", "20261208"} for r in rows])
    _, epochs = fit_head(x, y, torch.where(~holdout)[0], torch.where(holdout)[0], 40)
    train, valid = torch.where(~holdout)[0], torch.where(holdout)[0]
    warm_head, _ = fit_head(x, y, train, None, epochs)
    _, _, tune_epochs = tune(encoder, warm_head, maps, summaries, y, train, valid, device, 6)
    print(f"Selected {epochs} head epochs and {tune_epochs} fine-tune epochs using December only", flush=True)
    head, _ = fit_head(x, y, torch.arange(len(rows)), None, epochs)
    encoder, head, _ = tune(encoder, head, maps, summaries, y, torch.arange(len(rows)), None, device, tune_epochs)
    model = nn.Sequential(encoder.cpu(), head, nn.Softmax(dim=1)).eval()
    torch.onnx.export(model, torch.zeros(1,384,384,3,dtype=torch.uint8), args.output,
                      input_names=["rgb"], output_names=["probabilities"], opset_version=17,
                      dynamic_axes={"rgb": {0:"batch"}, "probabilities": {0:"batch"}}, dynamo=False)


if __name__ == "__main__":
    main()
