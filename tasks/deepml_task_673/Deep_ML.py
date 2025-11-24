#!/usr/bin/env python3
import argparse
import json
import os
import warnings

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

import numpy as np  # noqa: E402
import torch  # noqa: E402
import torch.nn as nn  # noqa: E402
import torch.nn.functional as F  # noqa: E402
from torch.utils.data import DataLoader, Dataset  # noqa: E402

warnings.filterwarnings("ignore")


class SimpleCNN(nn.Module):
    """Tiny CNN used only for diagnostics."""

    def __init__(self) -> None:
        super().__init__()
        self.conv1 = nn.Conv2d(1, 16, 3, padding=1)
        self.relu1 = nn.ReLU()
        self.conv2 = nn.Conv2d(16, 32, 3, padding=1)
        self.relu2 = nn.ReLU()
        self.flatten = nn.Flatten()
        self.fc = nn.Linear(32 * 28 * 28, 10)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.conv1(x)
        x = self.relu1(x)
        x = self.conv2(x)
        x = self.relu2(x)
        x = self.flatten(x)
        return self.fc(x)


class RandomDataset(Dataset):
    """Synthetic dataset so the task has no external data dependency."""

    def __init__(self, n: int = 64) -> None:
        self.x = torch.randn(n, 1, 28, 28)
        self.y = torch.randint(0, 10, (n,))

    def __len__(self) -> int:
        return len(self.x)

    def __getitem__(self, idx: int):
        return self.x[idx], self.y[idx]


def _clean_layer_name(name: str) -> str:
    return name.replace(".", "_").replace("/", "_").replace(" ", "_")


def analyze() -> None:
    parser = argparse.ArgumentParser("Deep ML Diagnostic Tool")
    parser.add_argument("--output-dir", default=".")
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--device", default="auto")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--vanish", type=float, default=1e-8)
    parser.add_argument("--explode", type=float, default=1e2)
    args = parser.parse_args()

    outdir = args.output_dir
    os.makedirs(outdir, exist_ok=True)
    print(f"Saving PNG + JSON files to: {outdir}")

    torch.manual_seed(args.seed)

    if args.device == "cpu":
        device = torch.device("cpu")
    else:
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    model = SimpleCNN().to(device).train()
    dataset = RandomDataset()
    loader = DataLoader(dataset, batch_size=args.batch_size, shuffle=False)

    x, y = next(iter(loader))
    x, y = x.to(device), y.to(device)

    activation_cache: dict[str, np.ndarray] = {}
    grad_cache: dict[str, float] = {}
    layer_order: list[str] = []

    name_map: dict[int, str] = {}
    for name, module in model.named_modules():
        module_name = name if name else module.__class__.__name__
        name_map[id(module)] = module_name

    def forward_hook(module, _inputs, output):
        name = name_map[id(module)]
        if name not in layer_order:
            layer_order.append(name)

        if not torch.is_tensor(output):
            output = output[0]

        flat = output.detach().float().reshape(-1)
        flat = flat[:10000]
        activation_cache[name] = flat.cpu().numpy()

    def backward_hook(module, _grad_in, grad_out):
        name = name_map[id(module)]
        if grad_out and torch.is_tensor(grad_out[0]):
            grad_cache[name] = float(grad_out[0].detach().norm().item())

    hooks = []
    for m in model.modules():
        if len(list(m.children())) == 0:
            hooks.append(m.register_forward_hook(forward_hook))
            hooks.append(m.register_full_backward_hook(backward_hook))

    model.zero_grad()
    out = model(x)
    loss = F.cross_entropy(out, y)
    loss.backward()

    for h in hooks:
        h.remove()

    param_grad_norms: dict[str, float] = {}
    for name, p in model.named_parameters():
        if p.grad is None:
            continue
        prefix = name.split(".")[0]
        val = float(p.grad.detach().norm().item())
        param_grad_norms[prefix] = max(param_grad_norms.get(prefix, 0.0), val)

    vanishing: list[str] = []
    exploding: list[str] = []
    for name, norm in param_grad_norms.items():
        if norm < args.vanish:
            vanishing.append(name)
        if norm > args.explode:
            exploding.append(name)

    report = {
        "vanishing_gradients": vanishing,
        "exploding_gradients": exploding,
        "layers": layer_order,
        "param_grad_norms": param_grad_norms,
    }

    report_path = os.path.join(outdir, "report.json")
    with open(report_path, "w", encoding="utf-8") as f:
        json.dump(report, f, indent=2)
    print(f"Saved report: {report_path}")

    if param_grad_norms:
        plt.figure(figsize=(8, 4))
        keys = list(param_grad_norms.keys())
        vals = list(param_grad_norms.values())
        plt.bar(keys, vals)
        plt.yscale("log")
        plt.title("Gradient Flow")
        plt.tight_layout()
        grad_path = os.path.join(outdir, "gradient_flow.png")
        plt.savefig(grad_path)
        plt.close()
        print(f"Saved gradient flow plot: {grad_path}")

    idx = 0
    for name in layer_order:
        if name not in activation_cache:
            continue
        arr = activation_cache[name]
        if len(arr) == 0:
            arr = np.array([0.0])

        plt.figure(figsize=(6, 4))
        plt.hist(arr, bins=50)
        plt.title(f"Activation Histogram: {name}")
        plt.tight_layout()
        save_path = os.path.join(
            outdir, f"activation_{idx:03d}_{_clean_layer_name(name)}.png"
        )
        plt.savefig(save_path)
        plt.close()
        print(f"Saved histogram: {save_path}")
        idx += 1


if __name__ == "__main__":
    analyze()
