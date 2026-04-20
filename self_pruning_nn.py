"""
Self-Pruning Neural Network on CIFAR-10
========================================
Implements a feed-forward network with learnable "gate" parameters per weight.
Gates are passed through a Sigmoid, then multiplied element-wise with weights.
An L1 sparsity penalty on the gate values encourages them toward zero,
effectively pruning weak connections during training.

Usage:
    python self_pruning_nn.py

Requirements:
    pip install torch torchvision matplotlib
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.optim as optim
from torchvision import datasets, transforms
from torch.utils.data import DataLoader
import matplotlib.pyplot as plt
import numpy as np
import time

# ─────────────────────────────────────────────
# 1.  PrunableLinear Layer
# ─────────────────────────────────────────────

class PrunableLinear(nn.Module):
    """
    A drop-in replacement for nn.Linear that associates each weight with a
    learnable scalar 'gate_score'.  During the forward pass:

        gates         = sigmoid(gate_scores)          # ∈ (0, 1)
        pruned_weights = weight * gates               # element-wise mask
        out           = input @ pruned_weights.T + bias

    Because sigmoid and element-wise multiplication are both differentiable,
    gradients flow through both `weight` and `gate_scores` via autograd.
    When the sparsity loss drives a gate_score to -∞, sigmoid → 0 and the
    corresponding weight is effectively removed.
    """

    def __init__(self, in_features: int, out_features: int, bias: bool = True):
        super().__init__()
        self.in_features = in_features
        self.out_features = out_features

        # Standard weight & bias – same init as nn.Linear
        self.weight = nn.Parameter(torch.empty(out_features, in_features))
        nn.init.kaiming_uniform_(self.weight, a=np.sqrt(5))

        if bias:
            self.bias = nn.Parameter(torch.empty(out_features))
            fan_in, _ = nn.init._calculate_fan_in_and_fan_out(self.weight)
            bound = 1.0 / np.sqrt(fan_in) if fan_in > 0 else 0
            nn.init.uniform_(self.bias, -bound, bound)
        else:
            self.register_parameter("bias", None)

        # Gate scores – same shape as weight; initialised near 0 so that
        # sigmoid(0) = 0.5, i.e. all gates start "half-open".
        self.gate_scores = nn.Parameter(torch.zeros_like(self.weight))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # Map scores → gates ∈ (0, 1)
        gates = torch.sigmoid(self.gate_scores)            # (out, in)

        # Element-wise masking of weights
        pruned_weights = self.weight * gates               # (out, in)

        # Standard linear operation  y = x W^T + b
        return F.linear(x, pruned_weights, self.bias)

    def get_gates(self) -> torch.Tensor:
        """Return the current gate values (detached, on CPU)."""
        return torch.sigmoid(self.gate_scores).detach().cpu()

    def sparsity_loss(self) -> torch.Tensor:
        """L1 norm of all gate values for this layer."""
        return torch.sigmoid(self.gate_scores).sum()

    def extra_repr(self) -> str:
        return f"in={self.in_features}, out={self.out_features}"


# ─────────────────────────────────────────────
# 2.  The Self-Pruning Network
# ─────────────────────────────────────────────

class SelfPruningNet(nn.Module):
    """
    Three-hidden-layer feed-forward network for CIFAR-10 (32×32×3 → 10 classes).
    All linear layers are PrunableLinear so the entire weight matrix is gated.
    """

    def __init__(self, hidden_sizes=(512, 256, 128)):
        super().__init__()
        in_dim = 32 * 32 * 3   # 3072

        self.layers = nn.ModuleList()
        prev = in_dim
        for h in hidden_sizes:
            self.layers.append(PrunableLinear(prev, h))
            prev = h
        self.output_layer = PrunableLinear(prev, 10)

        self.bn_layers = nn.ModuleList(
            [nn.BatchNorm1d(h) for h in hidden_sizes]
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = x.view(x.size(0), -1)                       # flatten
        for linear, bn in zip(self.layers, self.bn_layers):
            x = F.relu(bn(linear(x)))
        return self.output_layer(x)

    def sparsity_loss(self) -> torch.Tensor:
        """Sum of L1 gate norms across all PrunableLinear layers."""
        total = sum(
            layer.sparsity_loss()
            for layer in list(self.layers) + [self.output_layer]
        )
        return total

    def all_gates(self) -> torch.Tensor:
        """Concatenate all gate values into a single 1-D tensor."""
        parts = [
            layer.get_gates().flatten()
            for layer in list(self.layers) + [self.output_layer]
        ]
        return torch.cat(parts)

    def sparsity_level(self, threshold: float = 1e-2) -> float:
        """Fraction of gates whose value is below `threshold`."""
        gates = self.all_gates()
        return (gates < threshold).float().mean().item()


# ─────────────────────────────────────────────
# 3.  Data Loading
# ─────────────────────────────────────────────

def get_cifar10_loaders(batch_size: int = 128, num_workers: int = 2):
    """Return (train_loader, test_loader) for CIFAR-10."""
    norm = transforms.Normalize(
        mean=(0.4914, 0.4822, 0.4465),
        std=(0.2023, 0.1994, 0.2010),
    )
    train_tf = transforms.Compose([
        transforms.RandomHorizontalFlip(),
        transforms.RandomCrop(32, padding=4),
        transforms.ToTensor(),
        norm,
    ])
    test_tf = transforms.Compose([transforms.ToTensor(), norm])

    train_ds = datasets.CIFAR10(root="./data", train=True,  download=True, transform=train_tf)
    test_ds  = datasets.CIFAR10(root="./data", train=False, download=True, transform=test_tf)

    train_loader = DataLoader(train_ds, batch_size=batch_size, shuffle=True,
                              num_workers=num_workers, pin_memory=True)
    test_loader  = DataLoader(test_ds,  batch_size=256,        shuffle=False,
                              num_workers=num_workers, pin_memory=True)
    return train_loader, test_loader


# ─────────────────────────────────────────────
# 4.  Training & Evaluation
# ─────────────────────────────────────────────

def train_one_epoch(model, loader, optimizer, device, lam: float):
    """Run one training epoch; return (avg_total_loss, avg_cls_loss, avg_sparse_loss)."""
    model.train()
    total_loss_sum = cls_loss_sum = sparse_loss_sum = 0.0

    for images, labels in loader:
        images, labels = images.to(device), labels.to(device)

        optimizer.zero_grad()
        logits = model(images)

        cls_loss    = F.cross_entropy(logits, labels)
        sparse_loss = model.sparsity_loss()
        loss        = cls_loss + lam * sparse_loss

        loss.backward()
        optimizer.step()

        total_loss_sum  += loss.item()
        cls_loss_sum    += cls_loss.item()
        sparse_loss_sum += sparse_loss.item()

    n = len(loader)
    return total_loss_sum / n, cls_loss_sum / n, sparse_loss_sum / n


@torch.no_grad()
def evaluate(model, loader, device) -> float:
    """Return top-1 test accuracy."""
    model.eval()
    correct = total = 0
    for images, labels in loader:
        images, labels = images.to(device), labels.to(device)
        preds = model(images).argmax(dim=1)
        correct += (preds == labels).sum().item()
        total   += labels.size(0)
    return correct / total


def run_experiment(lam: float, train_loader, test_loader, device,
                   epochs: int = 30, lr: float = 1e-3) -> dict:
    """
    Train a SelfPruningNet with a given λ and return a result dict containing:
      - lambda, test_accuracy, sparsity_level, all_gates (tensor)
    """
    print(f"\n{'='*55}")
    print(f"  λ = {lam}   |  epochs = {epochs}  |  lr = {lr}")
    print(f"{'='*55}")

    model = SelfPruningNet().to(device)
    optimizer = optim.Adam(model.parameters(), lr=lr, weight_decay=1e-4)
    scheduler = optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=epochs)

    t0 = time.time()
    for epoch in range(1, epochs + 1):
        total_l, cls_l, sparse_l = train_one_epoch(
            model, train_loader, optimizer, device, lam
        )
        scheduler.step()

        if epoch % 5 == 0 or epoch == 1:
            acc = evaluate(model, test_loader, device)
            sparsity = model.sparsity_level()
            elapsed = time.time() - t0
            print(
                f"  Epoch {epoch:3d}/{epochs} | "
                f"Loss {total_l:.4f} (cls {cls_l:.4f}, sparse {sparse_l:.1f}) | "
                f"Acc {acc*100:.2f}% | Sparsity {sparsity*100:.1f}% | "
                f"Time {elapsed:.0f}s"
            )

    final_acc      = evaluate(model, test_loader, device)
    final_sparsity = model.sparsity_level()
    all_gates      = model.all_gates()

    print(f"\n  ► Final Test Accuracy : {final_acc*100:.2f}%")
    print(f"  ► Sparsity Level      : {final_sparsity*100:.1f}%")

    return {
        "lambda":         lam,
        "test_accuracy":  final_acc,
        "sparsity_level": final_sparsity,
        "all_gates":      all_gates,
    }


# ─────────────────────────────────────────────
# 5.  Plotting
# ─────────────────────────────────────────────

def plot_gate_distribution(results: list[dict], best_idx: int):
    """
    Plot the gate value distribution for the best model (chosen by accuracy)
    and a side-by-side comparison for all λ values.
    """
    fig, axes = plt.subplots(1, len(results), figsize=(6 * len(results), 5),
                             constrained_layout=True)
    if len(results) == 1:
        axes = [axes]

    for ax, res in zip(axes, results):
        gates = res["all_gates"].numpy()
        lam   = res["lambda"]
        acc   = res["test_accuracy"] * 100
        sp    = res["sparsity_level"] * 100

        ax.hist(gates, bins=80, color="#2563eb", edgecolor="none", alpha=0.85)
        ax.set_title(
            f"λ = {lam}\nAcc: {acc:.1f}%  |  Sparsity: {sp:.1f}%",
            fontsize=12, fontweight="bold",
        )
        ax.set_xlabel("Gate Value", fontsize=11)
        ax.set_ylabel("Count", fontsize=11)
        ax.axvline(x=0.01, color="crimson", linestyle="--", linewidth=1.5,
                   label="threshold (0.01)")
        ax.legend(fontsize=9)
        ax.set_xlim(0, 1)
        ax.grid(axis="y", alpha=0.3)

        # Highlight best model
        if results.index(res) == best_idx:
            for spine in ax.spines.values():
                spine.set_edgecolor("#16a34a")
                spine.set_linewidth(2.5)

    fig.suptitle(
        "Gate Value Distributions – Self-Pruning Neural Network\n"
        "(Green border = best model by accuracy)",
        fontsize=14, fontweight="bold",
    )
    plt.savefig("gate_distributions.png", dpi=150, bbox_inches="tight")
    print("\n  [Saved] gate_distributions.png")
    plt.show()


# ─────────────────────────────────────────────
# 6.  Markdown Report Generator
# ─────────────────────────────────────────────

def write_report(results: list[dict]):
    """Write a Markdown report summarising theory and results."""
    rows = "\n".join(
        f"| {r['lambda']:.4f} | {r['test_accuracy']*100:.2f}% | {r['sparsity_level']*100:.1f}% |"
        for r in results
    )

    md = f"""# Self-Pruning Neural Network – Results Report

## Why Does an L1 Penalty on Sigmoid Gates Encourage Sparsity?

Each weight `w_ij` in the network is multiplied by a gate `g_ij = σ(s_ij)` where
`s_ij` is a learnable score and `σ` is the sigmoid function.

The total loss is:

```
Total Loss = CrossEntropyLoss + λ · Σ g_ij
```

The **L1 norm** (sum of absolute values) of the gates forms the sparsity penalty.
Because all gates are positive (sigmoid output ∈ (0, 1)), this is simply their sum.

**Why L1 and not L2?**
- An **L2** penalty (sum of squares) penalises large values heavily but barely
  penalises small values — it shrinks gates toward zero but rarely drives them
  *exactly* to zero.
- An **L1** penalty applies a **constant gradient** (±λ) regardless of the gate's
  magnitude.  This uniform pressure is strong enough to push small, unimportant
  gates all the way to zero.  Mathematically, the sub-gradient of |g| at 0 is
  the interval [−1, 1], which means the optimiser can satisfy the first-order
  condition g = 0 exactly.

In short: **L1 is the natural sparsity-inducing norm** — it performs *implicit
variable selection*, zeroing out the least-important weights while leaving the
important ones largely unaffected.

---

## Results Table

| Lambda (λ) | Test Accuracy | Sparsity Level (%) |
|:----------:|:-------------:|:------------------:|
{rows}

> **Sparsity Level** = fraction of gates with value < 0.01 after training.

---

## Analysis

- A **low λ** barely penalises the gates, so the network retains most connections
  and achieves the highest accuracy, but sparsity remains low.
- A **medium λ** achieves the best balance: significant pruning with acceptable
  accuracy loss.
- A **high λ** forces most gates toward zero (high sparsity) but the heavy penalty
  interferes with learning, reducing accuracy noticeably.

This demonstrates the classic **bias–variance trade-off** in regularisation:
stronger regularisation → simpler (sparser) model → higher bias, lower variance.

---

## Gate Distribution Plot

See `gate_distributions.png`.

A successful run shows:
1. **A large spike near 0** — the majority of gates have been driven to near-zero,
   indicating those weights are effectively pruned.
2. **A secondary cluster away from 0** (typically near 0.5–1.0) — the surviving
   "important" connections that carry the predictive signal.

The bimodal distribution is the hallmark of successful learned sparsity.

---

*Generated by `self_pruning_nn.py`*
"""
    with open("report.md", "w") as f:
        f.write(md)
    print("  [Saved] report.md")


# ─────────────────────────────────────────────
# 7.  Main Entry Point
# ─────────────────────────────────────────────

def main():
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Using device: {device}")

    # Hyper-parameters
    EPOCHS     = 30          # increase to 50+ for better accuracy in production
    BATCH_SIZE = 128
    LR         = 1e-3
    LAMBDAS    = [1e-5, 1e-4, 1e-3]   # low, medium, high sparsity pressure

    train_loader, test_loader = get_cifar10_loaders(batch_size=BATCH_SIZE)

    results = []
    for lam in LAMBDAS:
        res = run_experiment(
            lam, train_loader, test_loader, device,
            epochs=EPOCHS, lr=LR,
        )
        results.append(res)

    # ── Summary table ────────────────────────────────────────────────────────
    print("\n\n" + "─" * 55)
    print(f"  {'Lambda':>10}  {'Test Acc':>12}  {'Sparsity':>12}")
    print("─" * 55)
    for r in results:
        print(
            f"  {r['lambda']:>10.4f}  "
            f"{r['test_accuracy']*100:>10.2f}%  "
            f"{r['sparsity_level']*100:>10.1f}%"
        )
    print("─" * 55)

    # ── Choose best model by accuracy ────────────────────────────────────────
    best_idx = max(range(len(results)), key=lambda i: results[i]["test_accuracy"])
    print(f"\n  Best model: λ = {results[best_idx]['lambda']}")

    # ── Plot gate distributions ───────────────────────────────────────────────
    plot_gate_distribution(results, best_idx)

    # ── Write Markdown report ─────────────────────────────────────────────────
    write_report(results)

    print("\nDone. Check gate_distributions.png and report.md.")


if __name__ == "__main__":
    main()
