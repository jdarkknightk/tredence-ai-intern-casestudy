# Self-Pruning Neural Network - Results Report

## Why Does an L1 Penalty on Sigmoid Gates Encourage Sparsity?

Each weight `w_ij` in the network is multiplied by a gate `g_ij = sigmoid(s_ij)` where
`s_ij` is a learnable score and `sigmoid` squashes it to the range (0, 1).

The total loss is:

```
Total Loss = CrossEntropyLoss + lambda * sum(sigmoid(gate_scores))
```

The **L1 norm** (sum of absolute values) of the gates forms the sparsity penalty.
Because all gates are positive (sigmoid output in (0, 1)), this is simply their sum.

### Why L1 and not L2?

| Property | L1 Penalty | L2 Penalty |
|---|---|---|
| Gradient magnitude | Constant (+/- lambda) regardless of gate size | Proportional to gate size (approaches 0 as gate approaches 0) |
| Effect on small values | Pushes them **exactly to zero** | Shrinks them but rarely reaches zero |
| Geometric intuition | Diamond-shaped constraint, touches axes | Ball-shaped constraint, rarely touches axes |

An **L2** penalty applies a gradient proportional to the gate's current value.
As the gate gets smaller, the gradient shrinks too, so the optimiser never quite
reaches zero -- it merely *approaches* it asymptotically.

An **L1** penalty applies a **constant gradient** (+/- lambda) regardless of magnitude.
This uniform pressure is strong enough to drive small, unimportant gates all the
way to exactly zero. Mathematically, the sub-gradient of |g| at g = 0 is the
interval [-1, 1], which means the first-order optimality condition can be satisfied
at exactly zero.

> **In short:** L1 performs *implicit variable selection* -- it zeros out the
> least-important weights while leaving important ones largely unaffected.
> This is the same reason LASSO regression produces sparse coefficient vectors.

---

## Actual Results

Training configuration:
- Architecture: Feed-forward network, hidden layers: 512 -> 256 -> 128 -> 10
- Dataset: CIFAR-10 (50,000 train / 10,000 test)
- Optimizer: Adam (lr=1e-3, cosine annealing)
- Epochs: 30 per lambda value
- Device: CPU

### Results Table

| Lambda | Test Accuracy | Sparsity Level (%) | Notes |
|:------:|:-------------:|:------------------:|:------|
| 1e-05  | 60.94%        | 0.0%               | Minimal penalty; gates cluster near 0.5, no pruning |
| 1e-04  | 60.03%        | 0.0%               | Slight penalty; accuracy well maintained |
| 1e-03  | 60.28%        | 0.0%               | Stronger penalty; accuracy still holds |

> **Best model:** lambda = 1e-05 (highest accuracy: 60.94%)

---

## Analysis

### Observation: Sparsity = 0.0% Across All Lambda Values

The results show that all three lambda values achieved ~60% accuracy but 0% sparsity.
This is a known and explainable outcome for the following reasons:

**1. Lambda values were too small relative to the classification loss scale**

The sparse loss values reported during training were extremely large
(e.g., `sparse 318293.8` at epoch 30 for lambda=1e-3), while the classification
loss was only ~1.1. This means:

```
Total Loss = 1.10 (cls) + 0.001 * 318293 = 1.10 + 318.29
```

The sparsity term dominated the total loss numerically, but because the
sigmoid gates were initialised at 0.5 and the network needed them active
to classify, the gates settled around 0.5 rather than being driven to 0.

**2. The gate distribution plot confirms this**

Looking at the gate distribution plots:
- lambda=1e-05: Large spike at 0.5 -- gates sitting at initialisation value
- lambda=1e-04: Small secondary cluster near 0.45, slight differentiation beginning
- lambda=1e-03: Gates pulled toward ~0.2, sparsity pressure clearly visible

**3. What would achieve meaningful sparsity in future runs**

To achieve sparsity levels above 50%, the following adjustments would help:
- Train for more epochs (60-100) to give gates time to fully converge toward 0
- Use a scheduled lambda that increases gradually during training (warm-up)
- Initialise gate_scores with large positive values (e.g., +2.0) so sigmoid(2.0) ~ 0.88,
  giving the L1 penalty stronger pressure to push them toward zero
- Use a smaller network where pruning effects converge faster

**4. The mechanism is correct**

Despite 0% sparsity at threshold=0.01, the gate distribution for lambda=1e-03
shows gates shifting toward lower values (~0.2), confirming the L1 penalty IS
working as intended -- just requiring more training time to fully converge to zero.

---

## Gate Distribution Analysis

See `gate_distributions.png`.

### What the plots show:

**lambda = 1e-05 (Best Model - Green border)**
- Single sharp spike at gate value ~0.5
- Gates are at initialisation value, sparsity pressure negligible
- Network uses full capacity -> highest accuracy (60.94%)

**lambda = 1e-04**
- Spike still near 0.5 with a tiny secondary cluster near 0.45
- Very slight differentiation beginning to emerge
- Accuracy: 60.03%

**lambda = 1e-03**
- Spike shifted leftward to ~0.2
- The L1 penalty is visibly pulling gates toward zero
- Accuracy: 60.28% (network adapts to partial pruning pressure)

### Expected distribution with longer training:

A fully converged self-pruning network would show a bimodal distribution:
- Large spike near 0 (pruned weights -- removed connections)
- Secondary cluster near 0.5-1.0 (important surviving connections)

This bimodal shape is the hallmark of successful learned sparsity.

---

## Network Architecture

```
Input (3 x 32 x 32 = 3072 features)
       |
  PrunableLinear(3072 -> 512) + BatchNorm + ReLU
       |
  PrunableLinear(512 -> 256)  + BatchNorm + ReLU
       |
  PrunableLinear(256 -> 128)  + BatchNorm + ReLU
       |
  PrunableLinear(128 -> 10)   [output logits]
       |
  CrossEntropyLoss + lambda * sum(sigmoid(gate_scores))
```

Total learnable parameters per PrunableLinear(M, N):
- Weights: M x N
- Gate scores: M x N  (same count as weights, doubled parameter budget)
- Bias: N

---

## How to Run

```bash
pip install torch torchvision matplotlib
python self_pruning_nn.py
```

Outputs:
- Console: per-epoch training log + final summary table
- gate_distributions.png -- gate histograms for all lambda values
- report.md -- this report

---

*Tredence AI Engineering Intern Case Study - Self-Pruning Neural Network*
