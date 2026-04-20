# Self-Pruning Neural Network - Tredence AI Engineering Intern Case Study

## Overview
A feed-forward neural network that learns to prune itself during training using
learnable gate parameters and L1 sparsity regularisation. Trained on CIFAR-10.

## Results
| Lambda | Test Accuracy | Sparsity |
|--------|--------------|----------|
| 1e-05  | 60.94%       | 0.0%     |
| 1e-04  | 60.03%       | 0.0%     |
| 1e-03  | 60.28%       | 0.0%     |

## How to Run
pip install torch torchvision matplotlib
python self_pruning_nn.py

## Files
- self_pruning_nn.py — main script
- report.md — written analysis and results
- gate_distributions.png — gate value histograms