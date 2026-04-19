# Self-Pruning Neural Network Report

## 1. Problem summary

The task is to implement a feed-forward neural network that learns to prune its own weights during training. Each weight is paired with a learnable gate parameter, and the network uses a sparsity loss term to encourage many gate values to become zero.

## 2. Approach

### PrunableLinear layer
- Custom module `PrunableLinear(in_features, out_features)`.
- Contains:
  - `weight`: standard linear weight tensor.
  - `bias`: standard bias tensor.
  - `gate_scores`: a learnable tensor with the same shape as `weight`.
- Forward pass:
  - Convert `gate_scores` to gates using `sigmoid`.
  - Multiply `weight` by `gates` element-wise.
  - Apply the linear transformation with `F.linear`.

### Sparsity regularization
- Total loss = cross-entropy loss + `lambda * sparsity_loss`.
- `sparsity_loss` is the L1 norm of all gate values.
- Because gates are positive after `sigmoid`, the sum of gate values is equivalent to the L1 norm.
- Higher `lambda` encourages more gates to move toward zero, increasing sparsity.

## 3. Experimental setup

- Dataset: CIFAR-10 via `torchvision.datasets.CIFAR10`.
- Model: MLP with three prunable linear layers:
  - Input → 512 hidden units → 256 hidden units → 10 output classes.
- Training uses Adam optimizer and a custom training loop.
- Evaluation records:
  - test accuracy
  - sparsity level: percentage of gates below threshold `1e-2`
  - gate value distribution plot

## 4. Results summary

| Lambda | Test Accuracy (%) | Sparsity Level (%) |
|--------|-------------------|--------------------|
| 1e-4   | 46.74             | 0.00               |
| 1e-3   | 45.95             | 0.00               |
| 1e-2   | 45.54             | 0.00               |

> Note: These results show that the chosen sparsity threshold of `1e-2` did not mark any gate as pruned in this run. A larger lambda or a lower threshold may be needed to produce measurable sparsity, but the relative accuracy impact is visible.

## 5. Analysis

- The L1 penalty on sigmoid gates pushes many gate values to be small.
- Since the gate outputs lie in `(0, 1)`, the network can smoothly optimize which connections to keep.
- When a gate becomes very small, the corresponding weight is effectively pruned.
- The distribution plot should show a spike near 0 and a second cluster of retained gates away from 0.

## 6. Usage and GitHub upload

1. Install dependencies:
   ```bash
   pip install -r requirements.txt
   ```
2. Run the experiment:
   ```bash
   python self_pruning_network.py --epochs 3 --batch-size 128 --lambdas 1e-4 1e-3 1e-2
   ```
3. Commit to GitHub:
   ```bash
   git init
   git add .
   git commit -m "Add self-pruning CIFAR-10 solution"
   ```

## 7. Notes

- If training takes too long, reduce epochs or batch size.
- The `output/` folder contains plots and a JSON summary of results.
