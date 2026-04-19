# Self-Pruning Neural Network for CIFAR-10

This project implements the case study from the AI Engineer challenge: a neural network that learns to prune itself during training by associating each linear weight with a learnable gate parameter.

## Project contents

- `self_pruning_network.py`: Python script implementing the `PrunableLinear` module, training loop, sparsity regularization, evaluation, and gate distribution plotting.
- `requirements.txt`: Python package dependencies.
- `report.md`: A short report explaining the approach and expected experimental results.

## How to run

1. Install dependencies:
   ```bash
   pip install -r requirements.txt
   ```

2. Run the training and evaluation script:
   ```bash
   python self_pruning_network.py --epochs 3 --batch-size 128 --lambdas 1e-4 1e-3 1e-2
   ```

3. After the run, check the `output/` directory for:
   - `results.json`
   - gate distribution plots for each lambda

## GitHub upload

To upload this project to GitHub, initialize a repository in the `SelfPruningNetwork` folder and commit the files:

```bash
cd C:\Users\aryan\SelfPruningNetwork
git init
git add .
git commit -m "Add self-pruning CIFAR-10 solution"
```
