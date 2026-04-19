import argparse
import os
import json
import math
from dataclasses import dataclass

import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.optim as optim
import torchvision
import torchvision.transforms as transforms
import matplotlib.pyplot as plt


class PrunableLinear(nn.Module):
    def __init__(self, in_features: int, out_features: int, bias: bool = True):
        super().__init__()
        self.in_features = in_features
        self.out_features = out_features
        self.weight = nn.Parameter(torch.Tensor(out_features, in_features))
        self.bias = nn.Parameter(torch.Tensor(out_features)) if bias else None
        self.gate_scores = nn.Parameter(
            torch.Tensor(out_features, in_features))
        self.reset_parameters()

    def reset_parameters(self):
        nn.init.kaiming_uniform_(self.weight, a=math.sqrt(5))
        if self.bias is not None:
            fan_in, _ = nn.init._calculate_fan_in_and_fan_out(self.weight)
            bound = 1 / math.sqrt(fan_in)
            nn.init.uniform_(self.bias, -bound, bound)
        nn.init.normal_(self.gate_scores, mean=0.0, std=0.1)

    def forward(self, input: torch.Tensor) -> torch.Tensor:
        gates = torch.sigmoid(self.gate_scores)
        pruned_weight = self.weight * gates
        return F.linear(input, pruned_weight, self.bias)


class PrunableMLP(nn.Module):
    def __init__(self, input_dim: int = 3 * 32 * 32, hidden1: int = 512, hidden2: int = 256, num_classes: int = 10):
        super().__init__()
        self.flatten = nn.Flatten()
        self.fc1 = PrunableLinear(input_dim, hidden1)
        self.fc2 = PrunableLinear(hidden1, hidden2)
        self.fc3 = PrunableLinear(hidden2, num_classes)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.flatten(x)
        x = F.relu(self.fc1(x))
        x = F.relu(self.fc2(x))
        x = self.fc3(x)
        return x


def sparsity_loss(model: nn.Module) -> torch.Tensor:
    total = 0.0
    for module in model.modules():
        if isinstance(module, PrunableLinear):
            total = total + module.gate_scores.sigmoid().abs().sum()
    return total


def gate_statistics(model: nn.Module, threshold: float = 1e-2):
    gate_values = []
    zero_count = 0
    total_count = 0
    for module in model.modules():
        if isinstance(module, PrunableLinear):
            gates = module.gate_scores.sigmoid().detach().cpu()
            gate_values.append(gates.view(-1))
            total_count += gates.numel()
            zero_count += (gates < threshold).sum().item()
    gate_values = torch.cat(gate_values) if gate_values else torch.tensor([])
    sparse_pct = 100.0 * zero_count / total_count if total_count > 0 else 0.0
    return gate_values.numpy(), sparse_pct


@dataclass
class RunResult:
    lambda_value: float
    test_accuracy: float
    sparsity: float
    gate_values: list


def get_data_loaders(batch_size: int, data_dir: str = "./data"):
    transform_train = transforms.Compose([
        transforms.RandomHorizontalFlip(),
        transforms.RandomCrop(32, padding=4),
        transforms.ToTensor(),
        transforms.Normalize((0.4914, 0.4822, 0.4465),
                             (0.2023, 0.1994, 0.2010)),
    ])
    transform_test = transforms.Compose([
        transforms.ToTensor(),
        transforms.Normalize((0.4914, 0.4822, 0.4465),
                             (0.2023, 0.1994, 0.2010)),
    ])
    trainset = torchvision.datasets.CIFAR10(
        root=data_dir, train=True, download=True, transform=transform_train)
    testset = torchvision.datasets.CIFAR10(
        root=data_dir, train=False, download=True, transform=transform_test)
    trainloader = torch.utils.data.DataLoader(
        trainset, batch_size=batch_size, shuffle=True, num_workers=2)
    testloader = torch.utils.data.DataLoader(
        testset, batch_size=batch_size, shuffle=False, num_workers=2)
    return trainloader, testloader


def train_epoch(model, dataloader, criterion, optimizer, lambda_reg, device):
    model.train()
    running_loss = 0.0
    for inputs, targets in dataloader:
        inputs, targets = inputs.to(device), targets.to(device)
        optimizer.zero_grad()
        outputs = model(inputs)
        loss = criterion(outputs, targets)
        loss = loss + lambda_reg * sparsity_loss(model)
        loss.backward()
        optimizer.step()
        running_loss += loss.item() * inputs.size(0)
    return running_loss / len(dataloader.dataset)


def evaluate(model, dataloader, device):
    model.eval()
    correct = 0
    total = 0
    with torch.no_grad():
        for inputs, targets in dataloader:
            inputs, targets = inputs.to(device), targets.to(device)
            outputs = model(inputs)
            _, predicted = outputs.max(1)
            total += targets.size(0)
            correct += predicted.eq(targets).sum().item()
    return 100.0 * correct / total


def plot_gate_distribution(gate_values, output_path):
    plt.figure(figsize=(8, 5))
    plt.hist(gate_values, bins=50, color="#4c72b0", edgecolor="black")
    plt.title("Gate Value Distribution")
    plt.xlabel("Gate value")
    plt.ylabel("Frequency")
    plt.tight_layout()
    plt.savefig(output_path)
    plt.close()


def run_experiment(args):
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    trainloader, testloader = get_data_loaders(
        args.batch_size, data_dir=args.data_dir)

    results = []
    os.makedirs(args.output_dir, exist_ok=True)

    for lambda_value in args.lambdas:
        print(f"\n=== Running lambda={lambda_value} ===")
        model = PrunableMLP().to(device)
        optimizer = optim.Adam(model.parameters(), lr=args.lr)
        criterion = nn.CrossEntropyLoss()

        for epoch in range(1, args.epochs + 1):
            train_loss = train_epoch(
                model, trainloader, criterion, optimizer, lambda_value, device)
            print(f"Epoch {epoch}/{args.epochs}: train_loss={train_loss:.4f}")

        test_acc = evaluate(model, testloader, device)
        gate_values, sparsity_pct = gate_statistics(
            model, threshold=args.sparsity_threshold)
        print(
            f"lambda={lambda_value}: test_acc={test_acc:.2f}%, sparsity={sparsity_pct:.2f}%")

        plot_path = os.path.join(
            args.output_dir, f"gate_distribution_lambda_{lambda_value:.0e}.png")
        plot_gate_distribution(gate_values, plot_path)
        print(f"Saved gate distribution plot to {plot_path}")

        results.append(RunResult(lambda_value, test_acc,
                       sparsity_pct, gate_values.tolist()))

    json_path = os.path.join(args.output_dir, "results.json")
    with open(json_path, "w", encoding="utf-8") as f:
        json.dump([r.__dict__ for r in results], f, indent=2)
    print(f"Saved experiment results to {json_path}")


def parse_args():
    parser = argparse.ArgumentParser(
        description="Self-Pruning Neural Network for CIFAR-10")
    parser.add_argument("--data-dir", default="./data",
                        help="Directory to download CIFAR-10")
    parser.add_argument("--output-dir", default="./output",
                        help="Directory to save results and plots")
    parser.add_argument("--epochs", type=int, default=3,
                        help="Number of training epochs per lambda")
    parser.add_argument("--batch-size", type=int, default=128,
                        help="Batch size for training and evaluation")
    parser.add_argument("--lr", type=float, default=1e-3, help="Learning rate")
    parser.add_argument("--lambdas", type=float, nargs="+", default=[
                        1e-4, 1e-3, 1e-2], help="List of sparsity regularization lambda values")
    parser.add_argument("--sparsity-threshold", type=float, default=1e-2,
                        help="Threshold below which a gate is considered pruned")
    return parser.parse_args()


if __name__ == "__main__":
    import math

    args = parse_args()
    run_experiment(args)
