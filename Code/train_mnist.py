"""Train and compare a simple MLP and CNN on MNIST."""

from __future__ import annotations

import argparse
import json
import random
import time
from pathlib import Path

import matplotlib.pyplot as plt
import torch
from torch import nn
from torch.utils.data import DataLoader
from torchvision import datasets, transforms


SEED = 42
PROJECT_ROOT = Path(__file__).resolve().parents[1]


class MLP(nn.Module):
    """Fully connected classifier operating on flattened MNIST images."""

    def __init__(self) -> None:
        super().__init__()
        self.layers = nn.Sequential(
            nn.Flatten(),
            nn.Linear(28 * 28, 128),
            nn.ReLU(),
            nn.Linear(128, 10),
        )

    def forward(self, images: torch.Tensor) -> torch.Tensor:
        return self.layers(images)


class CNN(nn.Module):
    """Small convolutional classifier that preserves image structure."""

    def __init__(self) -> None:
        super().__init__()
        self.features = nn.Sequential(
            nn.Conv2d(1, 32, kernel_size=3, padding=1),
            nn.ReLU(),
            nn.MaxPool2d(kernel_size=2),
            nn.Conv2d(32, 64, kernel_size=3, padding=1),
            nn.ReLU(),
            nn.MaxPool2d(kernel_size=2),
        )
        self.classifier = nn.Sequential(
            nn.Flatten(),
            nn.Linear(64 * 7 * 7, 128),
            nn.ReLU(),
            nn.Linear(128, 10),
        )

    def forward(self, images: torch.Tensor) -> torch.Tensor:
        return self.classifier(self.features(images))


def count_trainable_parameters(model: nn.Module) -> int:
    return sum(parameter.numel() for parameter in model.parameters() if parameter.requires_grad)


def train_model(
    model: nn.Module,
    train_loader: DataLoader,
    device: torch.device,
    epochs: int,
    learning_rate: float,
) -> tuple[list[float], float]:
    model.to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=learning_rate)
    criterion = nn.CrossEntropyLoss()
    epoch_losses: list[float] = []

    start_time = time.perf_counter()
    for epoch in range(epochs):
        model.train()
        total_loss = 0.0
        total_samples = 0

        for images, labels in train_loader:
            images = images.to(device)
            labels = labels.to(device)

            optimizer.zero_grad(set_to_none=True)
            logits = model(images)
            loss = criterion(logits, labels)
            loss.backward()
            optimizer.step()

            batch_size = labels.size(0)
            total_loss += loss.item() * batch_size
            total_samples += batch_size

        average_loss = total_loss / total_samples
        epoch_losses.append(average_loss)
        print(f"Epoch {epoch + 1}/{epochs} - training loss: {average_loss:.4f}")

    training_seconds = time.perf_counter() - start_time
    return epoch_losses, training_seconds


def evaluate_accuracy(
    model: nn.Module, test_loader: DataLoader, device: torch.device
) -> float:
    model.eval()
    correct = 0
    total = 0

    with torch.inference_mode():
        for images, labels in test_loader:
            images = images.to(device)
            labels = labels.to(device)
            predictions = model(images).argmax(dim=1)
            correct += (predictions == labels).sum().item()
            total += labels.size(0)

    return correct / total


def run_experiment(
    data_dir: str | Path = PROJECT_ROOT / "Data",
    output_dir: str | Path = PROJECT_ROOT / "Output",
    epochs: int = 5,
    batch_size: int = 64,
    learning_rate: float = 0.001,
) -> dict[str, object]:
    """Train both models, evaluate them, and save the metrics and loss plot."""
    if epochs < 1:
        raise ValueError("epochs must be at least 1")
    if batch_size < 1:
        raise ValueError("batch_size must be at least 1")
    if learning_rate <= 0:
        raise ValueError("learning_rate must be greater than 0")

    random.seed(SEED)
    torch.manual_seed(SEED)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(SEED)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    data_path = Path(data_dir)
    results_path = Path(output_dir)
    results_path.mkdir(parents=True, exist_ok=True)

    transform = transforms.Compose(
        [
            transforms.ToTensor(),
            transforms.Normalize((0.1307,), (0.3081,)),
        ]
    )
    train_dataset = datasets.MNIST(
        root=str(data_path), train=True, download=True, transform=transform
    )
    test_dataset = datasets.MNIST(
        root=str(data_path), train=False, download=True, transform=transform
    )

    test_loader = DataLoader(test_dataset, batch_size=batch_size, shuffle=False)
    model_factories: dict[str, type[nn.Module]] = {"MLP": MLP, "CNN": CNN}
    summaries: dict[str, dict[str, object]] = {}
    losses_by_model: dict[str, list[float]] = {}

    for name, model_factory in model_factories.items():
        torch.manual_seed(SEED)
        generator = torch.Generator().manual_seed(SEED)
        train_loader = DataLoader(
            train_dataset,
            batch_size=batch_size,
            shuffle=True,
            generator=generator,
        )
        model = model_factory()
        parameter_count = count_trainable_parameters(model)
        losses, training_seconds = train_model(
            model, train_loader, device, epochs, learning_rate
        )
        test_accuracy = evaluate_accuracy(model, test_loader, device)

        losses_by_model[name] = losses
        summaries[name] = {
            "test_accuracy": test_accuracy,
            "trainable_parameters": parameter_count,
            "training_seconds": training_seconds,
            "training_loss": losses,
        }
        print(
            f"{name}: test accuracy {test_accuracy:.4%}, "
            f"{parameter_count:,} trainable parameters, "
            f"{training_seconds:.2f} seconds training"
        )

    plot_path = results_path / "training_curves.png"
    epochs_axis = range(1, epochs + 1)
    plt.figure(figsize=(8, 5))
    for name, losses in losses_by_model.items():
        plt.plot(epochs_axis, losses, marker="o", label=name)
    plt.xlabel("Epoch")
    plt.ylabel("Training loss")
    plt.title("MNIST training loss")
    plt.xticks(list(epochs_axis))
    plt.grid(True, alpha=0.3)
    plt.legend()
    plt.tight_layout()
    plt.savefig(plot_path, dpi=150)
    plt.close()

    results: dict[str, object] = {
        "configuration": {
            "epochs": epochs,
            "batch_size": batch_size,
            "optimizer": "Adam",
            "learning_rate": learning_rate,
            "device": str(device),
            "seed": SEED,
        },
        "timing_note": (
            "Training time covers the training epochs only; it excludes dataset "
            "loading and final test-set evaluation."
        ),
        "models": summaries,
        "training_curve_file": str(plot_path),
    }
    metrics_path = results_path / "results.json"
    with metrics_path.open("w", encoding="utf-8") as metrics_file:
        json.dump(results, metrics_file, indent=2)

    print(f"Saved metrics to {metrics_path}")
    print(f"Saved training curve to {plot_path}")
    return results


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--epochs", type=int, default=5)
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--learning-rate", type=float, default=0.001)
    parser.add_argument("--data-dir", type=Path, default=PROJECT_ROOT / "Data")
    parser.add_argument("--output-dir", type=Path, default=PROJECT_ROOT / "Output")
    args = parser.parse_args()

    run_experiment(
        data_dir=args.data_dir,
        output_dir=args.output_dir,
        epochs=args.epochs,
        batch_size=args.batch_size,
        learning_rate=args.learning_rate,
    )


if __name__ == "__main__":
    main()
