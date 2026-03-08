from __future__ import annotations

import argparse
import json
import random
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np
import torch
from torch import Tensor, nn, optim
from torch.utils.data import DataLoader
from tqdm.auto import tqdm

from task1_art_classification.src.dataset import get_dataloaders
from task1_art_classification.src.model import ArtCNNRNNClassifier


def set_seed(seed: int) -> None:
    """
    Set random seeds for reproducibility across Python, NumPy, and PyTorch.
    """
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


def train_epoch(
    model: ArtCNNRNNClassifier,
    dataloader: DataLoader,
    criterion: nn.Module,
    optimizer: optim.Optimizer,
    device: torch.device,
) -> Tuple[float, float]:
    """
    Run one training epoch.

    Returns
    -------
    (avg_loss, accuracy)
    """
    model.train()
    running_loss = 0.0
    correct = 0
    total = 0

    for images, labels in tqdm(dataloader, desc="Train", leave=False):
        images = images.to(device, non_blocking=True)
        labels = labels.to(device, non_blocking=True)

        optimizer.zero_grad(set_to_none=True)

        outputs: Dict[str, Tensor] = model(images)
        logits = outputs["logits"]
        loss = criterion(logits, labels)
        loss.backward()
        optimizer.step()

        batch_size = labels.size(0)
        running_loss += loss.item() * batch_size

        preds = logits.argmax(dim=1)
        correct += (preds == labels).sum().item()
        total += batch_size

    avg_loss = running_loss / max(total, 1)
    accuracy = correct / max(total, 1)
    return avg_loss, accuracy


def validate_epoch(
    model: ArtCNNRNNClassifier,
    dataloader: DataLoader,
    criterion: nn.Module,
    device: torch.device,
) -> Tuple[float, float]:
    """
    Run one validation epoch.

    Returns
    -------
    (avg_loss, accuracy)
    """
    model.eval()
    running_loss = 0.0
    correct = 0
    total = 0

    with torch.no_grad():
        for images, labels in tqdm(dataloader, desc="Val", leave=False):
            images = images.to(device, non_blocking=True)
            labels = labels.to(device, non_blocking=True)

            outputs: Dict[str, Tensor] = model(images)
            logits = outputs["logits"]
            loss = criterion(logits, labels)

            batch_size = labels.size(0)
            running_loss += loss.item() * batch_size

            preds = logits.argmax(dim=1)
            correct += (preds == labels).sum().item()
            total += batch_size

    avg_loss = running_loss / max(total, 1)
    accuracy = correct / max(total, 1)
    return avg_loss, accuracy


def parse_args() -> argparse.Namespace:
    """
    Configure command-line arguments for training.
    """
    parser = argparse.ArgumentParser(description="Train CNN-RNN art classification model.")

    parser.add_argument(
        "--data-root",
        type=str,
        default="task1_art_classification/data/wikiart",
        help="Root directory of the WikiArt dataset.",
    )
    parser.add_argument(
        "--results-dir",
        type=str,
        default="results",
        help="Directory to save model checkpoints and training history.",
    )
    parser.add_argument(
        "--batch-size",
        type=int,
        default=32,
        help="Batch size for training and validation.",
    )
    parser.add_argument(
        "--epochs",
        type=int,
        default=20,
        help="Number of training epochs.",
    )
    parser.add_argument(
        "--num-workers",
        type=int,
        default=4,
        help="Number of DataLoader worker processes.",
    )
    parser.add_argument(
        "--val-split",
        type=float,
        default=0.1,
        help="Fraction of dataset to use for validation (0 < val_split < 1).",
    )
    parser.add_argument(
        "--learning-rate",
        type=float,
        default=1e-4,
        help="Initial learning rate for Adam optimizer.",
    )
    parser.add_argument(
        "--weight-decay",
        type=float,
        default=1e-4,
        help="Weight decay (L2 regularization) for optimizer.",
    )
    parser.add_argument(
        "--lr-step-size",
        type=int,
        default=10,
        help="Step size (in epochs) for StepLR scheduler.",
    )
    parser.add_argument(
        "--lr-gamma",
        type=float,
        default=0.1,
        help="Multiplicative factor of learning rate decay for StepLR scheduler.",
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=42,
        help="Random seed for reproducibility.",
    )
    parser.add_argument(
        "--image-size",
        type=int,
        default=224,
        help="Input image size (height and width).",
    )
    parser.add_argument(
        "--fine-tune-cnn",
        action="store_true",
        help="If set, fine-tune the CNN backbone instead of freezing it.",
    )

    return parser.parse_args()


def main() -> None:
    args = parse_args()

    set_seed(args.seed)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Using device: {device}")

    data_root = Path(args.data_root)

    # Configure DataLoaders.
    pin_memory = device.type == "cuda"
    train_loader, val_loader, train_dataset, _ = get_dataloaders(
        root=data_root,
        batch_size=args.batch_size,
        num_workers=args.num_workers,
        val_split=args.val_split,
        image_size=args.image_size,
        pin_memory=pin_memory,
    )

    num_classes = len(train_dataset.classes)
    print(f"Number of classes: {num_classes}")

    # Initialize model, loss, optimizer, scheduler.
    model = ArtCNNRNNClassifier(
        num_classes=num_classes,
        fine_tune_cnn=args.fine_tune_cnn,
    ).to(device)

    criterion = nn.CrossEntropyLoss()
    optimizer = optim.Adam(
        filter(lambda p: p.requires_grad, model.parameters()),
        lr=args.learning_rate,
        weight_decay=args.weight_decay,
    )
    scheduler = optim.lr_scheduler.StepLR(
        optimizer,
        step_size=args.lr_step_size,
        gamma=args.lr_gamma,
    )

    results_dir = Path(args.results_dir)
    results_dir.mkdir(parents=True, exist_ok=True)

    best_val_acc = 0.0
    history: List[Dict[str, float]] = []
    best_model_path = results_dir / "best_model.pth"

    for epoch in range(1, args.epochs + 1):
        print(f"\nEpoch {epoch}/{args.epochs}")

        train_loss, train_acc = train_epoch(
            model=model,
            dataloader=train_loader,
            criterion=criterion,
            optimizer=optimizer,
            device=device,
        )

        val_loss, val_acc = validate_epoch(
            model=model,
            dataloader=val_loader,
            criterion=criterion,
            device=device,
        )

        scheduler.step()

        history.append(
            {
                "epoch": epoch,
                "train_loss": float(train_loss),
                "train_accuracy": float(train_acc),
                "val_loss": float(val_loss),
                "val_accuracy": float(val_acc),
                "learning_rate": float(optimizer.param_groups[0]["lr"]),
            }
        )

        # Logging to console.
        print(
            f"Train Loss: {train_loss:.4f} | "
            f"Train Acc: {train_acc * 100:.2f}% | "
            f"Val Loss: {val_loss:.4f} | "
            f"Val Acc: {val_acc * 100:.2f}% | "
            f"LR: {optimizer.param_groups[0]['lr']:.6f}"
        )

        # Save best model by validation accuracy.
        if val_acc > best_val_acc:
            best_val_acc = val_acc
            torch.save(
                {
                    "epoch": epoch,
                    "model_state_dict": model.state_dict(),
                    "optimizer_state_dict": optimizer.state_dict(),
                    "val_accuracy": best_val_acc,
                    "args": vars(args),
                },
                best_model_path,
            )
            print(f"Saved new best model with Val Acc {best_val_acc * 100:.2f}% to {best_model_path}")

    # Save training history as JSON.
    history_path = results_dir / "training_history.json"
    with history_path.open("w", encoding="utf-8") as f:
        json.dump(history, f, indent=2)

    print(f"\nTraining complete. Best Val Acc: {best_val_acc * 100:.2f}%")
    print(f"Best model saved to: {best_model_path}")
    print(f"Training history saved to: {history_path}")


if __name__ == "__main__":
    main()

