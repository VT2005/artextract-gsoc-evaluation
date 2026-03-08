from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Dict, List, Tuple

import matplotlib.pyplot as plt
import numpy as np
import seaborn as sns
import torch
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    precision_recall_fscore_support,
)
from torch import Tensor
from torch.utils.data import DataLoader
from tqdm.auto import tqdm

from task1_art_classification.src.dataset import get_dataloaders
from task1_art_classification.src.model import ArtCNNRNNClassifier


def set_seed(seed: int) -> None:
    """
    Set random seed for reproducible evaluation.
    """
    import random

    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def parse_args() -> argparse.Namespace:
    """
    Configure command-line arguments for evaluation.
    """
    parser = argparse.ArgumentParser(description="Evaluate CNN-RNN art classification model.")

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
        help="Directory containing the trained model and where to save evaluation outputs.",
    )
    parser.add_argument(
        "--checkpoint",
        type=str,
        default="results/best_model.pth",
        help="Path to the trained model checkpoint.",
    )
    parser.add_argument(
        "--batch-size",
        type=int,
        default=32,
        help="Batch size for evaluation.",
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
        help="Fraction of dataset that was used for validation during training (0 < val_split < 1).",
    )
    parser.add_argument(
        "--image-size",
        type=int,
        default=224,
        help="Input image size (height and width).",
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=42,
        help="Random seed for reproducibility.",
    )

    return parser.parse_args()


def load_model(
    checkpoint_path: Path,
    num_classes: int,
    device: torch.device,
) -> ArtCNNRNNClassifier:
    """
    Load a trained ArtCNNRNNClassifier from checkpoint.

    The checkpoint is expected to contain at least:
        - "model_state_dict"
        - optionally "args" with training configuration.
    """
    checkpoint = torch.load(checkpoint_path, map_location=device)
    ckpt_args = checkpoint.get("args", {})
    fine_tune_cnn = bool(ckpt_args.get("fine_tune_cnn", False))

    model = ArtCNNRNNClassifier(
        num_classes=num_classes,
        fine_tune_cnn=fine_tune_cnn,
    )
    model.load_state_dict(checkpoint["model_state_dict"])
    model.to(device)
    model.eval()
    return model


def collect_predictions(
    model: ArtCNNRNNClassifier,
    dataloader: DataLoader,
    device: torch.device,
) -> Tuple[np.ndarray, np.ndarray]:
    """
    Run inference over the dataloader and collect predictions and labels.

    Returns
    -------
    y_true : np.ndarray of shape (N,)
        Ground-truth labels.
    y_pred : np.ndarray of shape (N,)
        Predicted labels (top-1).
    """
    all_labels: List[Tensor] = []
    all_logits: List[Tensor] = []

    with torch.no_grad():
        for images, labels in tqdm(dataloader, desc="Evaluate", leave=False):
            images = images.to(device, non_blocking=True)
            labels = labels.to(device, non_blocking=True)

            outputs: Dict[str, Tensor] = model(images)
            logits = outputs["logits"]

            all_labels.append(labels)
            all_logits.append(logits)

    logits_tensor = torch.cat(all_logits, dim=0)
    labels_tensor = torch.cat(all_labels, dim=0)

    y_true = labels_tensor.cpu().numpy()
    y_pred = logits_tensor.argmax(dim=1).cpu().numpy()

    return y_true, y_pred


def compute_top5_accuracy(
    y_true: np.ndarray,
    logits: torch.Tensor,
    num_classes: int,
) -> float:
    """
    Compute top-5 accuracy given logits and true labels.
    """
    k = min(5, num_classes)
    topk_indices = torch.topk(logits, k=k, dim=1).indices  # (N, k)
    true_labels = torch.from_numpy(y_true).view(-1, 1)  # (N, 1)
    correct_topk = (topk_indices == true_labels).any(dim=1).float().mean().item()
    return float(correct_topk)


def evaluate(
    model: ArtCNNRNNClassifier,
    dataloader: DataLoader,
    class_names: List[str],
    device: torch.device,
) -> Dict[str, float]:
    """
    Run evaluation and compute metrics.
    """
    all_labels: List[Tensor] = []
    all_logits: List[Tensor] = []

    with torch.no_grad():
        for images, labels in tqdm(dataloader, desc="Evaluate", leave=False):
            images = images.to(device, non_blocking=True)
            labels = labels.to(device, non_blocking=True)

            outputs: Dict[str, Tensor] = model(images)
            logits = outputs["logits"]

            all_labels.append(labels)
            all_logits.append(logits)

    logits_tensor = torch.cat(all_logits, dim=0)
    labels_tensor = torch.cat(all_labels, dim=0)

    y_true = labels_tensor.cpu().numpy()
    y_pred = logits_tensor.argmax(dim=1).cpu().numpy()

    # Overall metrics.
    accuracy = accuracy_score(y_true, y_pred)
    precision, recall, f1, _ = precision_recall_fscore_support(
        y_true,
        y_pred,
        average="macro",
        zero_division=0,
    )

    top5_acc = compute_top5_accuracy(
        y_true=y_true,
        logits=logits_tensor.cpu(),
        num_classes=len(class_names),
    )

    print("\nClassification Report:")
    report = classification_report(
        y_true,
        y_pred,
        target_names=class_names,
        digits=4,
        zero_division=0,
    )
    print(report)

    # Confusion matrix.
    cm = confusion_matrix(y_true, y_pred, labels=list(range(len(class_names))))
    return {
        "accuracy": float(accuracy),
        "precision_macro": float(precision),
        "recall_macro": float(recall),
        "f1_macro": float(f1),
        "top5_accuracy": float(top5_acc),
        "confusion_matrix": cm.tolist(),
        "classification_report": report,
    }


def plot_confusion_matrix(
    cm: np.ndarray,
    class_names: List[str],
    save_path: Path,
) -> None:
    """
    Plot and save a confusion matrix heatmap.
    """
    plt.figure(figsize=(12, 10))
    sns.heatmap(
        cm,
        annot=False,
        fmt="d",
        cmap="Blues",
        xticklabels=class_names,
        yticklabels=class_names,
    )
    plt.xlabel("Predicted")
    plt.ylabel("True")
    plt.title("Confusion Matrix")
    plt.tight_layout()
    save_path.parent.mkdir(parents=True, exist_ok=True)
    plt.savefig(save_path, dpi=300)
    plt.close()


def main() -> None:
    args = parse_args()
    set_seed(args.seed)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Using device: {device}")

    data_root = Path(args.data_root)
    results_dir = Path(args.results_dir)
    results_dir.mkdir(parents=True, exist_ok=True)

    # Build DataLoader and dataset (validation only is used).
    pin_memory = device.type == "cuda"
    _, val_loader, _, val_dataset = get_dataloaders(
        root=data_root,
        batch_size=args.batch_size,
        num_workers=args.num_workers,
        val_split=args.val_split,
        image_size=args.image_size,
        pin_memory=pin_memory,
    )

    class_names: List[str] = list(val_dataset.classes)
    num_classes = len(class_names)
    print(f"Number of classes: {num_classes}")

    checkpoint_path = Path(args.checkpoint)
    if not checkpoint_path.is_file():
        raise FileNotFoundError(f"Checkpoint not found: {checkpoint_path}")

    model = load_model(
        checkpoint_path=checkpoint_path,
        num_classes=num_classes,
        device=device,
    )

    print("Running evaluation on validation set...")
    metrics = evaluate(
        model=model,
        dataloader=val_loader,
        class_names=class_names,
        device=device,
    )

    # Save confusion matrix plot.
    cm_array = np.array(metrics["confusion_matrix"])
    cm_path = results_dir / "confusion_matrix.png"
    plot_confusion_matrix(
        cm=cm_array,
        class_names=class_names,
        save_path=cm_path,
    )
    print(f"Confusion matrix saved to: {cm_path}")

    # Save metrics to JSON (excluding large text fields).
    metrics_to_save = {
        "accuracy": metrics["accuracy"],
        "precision_macro": metrics["precision_macro"],
        "recall_macro": metrics["recall_macro"],
        "f1_macro": metrics["f1_macro"],
        "top5_accuracy": metrics["top5_accuracy"],
    }
    metrics_path = results_dir / "metrics.json"
    with metrics_path.open("w", encoding="utf-8") as f:
        json.dump(metrics_to_save, f, indent=2)
    print(f"Metrics saved to: {metrics_path}")


if __name__ == "__main__":
    main()

