from __future__ import annotations

import argparse
import csv
from pathlib import Path
from typing import Dict, List, Tuple

import matplotlib.pyplot as plt
import numpy as np
import torch
import umap  # type: ignore[import]
from sklearn.manifold import TSNE
from torch import Tensor
from torch.utils.data import DataLoader
from tqdm.auto import tqdm

from task1_art_classification.src.dataset import get_dataloaders
from task1_art_classification.src.model import ArtCNNRNNClassifier


def set_seed(seed: int) -> None:
    """
    Set random seeds for reproducibility.
    """
    import random

    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def parse_args() -> argparse.Namespace:
    """
    Configure command-line arguments for embedding extraction and analysis.
    """
    parser = argparse.ArgumentParser(
        description="Extract CNN embeddings from the CNN-RNN model and perform dimensionality reduction.",
    )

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
        help="Directory containing the trained model and where to save analysis outputs.",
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
        help="Batch size for embedding extraction.",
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
    parser.add_argument(
        "--tsne-perplexity",
        type=float,
        default=30.0,
        help="Perplexity parameter for t-SNE.",
    )
    parser.add_argument(
        "--tsne-learning-rate",
        type=float,
        default=200.0,
        help="Learning rate parameter for t-SNE.",
    )
    parser.add_argument(
        "--umap-n-neighbors",
        type=int,
        default=15,
        help="Number of neighbors for UMAP.",
    )
    parser.add_argument(
        "--umap-min-dist",
        type=float,
        default=0.1,
        help="Minimum distance between points in UMAP embedding space.",
    )
    parser.add_argument(
        "--outlier-std",
        type=float,
        default=2.5,
        help="Number of standard deviations from cluster center to mark outliers.",
    )

    return parser.parse_args()


def load_model(
    checkpoint_path: Path,
    num_classes: int,
    device: torch.device,
) -> ArtCNNRNNClassifier:
    """
    Load a trained ArtCNNRNNClassifier from checkpoint.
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


def extract_embeddings(
    model: ArtCNNRNNClassifier,
    dataloader: DataLoader,
    device: torch.device,
) -> Tuple[np.ndarray, np.ndarray]:
    """
    Pass dataset images through the CNN encoder and extract feature embeddings.

    Embeddings are obtained by global average pooling the CNN feature maps:
        feature_map: (B, C, H', W') -> embedding: (B, C)

    Returns
    -------
    embeddings : np.ndarray of shape (N, C)
        Feature embeddings for all images.
    labels : np.ndarray of shape (N,)
        Corresponding integer labels.
    """
    all_embeddings: List[Tensor] = []
    all_labels: List[Tensor] = []

    with torch.no_grad():
        for images, labels in tqdm(dataloader, desc="Extract embeddings", leave=False):
            images = images.to(device, non_blocking=True)

            feature_map = model.extract_features(images)  # (B, C, H', W')
            # Global average pooling over spatial dimensions.
            embedding_batch = feature_map.mean(dim=(2, 3))  # (B, C)

            all_embeddings.append(embedding_batch.cpu())
            all_labels.append(labels)

    embeddings_tensor = torch.cat(all_embeddings, dim=0)
    labels_tensor = torch.cat(all_labels, dim=0)

    embeddings = embeddings_tensor.numpy()
    labels = labels_tensor.numpy()
    return embeddings, labels


def run_dimensionality_reduction(
    embeddings: np.ndarray,
    seed: int,
    tsne_perplexity: float,
    tsne_learning_rate: float,
    umap_n_neighbors: int,
    umap_min_dist: float,
) -> Tuple[np.ndarray, np.ndarray]:
    """
    Run t-SNE and UMAP on the embeddings to obtain 2D representations.
    """
    tsne = TSNE(
        n_components=2,
        perplexity=tsne_perplexity,
        learning_rate=tsne_learning_rate,
        random_state=seed,
        init="random",
    )
    tsne_embeds = tsne.fit_transform(embeddings)

    umap_model = umap.UMAP(
        n_components=2,
        n_neighbors=umap_n_neighbors,
        min_dist=umap_min_dist,
        random_state=seed,
    )
    umap_embeds = umap_model.fit_transform(embeddings)

    return tsne_embeds, umap_embeds


def detect_outliers(
    embeddings_2d: np.ndarray,
    labels: np.ndarray,
    class_names: List[str],
    std_threshold: float,
) -> List[Dict[str, object]]:
    """
    Detect outliers based on distance to class-specific cluster centers.

    For each class:
        - Compute the center (mean) in the 2D embedding space.
        - Compute distances of points to this center.
        - Mark points as outliers if distance > mean + std_threshold * std.

    Returns
    -------
    List of dictionaries, one per outlier sample.
    """
    outliers: List[Dict[str, object]] = []

    for class_idx, class_name in enumerate(class_names):
        class_mask = labels == class_idx
        class_indices = np.where(class_mask)[0]
        if class_indices.size == 0:
            continue

        class_points = embeddings_2d[class_indices]  # (Nc, 2)
        center = class_points.mean(axis=0, keepdims=True)  # (1, 2)
        dists = np.linalg.norm(class_points - center, axis=1)  # (Nc,)

        dist_mean = float(dists.mean())
        dist_std = float(dists.std(ddof=1)) if class_indices.size > 1 else 0.0
        threshold = dist_mean + std_threshold * dist_std

        for idx_in_class, global_idx in enumerate(class_indices):
            dist = float(dists[idx_in_class])
            if dist > threshold:
                outliers.append(
                    {
                        "index": int(global_idx),
                        "class_index": int(class_idx),
                        "class_name": class_name,
                        "distance": dist,
                        "distance_mean": dist_mean,
                        "distance_std": dist_std,
                    }
                )

    return outliers


def plot_embeddings(
    tsne_embeds: np.ndarray,
    umap_embeds: np.ndarray,
    labels: np.ndarray,
    class_names: List[str],
    save_path: Path,
) -> None:
    """
    Create a scatter plot of t-SNE and UMAP embeddings colored by artist.
    """
    num_classes = len(class_names)
    unique_labels = np.unique(labels)

    plt.figure(figsize=(14, 6))

    # t-SNE subplot.
    ax1 = plt.subplot(1, 2, 1)
    for idx in unique_labels:
        mask = labels == idx
        ax1.scatter(
            tsne_embeds[mask, 0],
            tsne_embeds[mask, 1],
            s=10,
            alpha=0.7,
            label=class_names[int(idx)],
        )
    ax1.set_title("t-SNE Embeddings")
    ax1.set_xlabel("Dim 1")
    ax1.set_ylabel("Dim 2")

    # UMAP subplot.
    ax2 = plt.subplot(1, 2, 2)
    for idx in unique_labels:
        mask = labels == idx
        ax2.scatter(
            umap_embeds[mask, 0],
            umap_embeds[mask, 1],
            s=10,
            alpha=0.7,
            label=class_names[int(idx)],
        )
    ax2.set_title("UMAP Embeddings")
    ax2.set_xlabel("Dim 1")
    ax2.set_ylabel("Dim 2")

    # Place a single legend outside the plots if number of classes is manageable.
    if num_classes <= 20:
        plt.legend(
            bbox_to_anchor=(1.05, 1.0),
            loc="upper left",
            borderaxespad=0.0,
            fontsize="small",
        )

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

    # Build DataLoader and dataset (use validation split for analysis).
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

    print("Extracting embeddings from validation set...")
    embeddings, labels = extract_embeddings(
        model=model,
        dataloader=val_loader,
        device=device,
    )

    # Optionally save embeddings and labels for reuse.
    embeddings_path = results_dir / "embeddings.npz"
    np.savez(
        embeddings_path,
        embeddings=embeddings,
        labels=labels,
        class_names=np.array(class_names),
    )
    print(f"Saved embeddings to: {embeddings_path}")

    print("Running t-SNE and UMAP...")
    tsne_embeds, umap_embeds = run_dimensionality_reduction(
        embeddings=embeddings,
        seed=args.seed,
        tsne_perplexity=args.tsne_perplexity,
        tsne_learning_rate=args.tsne_learning_rate,
        umap_n_neighbors=args.umap_n_neighbors,
        umap_min_dist=args.umap_min_dist,
    )

    # Plot embeddings colored by artist (class).
    tsne_plot_path = results_dir / "tsne_clusters.png"
    plot_embeddings(
        tsne_embeds=tsne_embeds,
        umap_embeds=umap_embeds,
        labels=labels,
        class_names=class_names,
        save_path=tsne_plot_path,
    )
    print(f"t-SNE / UMAP scatter plot saved to: {tsne_plot_path}")

    # Detect outliers in t-SNE space.
    outliers = detect_outliers(
        embeddings_2d=tsne_embeds,
        labels=labels,
        class_names=class_names,
        std_threshold=args.outlier_std,
    )

    outliers_path = results_dir / "outliers.csv"
    with outliers_path.open("w", newline="", encoding="utf-8") as csvfile:
        writer = csv.DictWriter(
            csvfile,
            fieldnames=[
                "index",
                "class_index",
                "class_name",
                "distance",
                "distance_mean",
                "distance_std",
            ],
        )
        writer.writeheader()
        for row in outliers:
            writer.writerow(row)

    print(f"Detected {len(outliers)} outliers. Details saved to: {outliers_path}")


if __name__ == "__main__":
    main()

