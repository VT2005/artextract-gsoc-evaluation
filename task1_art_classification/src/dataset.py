from __future__ import annotations

from pathlib import Path
from typing import Callable, Dict, Iterable, List, Mapping, Optional, Sequence, Tuple, Union

from PIL import Image, UnidentifiedImageError
import torch
from torch.utils.data import Dataset, DataLoader
from torchvision import transforms as T


IMAGENET_MEAN: Tuple[float, float, float] = (0.485, 0.456, 0.406)
IMAGENET_STD: Tuple[float, float, float] = (0.229, 0.224, 0.225)

IMG_EXTENSIONS: Tuple[str, ...] = (".jpg", ".jpeg", ".png", ".bmp", ".tiff", ".gif")


def _is_image_file(path: Path) -> bool:
    """Return True if the path has a known image extension."""
    return path.suffix.lower() in IMG_EXTENSIONS


def pil_loader(path: Path) -> Image.Image:
    """
    Load an image file as an RGB PIL Image.

    This ensures all images are converted to RGB, regardless of source mode.
    """
    with Image.open(path) as img:
        return img.convert("RGB")


class WikiArtDataset(Dataset):
    """
    PyTorch Dataset for the WikiArt dataset.

    The dataset assumes images are stored in a folder structure like:

        root/
            artist_name_1/
                image1.jpg
                image2.jpg
                ...
            artist_name_2/
                image3.jpg
                ...

    By default, the folder names are treated as **artist labels**. To support
    alternative label types (e.g. style or genre), you can pass a
    ``label_mapping`` that maps artist names (folder names) to another label
    space (e.g. style or genre). Multiple artists can map to the same style
    or genre label.

    Parameters
    ----------
    root:
        Root directory of the WikiArt dataset.
    target_type:
        A string describing the label type used for classification. This is
        informational only; the actual label values are determined by the
        directory names and optional ``label_mapping``.
        Typical values: ``"artist"``, ``"style"``, or ``"genre"``.
    transform:
        Optional torchvision-style transform to apply to the PIL image.
    label_mapping:
        Optional mapping from original folder name (artist) to target label
        (e.g. style or genre). If provided, this is used to derive the
        labels; otherwise the folder names themselves are labels.
    validate_images:
        If True, attempt to open each image once during dataset construction
        and silently skip files that cannot be opened. This adds a one-time
        overhead up front but avoids training crashing on corrupted files.
    samples:
        Optional precomputed list of (image_path, label_index) pairs. Intended
        for reuse when constructing train/validation splits.
    classes:
        Optional precomputed list of class names corresponding to label
        indices.
    class_to_idx:
        Optional precomputed mapping from class name to label index.
    """

    def __init__(
        self,
        root: Union[str, Path],
        target_type: str = "artist",
        transform: Optional[Callable] = None,
        label_mapping: Optional[Mapping[str, str]] = None,
        validate_images: bool = True,
        samples: Optional[Sequence[Tuple[Union[str, Path], int]]] = None,
        classes: Optional[Sequence[str]] = None,
        class_to_idx: Optional[Mapping[str, int]] = None,
    ) -> None:
        super().__init__()
        self.root = Path(root)
        if not self.root.is_dir():
            raise ValueError(f"Root directory does not exist or is not a directory: {self.root}")

        self.target_type = target_type
        self.transform = transform
        self.label_mapping = dict(label_mapping) if label_mapping is not None else None

        if samples is not None:
            if classes is None or class_to_idx is None:
                raise ValueError("If 'samples' is provided, 'classes' and 'class_to_idx' must also be provided.")
            # Reuse precomputed samples and label metadata.
            self.samples: List[Tuple[Path, int]] = [(Path(p), int(idx)) for p, idx in samples]
            self.classes: List[str] = list(classes)
            self.class_to_idx: Dict[str, int] = dict(class_to_idx)
        else:
            self.samples, self.classes, self.class_to_idx = self._make_dataset(validate_images=validate_images)

        if not self.samples:
            raise RuntimeError(f"No valid image files found in directory: {self.root}")

    def _make_dataset(
        self,
        validate_images: bool,
    ) -> Tuple[List[Tuple[Path, int]], List[str], Dict[str, int]]:
        samples: List[Tuple[Path, int]] = []
        class_to_idx: Dict[str, int] = {}
        classes: List[str] = []

        for class_dir in sorted(p for p in self.root.iterdir() if p.is_dir()):
            original_label = class_dir.name

            # Map original label (artist) to target label (artist/style/genre).
            if self.label_mapping is not None:
                label_name = self.label_mapping.get(original_label)
                if label_name is None:
                    # Skip artists not present in the mapping.
                    continue
            else:
                label_name = original_label

            if label_name not in class_to_idx:
                class_index = len(class_to_idx)
                class_to_idx[label_name] = class_index
                classes.append(label_name)
            else:
                class_index = class_to_idx[label_name]

            for path in sorted(class_dir.rglob("*")):
                if not path.is_file() or not _is_image_file(path):
                    continue

                if validate_images:
                    try:
                        with Image.open(path) as img:
                            img.verify()
                    except (UnidentifiedImageError, OSError):
                        # Corrupted or unreadable image; skip it safely.
                        continue

                samples.append((path, class_index))

        return samples, classes, class_to_idx

    def __len__(self) -> int:
        return len(self.samples)

    def __getitem__(self, index: int) -> Tuple[torch.Tensor, int]:
        """
        Load and return a single sample: (image_tensor, label_index).

        Images are always converted to RGB and normalized by the provided
        transform (if any). This is fully compatible with GPU training; the
        returned tensors can be moved to CUDA devices by the training loop.
        """
        path, label = self.samples[index]

        try:
            img = pil_loader(path)
        except (UnidentifiedImageError, OSError) as exc:
            # As a final safeguard for corrupted images that slipped through
            # (e.g. when validate_images=False), raise a clear error rather
            # than failing silently.
            raise RuntimeError(f"Failed to load image: {path}") from exc

        if self.transform is not None:
            img = self.transform(img)

        if not isinstance(img, torch.Tensor):
            raise TypeError("Transform must return a torch.Tensor.")

        return img, label

    def __repr__(self) -> str:
        return (
            f"{self.__class__.__name__}(root={self.root!s}, "
            f"target_type={self.target_type!r}, "
            f"num_samples={len(self)}, num_classes={len(self.classes)})"
        )


def get_default_transforms(image_size: int = 224, is_train: bool = True) -> T.Compose:
    """
    Return recommended torchvision transforms for WikiArt images.

    All pipelines:
    - Convert image to tensor
    - Resize/crop to (image_size, image_size)
    - Normalize with ImageNet statistics

    Training pipeline additionally includes simple augmentation.
    """
    if is_train:
        transform_list: List[Callable] = [
            T.Resize(image_size + 32),
            T.RandomResizedCrop(image_size),
            T.RandomHorizontalFlip(),
            T.ToTensor(),
            T.Normalize(mean=IMAGENET_MEAN, std=IMAGENET_STD),
        ]
    else:
        transform_list = [
            T.Resize(image_size + 32),
            T.CenterCrop(image_size),
            T.ToTensor(),
            T.Normalize(mean=IMAGENET_MEAN, std=IMAGENET_STD),
        ]

    return T.Compose(transform_list)


def _train_val_split_indices(
    dataset_size: int,
    val_split: float,
    shuffle: bool = True,
    random_seed: int = 42,
) -> Tuple[List[int], List[int]]:
    """
    Create train/validation indices for a dataset of given size.

    This utility keeps the split logic separate and reusable.
    """
    if not 0.0 < val_split < 1.0:
        raise ValueError(f"'val_split' must be between 0 and 1, got {val_split}.")

    indices = list(range(dataset_size))
    if shuffle:
        generator = torch.Generator()
        generator.manual_seed(random_seed)
        permuted = torch.randperm(dataset_size, generator=generator).tolist()
        indices = permuted

    split = int(round(dataset_size * (1.0 - val_split)))
    train_indices = indices[:split]
    val_indices = indices[split:]

    if not train_indices or not val_indices:
        raise ValueError(
            f"Invalid split; got {len(train_indices)} train and {len(val_indices)} val samples "
            f"for dataset size {dataset_size} and val_split={val_split}."
        )

    return train_indices, val_indices


def get_dataloaders(
    root: Union[str, Path],
    batch_size: int = 32,
    num_workers: int = 4,
    val_split: float = 0.1,
    shuffle_dataset: bool = True,
    random_seed: int = 42,
    image_size: int = 224,
    target_type: str = "artist",
    label_mapping: Optional[Mapping[str, str]] = None,
    pin_memory: bool = True,
    persistent_workers: Optional[bool] = None,
    validate_images: bool = True,
) -> Tuple[DataLoader, DataLoader, WikiArtDataset, WikiArtDataset]:
    """
    Create train and validation DataLoaders for the WikiArt dataset.

    Parameters
    ----------
    root:
        Root directory of the WikiArt dataset.
    batch_size:
        Batch size used by both train and validation loaders.
    num_workers:
        Number of worker processes for data loading.
    val_split:
        Fraction of the dataset to use for validation (0 < val_split < 1).
    shuffle_dataset:
        Whether to shuffle dataset indices before splitting into train/val.
    random_seed:
        Seed controlling the train/val split when shuffling.
    image_size:
        Final spatial size (height and width) of images fed to the model.
    target_type:
        Label type description (e.g. "artist", "style", or "genre").
    label_mapping:
        Optional mapping from original artist names (folder names) to style or
        genre labels. When provided, multiple artists can share a label.
    pin_memory:
        If True, pin memory in DataLoader for faster GPU transfers.
    persistent_workers:
        If None, defaults to ``num_workers > 0``.
    validate_images:
        Whether to scan for and skip corrupted images upfront.

    Returns
    -------
    (train_loader, val_loader, train_dataset, val_dataset)
    """
    root = Path(root)

    if persistent_workers is None:
        persistent_workers = num_workers > 0

    base_dataset = WikiArtDataset(
        root=root,
        target_type=target_type,
        transform=None,
        label_mapping=label_mapping,
        validate_images=validate_images,
    )

    train_indices, val_indices = _train_val_split_indices(
        dataset_size=len(base_dataset),
        val_split=val_split,
        shuffle=shuffle_dataset,
        random_seed=random_seed,
    )

    # Reuse computed samples and label metadata while allowing different transforms.
    train_samples = [base_dataset.samples[i] for i in train_indices]
    val_samples = [base_dataset.samples[i] for i in val_indices]

    train_dataset = WikiArtDataset(
        root=root,
        target_type=target_type,
        transform=get_default_transforms(image_size=image_size, is_train=True),
        label_mapping=label_mapping,
        validate_images=False,
        samples=train_samples,
        classes=base_dataset.classes,
        class_to_idx=base_dataset.class_to_idx,
    )

    val_dataset = WikiArtDataset(
        root=root,
        target_type=target_type,
        transform=get_default_transforms(image_size=image_size, is_train=False),
        label_mapping=label_mapping,
        validate_images=False,
        samples=val_samples,
        classes=base_dataset.classes,
        class_to_idx=base_dataset.class_to_idx,
    )

    train_loader = DataLoader(
        train_dataset,
        batch_size=batch_size,
        shuffle=True,
        num_workers=num_workers,
        pin_memory=pin_memory,
        persistent_workers=persistent_workers,
    )

    val_loader = DataLoader(
        val_dataset,
        batch_size=batch_size,
        shuffle=False,
        num_workers=num_workers,
        pin_memory=pin_memory,
        persistent_workers=persistent_workers,
    )

    return train_loader, val_loader, train_dataset, val_dataset


if __name__ == "__main__":
    # Minimal usage example.
    #
    # This example assumes images are stored in:
    #   task1_art_classification/data/wikiart/
    # with the structure:
    #   data/wikiart/
    #       artist_name/
    #           image1.jpg
    #           image2.jpg
    #
    # Adapt the path below as needed for your environment.
    wikiart_root = Path("task1_art_classification/data/wikiart")

    train_loader, val_loader, train_dataset, val_dataset = get_dataloaders(
        root=wikiart_root,
        batch_size=32,
        num_workers=4,
        val_split=0.1,
        image_size=224,
        target_type="artist",
        pin_memory=True,
    )

    # Example: iterate over one batch and print shapes.
    for images, labels in train_loader:
        print(f"Image batch shape: {images.shape}")
        print(f"Label batch shape: {labels.shape}")
        break

