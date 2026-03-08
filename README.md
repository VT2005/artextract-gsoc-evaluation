## ArtExtract – GSoC Evaluation

### Project Overview

This repository contains the implementation for the **ArtExtract** Google Summer of Code (GSoC) evaluation.  
The focus is on **Task 1: Artwork Classification**, where the goal is to build a research-grade, end‑to‑end pipeline for classifying artworks using a **convolutional–recurrent (CNN–RNN) architecture** in PyTorch.

The project includes:
- A modular dataset loader for the WikiArt dataset.
- A CNN–RNN classifier combining ResNet-50 and Bidirectional LSTMs.
- A robust training and evaluation pipeline with standard metrics and visualizations.
- Feature embedding analysis and outlier detection for qualitative inspection.

### Task Description

Task 1 addresses **supervised image classification** of artworks. Given an input painting, the model predicts discrete labels such as:
- **Artist** (who created the artwork)
- **Style** (e.g. Impressionism, Cubism)
- **Genre** (e.g. landscape, portrait)

The current implementation focuses on an **artist classification** setup but the infrastructure is general enough to support style and genre classification through configurable label mappings.

### Dataset

The project uses the **WikiArt** dataset, a large-scale collection of artworks across many artists, styles, and genres.

Expected directory structure:
- `task1_art_classification/data/wikiart/`  
  - `artist_name_1/`  
    - `image1.jpg`  
    - `image2.jpg`  
  - `artist_name_2/`  
    - `image3.jpg`  
    - `...`

Key dataset features in this repository:
- Implemented via a custom `WikiArtDataset` class using `torch.utils.data.Dataset`.
- Supports **artist**, **style**, or **genre** labels via optional mapping from folder names to label space.
- Applies ImageNet-style preprocessing (RGB conversion, resize to 224×224, normalization).
- Handles corrupted images safely by validating and skipping unreadable files.
- Provides a reproducible **train/validation split** and ready-to-use `DataLoader` objects.

### Model Architecture

The core model is **`ArtCNNRNNClassifier`**, a convolutional–recurrent network designed for artwork classification:

- **CNN Backbone**  
  - ResNet-50 pretrained on ImageNet (`torchvision.models.resnet50`).  
  - Final pooling and classification layers removed to expose high-level feature maps of shape \((B, C, H', W')\).

- **Sequence Conversion**  
  - Spatial feature maps are reshaped into a sequence of feature vectors: \((B, H' \cdot W', C)\).  
  - Each spatial location is treated as a “token” in a sequence, analogous to a patch in vision transformers or a time step in sequence models.

- **RNN Module**  
  - Bidirectional LSTM (`BiLSTM`) with:
    - Hidden size: 512  
    - Number of layers: 2  
  - Processes the sequence of spatial features to capture **global contextual dependencies** across the image, beyond the local receptive fields of the CNN.

- **Classifier Head**  
  - Dropout regularization.  
  - Linear layer mapping the concatenated BiLSTM features to class logits.  
  - Softmax probabilities used for evaluation and visualization.

#### Why CNN + RNN for Artwork Classification?

Artworks often contain rich **spatial structure**, compositional patterns, and localized motifs. A CNN alone is effective at extracting **local and mid-level features**, but may struggle to explicitly encode the **global arrangement** of these elements.

By flattening the CNN feature map into a sequence and feeding it into a **Bidirectional LSTM**, the model can:
- Integrate information across distant regions of the image (global context).
- Model relationships between compositional elements (e.g. foreground vs background, subject vs setting).
- Improve robustness to variations in layout and style while leveraging strong CNN feature extractors.

This CNN–RNN design is especially suitable for **art** where stylistic cues may emerge from both local brush strokes and long-range structure.

### Training Pipeline

The training code lives in `task1_art_classification/src/train.py` and provides a **production-style** PyTorch training loop with:

- **Configurable hyperparameters** via CLI:
  - Data root, results directory, batch size, number of epochs, learning rate, weight decay, train/val split, image size, etc.
- **Reproducibility**:
  - Global seeding for Python, NumPy, and PyTorch (CPU + CUDA).
  - Deterministic cuDNN settings when appropriate.
- **Data loading**:
  - Train/validation `DataLoader`s with augmentation on the training set.
  - GPU-friendly options (`pin_memory`, `num_workers`, `persistent_workers`).
- **Optimization**:
  - `Adam` optimizer with weight decay for regularization.
  - `CrossEntropyLoss` for multi-class classification.
  - `StepLR` learning rate scheduler to decay the LR over time.
- **Monitoring**:
  - Per-epoch tracking of training and validation loss and accuracy.
  - Console logging of metrics and learning rate.
  - JSON history export to `results/training_history.json`.
- **Checkpointing**:
  - Best model (by validation accuracy) saved to `results/best_model.pth` with model and optimizer state.

### Evaluation Metrics

Evaluation is implemented in `task1_art_classification/src/evaluate.py`. The script:

- Loads the best checkpoint and validation split.
- Computes standard classification metrics using **scikit-learn**:
  - Overall accuracy.
  - Macro-averaged precision, recall, and F1 score.
  - Top‑5 accuracy (fraction of samples where the correct label is among the top‑5 predicted).
- Generates detailed analytics:
  - **Confusion matrix** heatmap (via seaborn + matplotlib), saved to `results/confusion_matrix.png`.
  - **Classification report** with per-class precision/recall/F1, printed to stdout.
- Stores scalar metrics in `results/metrics.json` for later analysis or reporting.

### Outlier Detection

To better understand the learned feature space and dataset quality, `task1_art_classification/src/outlier_detection.py` performs **embedding analysis and outlier detection**:

1. **Embedding Extraction**  
   - Passes validation images through the **CNN encoder** (ResNet-50 trunk).  
   - Applies global average pooling to obtain a compact feature embedding for each image.

2. **Dimensionality Reduction**  
   - Uses **t-SNE** and **UMAP** to project high-dimensional embeddings into 2D.  
   - Saves a combined t-SNE/UMAP scatter plot colored by artist to `results/tsne_clusters.png`.

3. **Outlier Detection**  
   - For each artist, computes the 2D cluster center in t-SNE space.  
   - Computes distances from each point to its artist’s center.  
   - Marks artworks as outliers if their distance exceeds `mean + k ⋅ std` (configurable threshold).  
   - Writes a CSV of detected outliers (indices, artist labels, distances) to `results/outliers.csv`.

This pipeline helps identify **atypical artworks**, potential label noise, and interesting edge cases for further qualitative review.

### Repository Structure

High-level layout:

- `task1_art_classification/`  
  - `src/`  
    - `dataset.py` – WikiArt dataset loader, transforms, `get_dataloaders` utility.  
    - `model.py` – `ArtCNNRNNClassifier` CNN–RNN architecture.  
    - `train.py` – Training script with CLI, seeding, and checkpointing.  
    - `evaluate.py` – Evaluation script with metrics and confusion matrix.  
    - `outlier_detection.py` – Embedding extraction, t-SNE/UMAP visualization, outlier detection.  
  - `data/wikiart/` – Root folder for WikiArt images (not included in repo).  
  - `notebooks/task1_demo.ipynb` – End‑to‑end demonstration notebook for Task 1.\
- `README.md` – Project overview and documentation (this file).

### Results

Exact numerical results depend on the subset and configuration of the WikiArt dataset. The pipeline is designed to produce:

- Stable training curves with improving training and validation accuracy.  
- Reasonable top‑1 and top‑5 accuracy on the validation set.  
- Confusion matrices and reports that highlight which artists/styles are best or worst recognized.  
- Meaningful structure in the t-SNE / UMAP plots (clusters by artist/style).  
- Interpretable outlier sets revealing atypical or noisy samples.

These outputs are suitable for inclusion in a technical report or as part of a Google Summer of Code evaluation submission.

### Future Work

Several extensions can further strengthen this project:

- **Multi-task learning**: Jointly predict artist, style, and genre using a shared CNN–RNN backbone and multiple heads.
- **Richer architectures**: Explore transformer-based sequence models on top of CNN features or pure vision transformers for comparison.
- **Curriculum and data curation**: Use outlier detection to refine the dataset, relabel noisy samples, or design curriculum learning schedules.\
- **Explainability**: Add attribution methods (e.g. Grad-CAM) to visualize which regions of the painting drive the model’s decisions.
- **Hyperparameter search**: Systematically tune training hyperparameters and architectures for stronger baselines.

Overall, this repository provides a **clean, modular, and extensible codebase** for research on artwork classification and can serve as a strong foundation for a full GSoC project under the ArtExtract initiative.