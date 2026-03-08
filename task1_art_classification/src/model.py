from __future__ import annotations

from typing import Dict, Tuple

import torch
from torch import Tensor, nn
from torchvision.models import ResNet50_Weights, resnet50


class ArtCNNRNNClassifier(nn.Module):
    """
    Convolutional–recurrent model for artwork classification.

    Architecture:
        Input image (B, 3, H, W)
        → ResNet50 backbone (pretrained, no final FC / pooling)
        → Feature map (B, C, H', W')
        → Flatten spatial dims into sequence: (B, H' * W', C)
        → Bidirectional LSTM over sequence
        → Fully connected classification head + softmax.

    This module is fully compatible with GPU training; move it and
    input tensors to a CUDA device via ``model.to(device)`` and
    ``images.to(device)``.
    """

    def __init__(
        self,
        num_classes: int,
        lstm_hidden_size: int = 512,
        lstm_num_layers: int = 2,
        fine_tune_cnn: bool = False,
        dropout_p: float = 0.5,
    ) -> None:
        """
        Parameters
        ----------
        num_classes:
            Number of target classes for classification.
        lstm_hidden_size:
            Hidden size for the Bidirectional LSTM.
        lstm_num_layers:
            Number of stacked LSTM layers.
        fine_tune_cnn:
            If False, freeze the CNN backbone weights. If True, allow
            gradients to flow into the ResNet backbone.
        dropout_p:
            Dropout probability in the classification head.
        """
        super().__init__()

        # ------------------------------------------------------------------
        # CNN BACKBONE (ResNet50, pretrained on ImageNet)
        # ------------------------------------------------------------------
        backbone = resnet50(weights=ResNet50_Weights.IMAGENET1K_V1)

        # Remove the global average pooling and final fully connected layer.
        # The resulting module outputs a feature map of shape:
        #   (B, 2048, H', W')  where for 224x224 input, H' = W' = 7.
        self.cnn = nn.Sequential(*list(backbone.children())[:-2])
        cnn_output_channels = 2048

        if not fine_tune_cnn:
            for param in self.cnn.parameters():
                param.requires_grad = False

        # ------------------------------------------------------------------
        # RECURRENT MODULE (Bidirectional LSTM)
        # ------------------------------------------------------------------
        # Input to LSTM at each time step is a feature vector of size C.
        self.lstm = nn.LSTM(
            input_size=cnn_output_channels,
            hidden_size=lstm_hidden_size,
            num_layers=lstm_num_layers,
            batch_first=True,  # input and output tensors are (B, T, D)
            bidirectional=True,
        )

        # Because the LSTM is bidirectional, the output feature dimension
        # at each time step is 2 * lstm_hidden_size.
        lstm_output_dim = 2 * lstm_hidden_size

        # ------------------------------------------------------------------
        # CLASSIFICATION HEAD
        # ------------------------------------------------------------------
        self.dropout = nn.Dropout(p=dropout_p)
        self.classifier = nn.Linear(lstm_output_dim, num_classes)
        self.softmax = nn.Softmax(dim=-1)

    def extract_features(self, x: Tensor) -> Tensor:
        """
        Extract convolutional feature maps from input images.

        Parameters
        ----------
        x:
            Input images of shape (B, 3, H, W).

        Returns
        -------
        Tensor
            Feature map of shape (B, C, H', W'), typically
            (B, 2048, 7, 7) for 224x224 inputs with ResNet50.
        """
        return self.cnn(x)

    def _features_to_sequence(self, feature_map: Tensor) -> Tensor:
        """
        Convert a spatial feature map into a sequence for the LSTM.

        Parameters
        ----------
        feature_map:
            Tensor of shape (B, C, H', W').

        Returns
        -------
        Tensor
            Sequence tensor of shape (B, T, C) where
            T = H' * W' (sequence length) and C is the channel dimension.
        """
        batch_size, channels, height, width = feature_map.shape

        # Rearrange dimensions to (B, H', W', C) then flatten spatial dims.
        # After reshape, sequence length T = H' * W'.
        sequence = feature_map.permute(0, 2, 3, 1).contiguous()
        sequence = sequence.view(batch_size, height * width, channels)
        return sequence

    def forward(self, x: Tensor) -> Dict[str, Tensor]:
        """
        Forward pass through CNN → LSTM → classifier.

        Parameters
        ----------
        x:
            Input images of shape (B, 3, H, W).

        Returns
        -------
        Dict[str, Tensor]
            - "logits": raw, unnormalized class scores of shape (B, num_classes).
            - "probabilities": softmax-normalized class probabilities with the same shape.

        Note
        ----
        For training with ``nn.CrossEntropyLoss``, it is recommended to use
        the raw logits directly and let the loss function handle the softmax.
        """
        # 1) CNN feature extraction: (B, 3, H, W) → (B, C, H', W')
        feature_map = self.extract_features(x)

        # 2) Convert spatial feature map into a sequence: (B, C, H', W') → (B, T, C)
        sequence = self._features_to_sequence(feature_map)

        # 3) Bidirectional LSTM over the sequence.
        #    lstm_out shape: (B, T, 2 * hidden_size) because bidirectional=True.
        lstm_out, _ = self.lstm(sequence)

        # 4) Pool over the temporal dimension.
        #    Here we take the last time step from the sequence as a summary
        #    representation for classification:
        #        features_for_cls: (B, 2 * hidden_size).
        features_for_cls = lstm_out[:, -1, :]

        # 5) Classification head: dropout → linear → logits → softmax.
        logits = self.classifier(self.dropout(features_for_cls))
        probabilities = self.softmax(logits)

        return {"logits": logits, "probabilities": probabilities}


if __name__ == "__main__":
    # ----------------------------------------------------------------------
    # Small shape test with dummy data to verify the architecture.
    # ----------------------------------------------------------------------
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    num_classes = 10
    batch_size = 4
    image_size = 224

    model = ArtCNNRNNClassifier(num_classes=num_classes).to(device)
    model.eval()

    # Dummy input batch: (B, 3, 224, 224)
    dummy_images = torch.randn(batch_size, 3, image_size, image_size, device=device)

    with torch.no_grad():
        outputs = model(dummy_images)

    logits: Tensor = outputs["logits"]
    probabilities: Tensor = outputs["probabilities"]

    print(f"Logits shape: {logits.shape}")              # Expected: (B, num_classes)
    print(f"Probabilities shape: {probabilities.shape}")  # Expected: (B, num_classes)
    print(f"Probabilities sum over classes (per sample): {probabilities.sum(dim=-1)}")

