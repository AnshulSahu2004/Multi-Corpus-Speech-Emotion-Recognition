"""
CNN-BiLSTM with Additive Temporal Attention (Branch B).

Implements the paper-specified deep architecture:
1. Log-Mel Spectrogram input: (B, 1, 64, 401)
2. Block 1:
   - 2x Conv2d(32, 3x3, pad=1), BatchNorm2d, ReLU
   - MaxPool2d(2, 2) -> (B, 32, 32, 200)
   - Dropout2d(0.20)
3. Block 2:
   - 2x Conv2d(64, 3x3, pad=1), BatchNorm2d, ReLU
   - MaxPool2d(2, 2) -> (B, 64, 16, 100)
   - Dropout2d(0.25)
4. Block 3:
   - 2x Conv2d(128, 3x3, pad=1), BatchNorm2d, ReLU (last_conv)
   - MaxPool2d(2, 1) -> (B, 128, 8, 100)
   - Dropout2d(0.30)
5. Sequence Reshaping:
   - Permute (B, C, F, T) -> (B, T, C * F) = (B, 100, 1024)
6. Bidirectional LSTM:
   - hidden_size: 128 per direction -> 256 combined
   - output: (B, 100, 256)
7. Additive Temporal Attention:
   - Context vector c: (B, 256)
8. Classifier:
   - Linear(256, 128), ReLU, BatchNorm1d(128), Dropout(0.40)
   - Linear(128, 6) -> 6-class emotion logits
"""

from typing import Optional, Tuple
from math import prod
import torch
import torch.nn as nn
import torch.nn.functional as F

from src.models.attention import AdditiveTemporalAttention


class ConvBlock(nn.Module):
    def __init__(
        self,
        in_channels: int,
        out_channels: int,
        kernel_size: Tuple[int, int],
        pool_size: Tuple[int, int],
        dropout_p: float,
    ):
        super().__init__()
        padding = tuple(k // 2 for k in kernel_size)
        self.conv1 = nn.Conv2d(in_channels, out_channels, kernel_size=kernel_size, padding=padding)
        self.bn1 = nn.BatchNorm2d(out_channels)
        self.conv2 = nn.Conv2d(out_channels, out_channels, kernel_size=kernel_size, padding=padding)
        self.bn2 = nn.BatchNorm2d(out_channels)
        self.pool = nn.MaxPool2d(kernel_size=pool_size)
        self.drop = nn.Dropout2d(p=dropout_p)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = F.relu(self.bn1(self.conv1(x)))
        x = F.relu(self.bn2(self.conv2(x)))
        x = self.pool(x)
        x = self.drop(x)
        return x


class CNNBiLSTMAttention(nn.Module):
    def __init__(
        self,
        num_classes: int = 6,
        n_mels: int = 64,
        bilstm_hidden: int = 128,
        dense_dim: int = 128,
        classifier_dropout: float = 0.40,
        conv_blocks: Optional[list[dict]] = None,
    ):
        super().__init__()
        if conv_blocks is None:
            conv_blocks = [
                {"filters": 32, "kernel_size": [3, 3], "pool_size": [2, 2], "dropout": 0.20},
                {"filters": 64, "kernel_size": [3, 3], "pool_size": [2, 2], "dropout": 0.25},
                {"filters": 128, "kernel_size": [3, 3], "pool_size": [2, 1], "dropout": 0.30},
            ]
        if len(conv_blocks) != 3:
            raise ValueError("CNN-BiLSTM architecture requires exactly three convolutional blocks")
        settings = []
        in_channels = 1
        for block in conv_blocks:
            out_channels = int(block["filters"])
            settings.append((in_channels, out_channels, tuple(block["kernel_size"]),
                             tuple(block["pool_size"]), float(block["dropout"])))
            in_channels = out_channels
        self.block1, self.block2, self.block3 = [
            ConvBlock(in_ch, out_ch, kernel_size=kernel, pool_size=pool, dropout_p=drop)
            for in_ch, out_ch, kernel, pool, drop in settings
        ]

        # After 3 blocks, frequency dimension: 64 // 2 // 2 // 2 = 8
        # Channel dimension: 128. Flattened freq-channel feature size = 128 * 8 = 1024
        freq_reduction = prod(settings_i[3][0] for settings_i in settings)
        self.seq_feature_dim = settings[-1][1] * (n_mels // freq_reduction)

        # Sequence projection: 1024 -> 128 to optimize recurrent transitions
        self.seq_proj = nn.Linear(self.seq_feature_dim, bilstm_hidden)

        # Sequence Encoder: Bidirectional LSTM
        self.bilstm = nn.LSTM(
            input_size=bilstm_hidden,
            hidden_size=bilstm_hidden,
            num_layers=1,
            batch_first=True,
            bidirectional=True,
        )
        bilstm_total_dim = bilstm_hidden * 2  # 256

        # Temporal Additive Attention
        self.attention = AdditiveTemporalAttention(hidden_dim=bilstm_total_dim, attention_dim=dense_dim)

        # Classifier
        self.fc1 = nn.Linear(bilstm_total_dim, dense_dim)
        self.bn_dense = nn.BatchNorm1d(dense_dim)
        self.drop_dense = nn.Dropout(p=classifier_dropout)
        self.out_proj = nn.Linear(dense_dim, num_classes)

        # Storage for Grad-CAM activations & gradients
        self._last_conv_activations: Optional[torch.Tensor] = None
        self._last_conv_gradients: Optional[torch.Tensor] = None

    def get_last_conv_layer(self) -> nn.Module:
        """Return the last convolutional layer (conv2 of block3) for Grad-CAM."""
        return self.block3.conv2

    def forward(
        self,
        x: torch.Tensor,
        return_attention: bool = False,
    ) -> Tuple[torch.Tensor, Optional[torch.Tensor]]:
        """
        Args:
            x: Log-Mel spectrogram tensor of shape (B, 1, 64, T) or (B, 64, T)
            return_attention: If True, also returns attention weights
        Returns:
            logits: (B, num_classes)
            attention_weights: Optional (B, T_seq)
        """
        if x.ndim == 3:
            x = x.unsqueeze(1)  # (B, 1, 64, T)

        # Conv Blocks
        x1 = self.block1(x)
        x2 = self.block2(x1)
        x3 = self.block3(x2)  # (B, 128, F_reduced, T_reduced)

        # Reshape for sequence model: (B, C, F, T) -> (B, T, C, F) -> (B, T, C * F)
        B, C, F_dim, T_dim = x3.shape
        seq_input = x3.permute(0, 3, 1, 2).contiguous().view(B, T_dim, C * F_dim)
        seq_proj = F.relu(self.seq_proj(seq_input))

        # BiLSTM
        lstm_out, _ = self.bilstm(seq_proj)  # (B, T_dim, 256)

        # Temporal Attention
        context, attn_weights = self.attention(lstm_out)  # (B, 256), (B, T_dim)

        # Dense Classifier
        h = F.relu(self.bn_dense(self.fc1(context)))
        h = self.drop_dense(h)
        logits = self.out_proj(h)

        if return_attention:
            return logits, attn_weights
        return logits, None
