"""
Trainer Module for CNN-BiLSTM with Additive Temporal Attention (Branch B).

Implements PyTorch training pipeline:
- SpecAugment data augmentation during training only (time mask, freq mask, noise).
- Normalization parameters fitted strictly on training partition.
- Adam optimizer (learning rate 3e-4).
- Early stopping on validation loss with checkpoint saving.
- Returns trained model, validation history, predictions, and test metrics.
"""

import copy
import os
from typing import Any, Dict, List, Optional, Tuple
import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, Dataset

from src.evaluation.classification_metrics import compute_ser_metrics
from src.models.cnn_bilstm import CNNBiLSTMAttention


class SpecAugment:
    """
    SpecAugment for Log-Mel spectrograms (applied during training only).
    - Time masking up to max_time_mask frames
    - Frequency masking up to max_freq_mask Mel bins
    - Gaussian noise addition with std_noise
    """
    def __init__(
        self,
        max_time_mask: int = 12,
        max_freq_mask: int = 8,
        std_noise: float = 0.015,
    ):
        self.max_time_mask = max_time_mask
        self.max_freq_mask = max_freq_mask
        self.std_noise = std_noise

    def __call__(self, spec: torch.Tensor) -> torch.Tensor:
        # spec: (1, F, T)
        aug_spec = spec.clone()
        _, F_dim, T_dim = aug_spec.shape

        # 1. Frequency mask
        f_len = np.random.randint(0, self.max_freq_mask + 1)
        if f_len > 0 and F_dim > f_len:
            f0 = np.random.randint(0, F_dim - f_len)
            aug_spec[:, f0 : f0 + f_len, :] = 0.0

        # 2. Time mask
        t_len = np.random.randint(0, self.max_time_mask + 1)
        if t_len > 0 and T_dim > t_len:
            t0 = np.random.randint(0, T_dim - t_len)
            aug_spec[:, :, t0 : t0 + t_len] = 0.0

        # 3. Additive Gaussian noise
        if self.std_noise > 0.0:
            noise = torch.randn_like(aug_spec) * self.std_noise
            aug_spec = aug_spec + noise

        return aug_spec


class SpectrogramDataset(Dataset):
    def __init__(
        self,
        specs: np.ndarray,
        labels: np.ndarray,
        mean: float,
        std: float,
        augment: bool = False,
        spec_augment: Optional[SpecAugment] = None,
    ):
        self.specs = specs  # (N, 64, 401)
        self.labels = labels
        self.mean = mean
        self.std = std if std > 1e-6 else 1.0
        self.augment = augment
        self.spec_augment = spec_augment if spec_augment is not None else SpecAugment()

    def __len__(self) -> int:
        return len(self.labels)

    def __getitem__(self, idx: int) -> Tuple[torch.Tensor, torch.Tensor]:
        spec = (self.specs[idx] - self.mean) / self.std
        tensor = torch.tensor(spec, dtype=torch.float32).unsqueeze(0)  # (1, 64, 401)
        if self.augment:
            tensor = self.spec_augment(tensor)
        label = torch.tensor(self.labels[idx], dtype=torch.long)
        return tensor, label


class CNNBiLSTMTrainer:
    def __init__(
        self,
        num_classes: int = 6,
        n_mels: int = 64,
        bilstm_hidden: int = 128,
        dense_dim: int = 128,
        dropout: float = 0.40,
        batch_size: int = 32,
        lr: float = 3e-4,
        epochs: int = 50,
        patience: int = 10,
        device: Optional[str] = None,
        random_seed: int = 42,
        conv_blocks: Optional[List[Dict[str, Any]]] = None,
    ):
        if device is None:
            if torch.backends.mps.is_available():
                self.device = torch.device("mps")
            elif torch.cuda.is_available():
                self.device = torch.device("cuda")
            else:
                self.device = torch.device("cpu")
        else:
            self.device = torch.device(device)

        self.num_classes = num_classes
        self.n_mels = n_mels
        self.bilstm_hidden = bilstm_hidden
        self.dense_dim = dense_dim
        self.dropout = dropout
        self.batch_size = batch_size
        self.lr = lr
        self.epochs = epochs
        self.patience = patience
        self.random_seed = random_seed
        self.conv_blocks = conv_blocks

    def train_and_evaluate(
        self,
        X_train: np.ndarray,
        y_train: np.ndarray,
        X_val: np.ndarray,
        y_val: np.ndarray,
        X_test: np.ndarray,
        y_test: np.ndarray,
    ) -> Dict[str, Any]:
        torch.manual_seed(self.random_seed)
        np.random.seed(self.random_seed)

        # 1. Normalization statistics calculated strictly on training set
        train_mean = float(np.mean(X_train))
        train_std = float(np.std(X_train))

        train_ds = SpectrogramDataset(X_train, y_train, mean=train_mean, std=train_std, augment=True)
        val_ds = SpectrogramDataset(X_val, y_val, mean=train_mean, std=train_std, augment=False)
        test_ds = SpectrogramDataset(X_test, y_test, mean=train_mean, std=train_std, augment=False)

        train_loader = DataLoader(train_ds, batch_size=self.batch_size, shuffle=True, drop_last=False)
        val_loader = DataLoader(val_ds, batch_size=self.batch_size, shuffle=False)
        test_loader = DataLoader(test_ds, batch_size=self.batch_size, shuffle=False)

        # 2. Build model
        model = CNNBiLSTMAttention(
            num_classes=self.num_classes,
            n_mels=self.n_mels,
            bilstm_hidden=self.bilstm_hidden,
            dense_dim=self.dense_dim,
            classifier_dropout=self.dropout,
            conv_blocks=self.conv_blocks,
        ).to(self.device)

        optimizer = torch.optim.Adam(model.parameters(), lr=self.lr)
        criterion = nn.CrossEntropyLoss()

        best_val_loss = float("inf")
        best_state = None
        epochs_no_improve = 0
        history = {"train_loss": [], "val_loss": [], "val_acc": []}

        # 3. Training Loop
        for epoch in range(self.epochs):
            model.train()
            total_train_loss = 0.0
            for bx, by in train_loader:
                bx = bx.to(self.device)
                by = by.to(self.device)

                optimizer.zero_grad()
                logits, _ = model(bx)
                loss = criterion(logits, by)
                loss.backward()
                optimizer.step()
                total_train_loss += loss.item() * len(by)

            avg_train_loss = total_train_loss / len(train_ds)

            # Validation
            model.eval()
            total_val_loss = 0.0
            correct = 0
            with torch.no_grad():
                for bx, by in val_loader:
                    bx = bx.to(self.device)
                    by = by.to(self.device)
                    logits, _ = model(bx)
                    loss = criterion(logits, by)
                    total_val_loss += loss.item() * len(by)
                    preds = logits.argmax(dim=-1)
                    correct += (preds == by).sum().item()

            avg_val_loss = total_val_loss / len(val_ds)
            val_acc = correct / len(val_ds)

            history["train_loss"].append(avg_train_loss)
            history["val_loss"].append(avg_val_loss)
            history["val_acc"].append(val_acc)

            # Checkpoint & Early Stopping
            improved = avg_val_loss < best_val_loss
            if (epoch + 1) % 5 == 0 or improved:
                mark = "*" if improved else " "
                print(f"  Epoch {epoch+1:02d}/{self.epochs} | Train Loss: {avg_train_loss:.4f} | Val Loss: {avg_val_loss:.4f} | Val Acc: {val_acc*100:.1f}% {mark}", flush=True)
            if avg_val_loss < best_val_loss:
                best_val_loss = avg_val_loss
                best_state = copy.deepcopy(model.state_dict())
                epochs_no_improve = 0
            else:
                epochs_no_improve += 1
                if epochs_no_improve >= self.patience:
                    break

        # 4. Load best checkpoint
        if best_state is not None:
            model.load_state_dict(best_state)

        # 5. Evaluate on Test set
        model.eval()
        test_preds = []
        test_probs = []
        with torch.no_grad():
            for bx, by in test_loader:
                bx = bx.to(self.device)
                logits, _ = model(bx)
                probs = torch.softmax(logits, dim=-1).cpu().numpy()
                preds = probs.argmax(axis=-1)
                test_preds.extend(preds)
                test_probs.extend(probs)

        y_pred = np.array(test_preds)
        y_prob = np.array(test_probs)
        metrics = compute_ser_metrics(y_true=y_test, y_pred=y_pred)

        return {
            "model": model,
            "metrics": metrics,
            "y_true": y_test,
            "y_pred": y_pred,
            "y_prob": y_prob,
            "norm_mean": train_mean,
            "norm_std": train_std,
            "history": history,
            "best_val_loss": best_val_loss,
        }
