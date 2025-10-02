from typing import Dict
from torchmetrics import ConfusionMatrix
import torch
import torch.nn as nn
import torch.nn.functional as F
from torchvision.transforms import Compose, Normalize, ToTensor
import numpy as np  
from torchvision.transforms import Compose, Normalize, ToTensor

def get_train_transforms():
    tfm = Compose([
        ToTensor(), 
        Normalize((0.5,), (0.5,))])
    def apply(batch):
        batch["image"] = [tfm(img) for img in batch["image"]]
        return batch
    return apply

def get_eval_transforms():
    tfm = Compose([ToTensor(), Normalize((0.5,), (0.5,))])

    def apply(batch):
        batch["image"] = [tfm(img) for img in batch["image"]]
        return batch
    return apply

class Net(nn.Module):
    def __init__(self, num_classes: int = 8):
        super(Net, self).__init__()
        self.layer1 = nn.Sequential(
            nn.Conv2d(1, 32, kernel_size=3, padding=1),
            nn.ReLU(),
            nn.MaxPool2d(kernel_size=2, stride=2))
        self.layer2 = nn.Sequential(
            nn.Conv2d(32, 64, kernel_size=3, padding=1),
            nn.ReLU(),
            nn.MaxPool2d(kernel_size=2, stride=2))
        self.layer3 = nn.Sequential(
            nn.Conv2d(64, 128, kernel_size=3, padding=1),
            nn.ReLU(),
            nn.MaxPool2d(kernel_size=2, stride=2))
        self.flatten = nn.Flatten()
        self.fc1 = nn.Linear(128 * 3 * 3, 128)
        self.relu = nn.ReLU()
        self.fc2 = nn.Linear(128, num_classes)

    def forward(self, x):
        x = self.layer1(x)
        x = self.layer2(x)
        x = self.layer3(x)
        x = self.flatten(x)
        x = self.fc1(x)
        x = self.relu(x)
        x = self.fc2(x)
        return x

def get_weights(net):
    # Reihenfolge festhalten
    sd = net.state_dict()
    arrays = []
    for k in sd.keys():
        t = sd[k]
        # detach/cpu und als NumPy (float/bool/int bleiben erhalten)
        arrays.append(t.detach().cpu().numpy())
    return arrays

def set_weights(model, weights):
    sd = model.state_dict()
    keys = list(sd.keys())
    if len(keys) != len(weights):
        raise ValueError(f"Längen-Mismatch: {len(keys)} keys vs {len(weights)} arrays")

    new_sd = {}
    for k, w_np in zip(keys, weights):
        tgt = sd[k]
        # Optional: NaN/Inf check
        if not np.isfinite(w_np).all():
            raise ValueError(f"Nicht-finite Werte in Parameter '{k}'")

        t = torch.from_numpy(w_np)
        # auf Ziel-Device/-Dtype bringen
        t = t.to(device=tgt.device, dtype=tgt.dtype)
        if t.shape != tgt.shape:
            raise ValueError(f"Shape-Mismatch bei '{k}': {tuple(t.shape)} != {tuple(tgt.shape)}")
        new_sd[k] = t

    model.load_state_dict(new_sd, strict=True)


def metrics_from_cm(cm: np.ndarray) -> Dict[str, float]:
    """
    Berechnet Accuracy, Precision/Recall/Specificity/F1 (macro & weighted) aus
    einer quadratischen Confusion-Matrix (shape [C, C]).
    Numerisch stabil via `eps`. Gibt zusätzlich `cm_json` zurück.
    """
    eps = 1e-12
    assert cm.ndim == 2 and cm.shape[0] == cm.shape[1], "cm muss quadratisch sein"
    cm = cm.astype(np.float64, copy=False)

    C  = cm.shape[0]
    TP = np.diag(cm)
    FP = cm.sum(axis=0) - TP
    FN = cm.sum(axis=1) - TP
    TN = cm.sum() - (TP + FP + FN)

    precision_c   = TP / (TP + FP + eps)
    recall_c      = TP / (TP + FN + eps)
    specificity_c = TN  / (TN + FP + eps)
    f1_c          = 2 * precision_c * recall_c / (precision_c + recall_c + eps)

    accuracy = TP.sum() / (cm.sum() + eps)

    support = cm.sum(axis=1)                 # Samples je Klasse
    w = support / (support.sum() + eps)      # Gewichte für weighted

    metrics = {
        "accuracy":              float(accuracy),
        "precision_macro":       float(precision_c.mean()),
        "recall_macro":          float(recall_c.mean()),
        "specificity_macro":     float(specificity_c.mean()),
        "f1_macro":              float(f1_c.mean()),
    }
    return metrics

def evaluate(model, loader, device):
    model.eval()
    correct, total, running_loss = 0, 0, 0.0
    with torch.no_grad():
        for x, y in loader:
            x, y = x.to(device), y.to(device).long()
            logits = model(x)
            loss = F.cross_entropy(logits, y, reduction="sum")  # summieren für korrektes Gewicht
            running_loss += loss.item()

            preds = logits.argmax(dim=1)
            correct += (preds == y).sum().item()
            total += y.size(0)

    avg_loss = running_loss / total
    accuracy = correct / total
    return avg_loss, accuracy


@torch.no_grad()
def evaluate_with_cm(model, dataloader, device, num_classes: int):
    model.eval()
    # das noch prüfen also num_classes maybe als konstante
    cm_metric = ConfusionMatrix(task="multiclass", num_classes=num_classes).to(device)
    n_samples = 0
    ce_total = 0.0

    for batch in dataloader:
        x, y = (batch["image"], batch["label"]) if isinstance(batch, dict) else batch
        x, y = x.to(device), y.to(device).long() # falls loader y nicht schon als long liefert

        logits = model(x)
        if logits.dim() < 2:
            raise ValueError(f"Expected logits with shape (B, C, ...), got {tuple(logits.shape)}")
        if logits.size(1) != num_classes:
            raise ValueError(f"logits.size(1)={logits.size(1)} != num_classes={num_classes}")

        ce_mean = F.cross_entropy(logits, y, reduction="mean")
        batch_size = y.size(0)
        ce_total += ce_mean.item() * batch_size
        n_samples += batch_size

        preds = logits.argmax(dim=1)
        cm_metric.update(preds, y)

    avg_loss = ce_total / max(1, n_samples)
    cm = cm_metric.compute().detach().cpu().numpy().astype(np.float64)
    metrics =metrics_from_cm(cm)
    metrics["loss"] = float(avg_loss)

    return avg_loss, metrics, cm