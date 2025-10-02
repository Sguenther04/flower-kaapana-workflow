# flower_model/training.py
from dataclasses import dataclass
from typing import Optional, List
import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.optim as optim

@dataclass
class TrainConfig:
    epochs: int = 1
    lr: float = 1e-3
    weight_decay: float = 0.0

class LossAugmenter:
    """Interface für optionale Zusatzterme (z.B. FedProx)."""
    def penalty(self, model: nn.Module) -> torch.Tensor:
        # Skalar-Tensor auf dem Modell-Device
        return torch.zeros((), device=next(model.parameters()).device)


class FedProxPenalty(LossAugmenter):
    def __init__(self, global_params: dict[str, torch.Tensor], mu: float = 0.1):
        # Keine gemeinsame dtype-Erzwingung! Je Param eigener dtype/device.
        self.global_params = {k: v.detach().clone() for k, v in global_params.items()}
        self.mu = float(mu)

    def penalty(self, model: nn.Module) -> torch.Tensor:
        dev = next(model.parameters()).device
        prox = torch.zeros((), device=dev)
        for name, w in model.named_parameters():
            if not w.requires_grad:
                continue
            w0 = self.global_params[name]
            # im Zweifel auf Modell-Param-Device/dtype bringen
            if w0.device != w.device or w0.dtype != w.dtype:
                w0 = w0.to(device=w.device, dtype=w.dtype)
            prox = prox + (w - w0).pow(2).sum()
        return 0.5 * self.mu * prox

    

def train_epoch(
    model: nn.Module,
    loader,
    optimizer: optim.Optimizer,
    reg: Optional[LossAugmenter],
    device: torch.device,
) -> float:
    """Trainiert eine Epoche; gibt den durchschnittlichen Trainings-Loss (CE + optional Prox) pro Beispiel zurück."""
    model.train()
    running_total_loss, total_ex = 0.0, 0

    for batch in loader:
        # dict- oder tuple-Batches unterstützen
        x, y = (batch["image"], batch["label"]) if isinstance(batch, dict) else batch
        x, y = x.to(device), y.to(device).long() # falls loader y nicht schon als long liefert

        optimizer.zero_grad(set_to_none=True)
        logits = model(x)
        ce_mean = F.cross_entropy(logits, y, reduction="mean")  # Batch-Mittel
        prox = reg.penalty(model) if reg is not None else 0.0
        loss = ce_mean + prox

        loss.backward()
        #torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
        optimizer.step()

        batch_size = x.size(0)
        running_total_loss += ce_mean.item() * batch_size    # gewichtete Summe über Beispiele
        total_ex += batch_size

    return running_total_loss / max(1, total_ex)

def trainf(
    model: nn.Module,
    loader,
    epochs:int,
    lr:float,
    device: torch.device,
    regularizer: Optional[LossAugmenter] = None,
) -> float:
    """Trainiert cfg.epochs lokale Epochen; gibt den Loss der *letzten* Epoche (CE + optional Prox) zurück."""
    model.to(device)
    opt = optim.Adam(model.parameters(), lr=lr)
    #opt = optim.SGD(model.parameters(), lr=lr, momentum=0.9, weight_decay=1e-4)
    
    avg = 0.0
    for _ in range(epochs):
        avg = train_epoch(model, loader, opt, regularizer, device)
    return avg
