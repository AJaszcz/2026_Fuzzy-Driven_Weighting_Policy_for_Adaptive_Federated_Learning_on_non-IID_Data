import copy
import math
import random
from typing import Dict, Callable, List

import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.optim as optim

from torch.utils.data import DataLoader, Subset
from torchvision import datasets, transforms

from utils.config import Config

class ParameterComputer:
    def __init__(self, config:Config):
        self.parameters_dict = PARAMETERS_DICT  # dict[str, callable], zmienic aby bylo wybierane tylko z config
        self.config = config

    def compute(self, model, dataloader, global_model=None):
        results = {}
        model.eval()

        # tu trzeba by logike zmienic, ale w ten spsob tylko raz sie robi predykcje. Na razie bardzo na sztywno
        loss = 0
        correct, total = 0, 0
        entropies = []
        with torch.no_grad():
            for x, y in dataloader:
                x, y = x.to(self.config.DEVICE), y.to(self.config.DEVICE)
                pred = model(x)

                loss += F.cross_entropy(pred, y).item()
                # loss / len(loader)
                pred_hard = pred.argmax(dim=1)
                correct += (pred_hard == y).sum().item()
                total += y.size(0)
                probs = F.softmax(pred, dim=1)
                entropies.append(-(probs * probs.log()).sum(dim=1).mean())

        results['val_loss'] = reciprocal_transform(loss / len(dataloader))
        results['val_acc'] = correct / total
        results['entropy'] = reciprocal_transform(torch.stack(entropies).mean().item())
        results['divergence'] = reciprocal_transform(model_divergence(model, dataloader, global_model))
        # for name, fn in self.parameters_dict.items():
        #     if name not in results:
        #         results[name] = fn(model, dataloader, global_model)
        return results

def reciprocal_transform(metric):
    return 1/(1+metric)

def validation_loss(model, loader, device, *_):
    model.eval()
    loss = 0
    with torch.no_grad():
        for x, y in loader:
            x, y = x.to(device), y.to(device)
            loss += F.cross_entropy(model(x), y).item()
    return loss / len(loader)

def validation_accuracy(model, loader, device, *_):
    correct, total = 0, 0
    model.eval()
    with torch.no_grad():
        for x, y in loader:
            x, y = x.to(device), y.to(device)
            pred = model(x).argmax(dim=1)
            correct += (pred == y).sum().item()
            total += y.size(0)
    return correct / total

def prediction_entropy(model, loader, device, *_):
    model.eval()
    entropies = []
    with torch.no_grad():
        for x, _ in loader:
            x = x.to(device)
            probs = F.softmax(model(x), dim=1)
            entropies.append(-(probs * probs.log()).sum(dim=1).mean())
    return torch.stack(entropies).mean().item()

def model_divergence(model, _, prev_global):
    if prev_global is None:
        return 0.0
    div = 0.0
    for p, g in zip(model.parameters(), prev_global.parameters()):
        div += torch.norm(p - g).item()
    return div/10 #TODO: TEMPORARY NERF

def validation_precision_recall(model, loader, num_classes, device):
    """
    Returns:
        precision: torch.Tensor [num_classes]
        recall: torch.Tensor [num_classes]
    """
    model.eval()

# ignore 
    tp = torch.zeros(num_classes, device=device)
    fp = torch.zeros(num_classes, device=device)
    fn = torch.zeros(num_classes, device=device)

    with torch.no_grad():
        for x, y in loader:
            x = x.to(device)
            y = y.to(device)

            preds = model(x).argmax(dim=1)

            for c in range(num_classes):
                tp[c] += ((preds == c) & (y == c)).sum()
                fp[c] += ((preds == c) & (y != c)).sum()
                fn[c] += ((preds != c) & (y == c)).sum()

    precision = tp / (tp + fp + 1e-8)
    recall = tp / (tp + fn + 1e-8)

    return precision.cpu(), recall.cpu()

PARAMETERS_DICT = {
    "val_loss" : validation_loss,
    "val_acc": validation_accuracy,
    "entropy" : prediction_entropy,
    "divergence": model_divergence
}