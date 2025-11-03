import torch
from typing import Dict, Callable, List
import torch.nn as nn
import random
from torch.utils.data import DataLoader, Subset
from federated.parameters import validation_accuracy, validation_loss, ParameterComputer
from utils.config import Config
from collections import Counter
import numpy as np

class Client:
    def __init__(self, cid, model_fn, train_loader:DataLoader, val_loader, config:Config, DEVICE ='cpu'):
        self.id = cid
        # model and training logic
        self.config = config
        self.device = DEVICE
        self.model:nn.Module = model_fn().to(DEVICE)
        self.train_loader:DataLoader = train_loader
        self.val_loader:DataLoader = val_loader
        self.optimizer = config.OPTIMIZER_FN(self.model.parameters())

        self.param_computer:ParameterComputer = ParameterComputer(config)
        self.client_params:Dict = {}

        # METADATA
        class_counts, dataset_size = self.compute_class_counts_from_loader(
            train_loader, device=DEVICE
        )

        self.dataset_size: int = dataset_size
        self.num_classes = config.NUM_CLASSES

        # Ensure all classes are present
        self.class_counts: Dict[int, int] = {
            c: class_counts.get(c, 0)
            for c in range(self.num_classes)
        }

        self.class_proportions: Dict[int, float] = {
            c: self.class_counts[c] / self.dataset_size
            for c in range(self.num_classes)
        }
    
        self.client_params['n_k'] = self.dataset_size
        self.client_params['class_counts'] = self.class_counts

    def train(self, epochs):
        self.model.train()
        for _ in range(epochs):
            for x, y in self.train_loader:
                x, y = x.to(self.device), y.to(self.device)
                self.optimizer.zero_grad()
                loss = torch.nn.functional.cross_entropy(self.model(x), y)
                loss.backward()
                self.optimizer.step()

    def validate(self, model): # accuracy only
        return validation_accuracy(
            model=model, 
            loader=self.val_loader,
            device=self.config.DEVICE
            )
    
    def compute_parameters(self, global_model=None):
        self.client_params = self.param_computer.compute(
            model=self.model,
            dataloader=self.val_loader,
            global_model=global_model
            )
        
    def compute_class_counts_from_loader(self, loader, device='cpu'):
        class_counts = Counter()
        total_samples = 0

        for _, y in loader:
            y = y.to(device)
            labels = y.view(-1).tolist()

            class_counts.update(labels)
            total_samples += len(labels)

        return class_counts, total_samples