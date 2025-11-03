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

from federated.parameters import validation_accuracy, validation_loss, ParameterComputer
from federated.client import Client
from utils.config import Config

def federated_round(clients: List[Client],
                    config: Config,
                    aggregator: Callable,
                    global_model: nn.Module,
                    test_dl:torch.utils.data.DataLoader):

    # Local training + evaluation
    metrics = {}
    for c in clients:
        c.train(config.CLIENT_EPOCHS)
        metrics[c.id] = c.validate(c.model)

    selected = sorted(metrics.items(), key=lambda item: item[1], reverse=True)[:config.TOP_A]
    sum_acc = sum(a[1] for a in selected)
    selected = {id:value/sum_acc for id, value in selected}
    
    # Aggregation
    # print(selected)
    models = [clients[k].model for k in selected.keys()]
    global_model = aggregator(models, list(selected.values()), config=config)

    mean_old_acc = 0.0
    mean_new_acc = 0.0
    for c in clients:
        old_acc = c.validate(c.model)
        new_acc = c.validate(global_model)
        mean_old_acc+=old_acc
        mean_new_acc+=new_acc
        c.model.load_state_dict(global_model.state_dict())
    print(f"Mean acc old: {(100*mean_old_acc/len(clients)):.2f}, new:{(100*mean_new_acc)/len(clients):.2f},  test: {100*validation_accuracy(global_model, test_dl, device=config.DEVICE):.2f}")

    print("Round finished")
    return global_model