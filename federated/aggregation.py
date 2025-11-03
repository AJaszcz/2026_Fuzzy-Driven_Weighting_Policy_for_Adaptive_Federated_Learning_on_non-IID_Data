import torch
from typing import Dict, Callable, List
import torch.nn as nn
import random
from utils.config import Config
from model import models
from model.models import get_model


def weighted_fedavg(models: List[nn.Module], weights, config:Config):

    model_fn:Callable = get_model(config.DATASET)
    new_model:nn.Module = model_fn().to(config.DEVICE)
    state = new_model.state_dict()

    for k in state:
        state[k] = sum(
            w * m.state_dict()[k]
            for m, w in zip(models, weights)
        )
    new_model.load_state_dict(state)
    return new_model
