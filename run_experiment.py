import torch
import random
from federated import aggregation, client, serverless_round_standard, serverless_round_fuzzy
from utils.config import Config
from model.models import get_model
from data.split import load_clients, load_test_set

from typing import Dict, Callable, List

def set_seed(seed=42):
    random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)

def run_experiment(config:Config):
    set_seed()
    data_splits = load_clients(
        num_clients=config.NUM_CLIENTS,
        batch_size=config.BATCH_SIZE,
        dataset=config.DATASET,
        split_type=config.SPLIT_TYPE,
    )

    test_dl = load_test_set(
        dataset=config.DATASET,
        batch_size=config.BATCH_SIZE,
    )

    model_fn = get_model(config.DATASET)

    clients = [
        client.Client(
            i,
            model_fn,
            *data_splits[i],
            config=config,
            DEVICE=config.DEVICE,
        )
        for i in range(config.NUM_CLIENTS)
    ]

    global_model = model_fn().to(config.DEVICE)

    for rnd in range(config.FED_ROUNDS):
        print(f"Round {rnd+1}")

        if config.AGGREGATION == "fuzzy":
            global_model = serverless_round_fuzzy.federated_round(
                clients=clients,
                config=config,
                aggregator=aggregation.weighted_fedavg,
                global_model=global_model,
                test_dl=test_dl,
            )
        else:
            global_model = serverless_round_standard.federated_round(
                clients=clients,
                config=config,
                aggregator=aggregation.weighted_fedavg,
                global_model=global_model,
                test_dl=test_dl,
            )

    return global_model
