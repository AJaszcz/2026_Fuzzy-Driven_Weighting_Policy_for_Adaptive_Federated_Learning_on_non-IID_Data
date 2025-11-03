from itertools import product
from utils.config import Config

EXPERIMENT_GRID = {
    "DATASET": ["emnist", "cifar10"],
    "NUM_CLIENTS": [100],
    "FED_ROUNDS" : [1000],
    "SPLIT_TYPE": ["iid"],
    "AGGREGATION": ["fuzzy"],
    "TOP_A": [3, 10, 30],
    "ACCEPT_GLOBAL_IF_BETTER": [False], # deprecated
}

def generate_configs():
    keys = EXPERIMENT_GRID.keys()
    values = EXPERIMENT_GRID.values()

    for combo in product(*values):
        kwargs = dict(zip(keys, combo))
        yield Config(**kwargs)
