import torch
import torch.optim as optim
from itertools import product

DATASET_CLASS_COUNT = {
    "mnist": 10,
    "emnist": 47,
    "cifar10": 10,
    "cifar100": 100,
}

class Config:
    def __init__(self, **kwargs):
        # defaults
        self.NUM_CLIENTS = 100
        self.CLIENT_EPOCHS = 1
        self.FED_ROUNDS = 1000
        self.BATCH_SIZE = 64
        self.OPTIMIZER_FN = optim.Adam
        self.DATASET = "mnist"
        self.SPLIT_TYPE = "non-iid"
        self.AGGREGATION = "standard"
        self.TOP_A = 3
        self.ACCEPT_GLOBAL_IF_BETTER = False
        self.PARAMETER_NAMES = ["val_loss", "val_acc", "entropy", "divergence"]
        # self.DEVICE = "cuda:1" if torch.cuda.is_available() else "cpu"
        self.DEVICE:str

        # override from kwargs
        for k, v in kwargs.items():
            setattr(self, k, v)

        self.NUM_CLASSES = DATASET_CLASS_COUNT[self.DATASET]

    def to_string(self):
        return "_".join(
            f"{k}={v}"
            for k, v in sorted(self.__dict__.items())
            if k.isupper()
        )
    
    def short_description(self):
        return f"{self.SPLIT_TYPE}_{self.DATASET}_{self.NUM_CLIENTS}:{self.TOP_A}_{self.FED_ROUNDS}R_{self.AGGREGATION}"

    def to_dict(self):
        return dict(self.__dict__)
