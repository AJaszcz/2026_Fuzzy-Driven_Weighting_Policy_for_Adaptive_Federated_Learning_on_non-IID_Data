import random
from typing import List, Tuple

import torch
from torch.utils.data import DataLoader, Subset
from torchvision import datasets, transforms
import numpy as np


def load_clients(
    num_clients: int,
    batch_size: int,
    dataset: str = "mnist",
    split_type: str = "iid",
    non_iid_labels_per_client: int = 2,
    val_ratio: float = 0.2,
    seed: int = 42,
):
    """
    Clients receive data ONLY from the training set.
    Each client locally splits its data into train/val.
    """

    random.seed(seed)
    torch.manual_seed(seed)
    np.random.seed(seed)

    transform = transforms.Compose([transforms.ToTensor()])

    # -----------------------------
    # Load TRAIN set only
    # -----------------------------
    if dataset == "mnist":
        full_train = datasets.MNIST(
            root="./data", 
            train=True, 
            download=True, 
            transform=transform
        )
        num_classes = 10

    elif dataset == "emnist":
        full_train = datasets.EMNIST(
            root="./data",
            split="balanced",
            train=True,
            download=True,
            transform=transform,
        )
        num_classes = 47

    elif dataset == "cifar10":
        full_train = datasets.CIFAR10(
            root="./data",
            train=True,
            download=True,
            transform=transform,
        )
        num_classes = 10

    elif dataset == "cifar100":
        full_train = datasets.CIFAR100(
            root="./data",
            train=True,
            download=True,
            transform=transform,
        )
        num_classes = 100

    else:
        raise ValueError("dataset must be 'mnist' or 'emnist'")

    # -----------------------------
    # IID SPLIT
    # -----------------------------
    if split_type == "iid":
        indices = list(range(len(full_train)))
        random.shuffle(indices)

        split_size = len(indices) // num_clients
        clients = []

        for i in range(num_clients):
            client_idx = indices[i * split_size:(i + 1) * split_size]

            # local train/val split
            val_len = int(len(client_idx) * val_ratio)
            val_idx = client_idx[:val_len]
            train_idx = client_idx[val_len:]

            clients.append((
                DataLoader(
                    Subset(full_train, train_idx),
                    batch_size=batch_size,
                    shuffle=True,
                ),
                DataLoader(
                    Subset(full_train, val_idx),
                    batch_size=batch_size,
                    shuffle=False,
                ),
            ))

        return clients

    # -----------------------------
    # NON-IID SPLIT (label skew)
    # -----------------------------
    elif split_type == "non-iid":
        MIN_SAMPLES_PER_CLIENT = 1000
        # ---- hyperparameters (can be exposed if you want) ----
        label_alpha = 0.5        # smaller = stronger label skew
        quantity_alpha = 0.5     # smaller = more uneven client sizes

        labels = full_train.targets
        if isinstance(labels, list):
            labels = torch.tensor(labels)

        num_samples = len(full_train)

        # -----------------------------
        # Quantity skew (client sizes)
        # -----------------------------
        client_sizes = np.random.dirichlet(
            alpha=[quantity_alpha] * num_clients
        )
        client_sizes = (client_sizes * num_samples).astype(int)

        # fix rounding
        diff = num_samples - client_sizes.sum()
        client_sizes[0] += diff

        # -----------------------------
        # Label → indices
        # -----------------------------
        label_indices = {
            c: (labels == c).nonzero(as_tuple=True)[0].tolist()
            for c in range(num_classes)
        }

        for c in label_indices:
            random.shuffle(label_indices[c])

        # -----------------------------
        # Dirichlet label allocation
        # -----------------------------
        client_indices = [[] for _ in range(num_clients)]

        for c in range(num_classes):
            idxs = label_indices[c]
            if len(idxs) == 0:
                continue

            proportions = np.random.dirichlet(
                alpha=[label_alpha] * num_clients
            )
            proportions = (proportions * len(idxs)).astype(int)

            diff = len(idxs) - proportions.sum()
            proportions[0] += diff

            start = 0
            for i in range(num_clients):
                client_indices[i].extend(
                    idxs[start:start + proportions[i]]
                )
                start += proportions[i]

        # -----------------------------
        # Enforce quantity skew + local train/val split
        # -----------------------------
        clients = []

        for i in range(num_clients):
            random.shuffle(client_indices[i])

            # enforce client size
            # client_idx = client_indices[i][:client_sizes[i]]

            # val_len = int(len(client_idx) * val_ratio)
            # val_idx = client_idx[:val_len]
            # train_idx = client_idx[val_len:]
            client_idx = client_indices[i][:client_sizes[i]]

            # ---- SAFETY: ensure non-empty client ----
            if len(client_idx) < MIN_SAMPLES_PER_CLIENT:
                # steal samples from the largest client
                largest_client = max(
                    range(num_clients),
                    key=lambda j: len(client_indices[j])
                )

                needed = MIN_SAMPLES_PER_CLIENT - len(client_idx)
                client_idx.extend(client_indices[largest_client][:needed])
                del client_indices[largest_client][:needed]

            # local train/val split
            val_len = max(1, int(len(client_idx) * val_ratio))
            val_idx = client_idx[:val_len]
            train_idx = client_idx[val_len:]


            clients.append((
                DataLoader(
                    Subset(full_train, train_idx),
                    batch_size=batch_size,
                    shuffle=True,
                ),
                DataLoader(
                    Subset(full_train, val_idx),
                    batch_size=batch_size,
                    shuffle=False,
                ),
            ))

        return clients

    else:
        raise ValueError("split_type must be 'iid' or 'non-iid'")

def load_test_set(
    dataset: str,
    batch_size: int,
):
    transform = transforms.Compose([transforms.ToTensor()])

    if dataset == "mnist":
        test_dataset = datasets.MNIST(
            root="./data", train=False, download=True, transform=transform
        )

    elif dataset == "emnist":
        test_dataset = datasets.EMNIST(
            root="./data",
            split="balanced",
            train=False,
            download=True,
            transform=transform,
        )

    elif dataset == "cifar10":
        test_dataset = datasets.CIFAR10(
            root="./data",
            train=False,
            download=True,
            transform=transform,
        )

    elif dataset == "cifar100":
        test_dataset = datasets.CIFAR100(
            root="./data",
            train=False,
            download=True,
            transform=transform,
        )
        
    else:
        raise ValueError("dataset must be 'mnist' or 'emnist'")

    return DataLoader(
        test_dataset,
        batch_size=batch_size,
        shuffle=False,
    )
