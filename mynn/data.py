import os
import pickle

import numpy as np


CIFAR10_MEAN = np.array([0.4914, 0.4822, 0.4465], dtype=np.float32).reshape(3, 1, 1)
CIFAR10_STD = np.array([0.2023, 0.1994, 0.2010], dtype=np.float32).reshape(3, 1, 1)
CIFAR10_CLASSES = (
    "airplane",
    "automobile",
    "bird",
    "cat",
    "deer",
    "dog",
    "frog",
    "horse",
    "ship",
    "truck",
)


def _load_cifar_batch(path):
    with open(path, "rb") as f:
        d = pickle.load(f, encoding="bytes")
    data = d[b"data"].reshape(-1, 3, 32, 32).astype(np.float32) / 255.0
    labels = np.array(d[b"labels"], dtype=np.int64)
    return data, labels


def load_cifar10(root="./data", normalize=True):
    base = os.path.join(root, "cifar-10-batches-py")
    if not os.path.isdir(base):
        raise FileNotFoundError(
            f"CIFAR-10 not found at {base}. Run ./download_data.sh first."
        )

    X_train_parts, y_train_parts = [], []
    for i in range(1, 6):
        X, y = _load_cifar_batch(os.path.join(base, f"data_batch_{i}"))
        X_train_parts.append(X)
        y_train_parts.append(y)
    X_train = np.concatenate(X_train_parts, axis=0)
    y_train = np.concatenate(y_train_parts, axis=0)
    X_test, y_test = _load_cifar_batch(os.path.join(base, "test_batch"))

    if normalize:
        X_train = normalize_cifar10(X_train)
        X_test = normalize_cifar10(X_test)

    return (X_train, y_train), (X_test, y_test)


def normalize_cifar10(X):
    return (X - CIFAR10_MEAN) / CIFAR10_STD


def denormalize_cifar10(X):
    return np.clip(X * CIFAR10_STD + CIFAR10_MEAN, 0.0, 1.0)


def augment_image(x, flip_prob=0.5, pad=4, crop_prob=0.5):
    if np.random.rand() < flip_prob:
        x = np.flip(x, axis=-1).copy()
    if pad > 0 and np.random.rand() < crop_prob:
        x_padded = np.pad(x, ((0, 0), (pad, pad), (pad, pad)), mode="reflect")
        H, W = x.shape[1], x.shape[2]
        h_start = np.random.randint(0, 2 * pad + 1)
        w_start = np.random.randint(0, 2 * pad + 1)
        x = x_padded[:, h_start:h_start + H, w_start:w_start + W].copy()
    return x


def split_dataset(X, y, val_ratio=0.1, random_state=42):
    rng = np.random.RandomState(random_state)
    n = len(X)
    indices = rng.permutation(n)
    val_size = int(n * val_ratio)
    val_idx = indices[:val_size]
    train_idx = indices[val_size:]
    return (X[train_idx], y[train_idx]), (X[val_idx], y[val_idx])
