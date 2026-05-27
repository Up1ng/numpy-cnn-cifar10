import numpy as np

from ..data import augment_image


class DataLoader:
    def __init__(self, X, y, batch_size, shuffle=False, augment=False, drop_last=False):
        self.X = np.asarray(X)
        self.y = np.asarray(y)
        self.batch_size = batch_size
        self.shuffle = shuffle
        self.drop_last = drop_last
        if augment is True:
            self.augment_fn = augment_image
        elif callable(augment):
            self.augment_fn = augment
        else:
            self.augment_fn = None
        self.n_samples = len(X)

    def __iter__(self):
        indices = np.arange(self.n_samples)
        if self.shuffle:
            np.random.shuffle(indices)
        for start in range(0, self.n_samples, self.batch_size):
            end = start + self.batch_size
            if end > self.n_samples:
                if self.drop_last:
                    break
                end = self.n_samples
            batch_idx = indices[start:end]
            X_batch = self.X[batch_idx]
            if self.augment_fn is not None:
                X_batch = np.stack([self.augment_fn(img) for img in X_batch])
            yield X_batch, self.y[batch_idx]

    def __len__(self):
        if self.drop_last:
            return self.n_samples // self.batch_size
        return (self.n_samples + self.batch_size - 1) // self.batch_size
