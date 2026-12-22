"""Optional MLX network for the near DES classifier experiment."""
import mlx.core as mx
import mlx.nn as nn
import mlx.optimizers as optim
import numpy as np


class StampCNN(nn.Module):
    """Share filters across nights and pool symmetrically so order cannot reveal a shuffle."""

    def __init__(self, n_features, channels=2):
        super().__init__()
        self.encode = nn.Sequential(
            nn.Conv2d(channels, 8, 3, stride=2, padding=1), nn.SiLU(),
            nn.Conv2d(8, 16, 3, stride=2, padding=1), nn.SiLU(),
            nn.Conv2d(16, 16, 3, stride=2), nn.SiLU(),
        )
        self.classify = nn.Sequential(nn.Linear(3*3*16*3+n_features, 32), nn.SiLU(), nn.Linear(32, 1))

    def __call__(self, x, features):
        encoded = self.encode(x.reshape(-1, 25, 25, x.shape[-1])).reshape(len(x), 17, -1)
        nights = encoded[:, :16]
        parts = [nights.mean(1), nights.max(1), encoded[:, 16]]
        if features.shape[1]:
            parts.append(features)
        return self.classify(mx.concatenate(parts, axis=1)).reshape(-1)


def batch(x, features):
    return mx.array(np.ascontiguousarray(x), mx.float32), mx.array(features, mx.float32)


def train(x, features, y, weights, seed):
    mx.random.seed(seed)
    rng = np.random.default_rng(seed)
    model = StampCNN(features.shape[1], channels=x.shape[-1])
    optimizer = optim.AdamW(learning_rate=.002)

    def loss(model, x, f, target):
        return nn.losses.binary_cross_entropy(model(x, f), target)

    step = nn.value_and_grad(model, loss)
    for epoch in range(20):
        losses = []
        for idx in rng.choice(len(y), size=(32, 64), p=weights):
            # Rotate all the nights and their stack together.
            patches = np.rot90(x[idx], int(rng.integers(4)), axes=(2, 3))
            if rng.integers(2):
                patches = patches[:, :, :, ::-1]
            value, grads = step(model, *batch(patches, features[idx]), mx.array(y[idx], mx.float32))
            optimizer.update(model, grads)
            mx.eval(model.parameters(), optimizer.state, value)
            losses.append(value.item())
        if not np.isfinite(losses).all():
            raise ValueError("non-finite training loss")
        if epoch % 5 == 4:
            print("epoch", epoch+1, "mean loss", round(float(np.mean(losses)), 5), flush=True)
    return model


def predict(model, x, features):
    model.eval()
    return np.concatenate([np.array(model(*batch(x[i:i+64], features[i:i+64]))) for i in range(0, len(x), 64)])
