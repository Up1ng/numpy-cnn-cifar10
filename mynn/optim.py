import numpy as np


class AdamW:
    def __init__(self, params, lr=1e-3, betas=(0.9, 0.999), eps=1e-8, weight_decay=0.0):
        self.params = list(params)
        self.lr = lr
        self.betas = betas
        self.eps = eps
        self.weight_decay = weight_decay
        self.state = {
            id(p): {"m": np.zeros_like(p.data), "v": np.zeros_like(p.data)}
            for p in self.params
        }
        self.timestep = 0

    def step(self):
        self.timestep += 1
        b1, b2 = self.betas
        bias_correction1 = 1 - b1 ** self.timestep
        bias_correction2 = 1 - b2 ** self.timestep

        for p in self.params:
            g = p.grad
            st = self.state[id(p)]
            st["m"] = b1 * st["m"] + (1 - b1) * g
            st["v"] = b2 * st["v"] + (1 - b2) * (g * g)
            m_hat = st["m"] / bias_correction1
            v_hat = st["v"] / bias_correction2
            p.data -= self.lr * (m_hat / (np.sqrt(v_hat) + self.eps) + self.weight_decay * p.data)

    def zero_grad(self):
        for p in self.params:
            p.grad.fill(0)


class CosineAnnealingLR:
    def __init__(self, optimizer, T_max, eta_min=1e-6, last_epoch=-1):
        self.optimizer = optimizer
        self.T_max = T_max
        self.eta_min = eta_min
        self.lr_max = optimizer.lr
        self.t = last_epoch

    def step(self):
        self.t += 1
        self.optimizer.lr = self.eta_min + 0.5 * (self.lr_max - self.eta_min) * (
            1 + np.cos(np.pi * self.t / self.T_max)
        )
