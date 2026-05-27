import numpy as np

from .module import Tensor, is_grad_enabled


class CrossEntropyLoss:
    def __call__(self, logits, labels):
        return self.forward(logits, labels)

    def forward(self, logits, labels):
        if isinstance(logits, Tensor):
            logits_data = logits.data
            prev_back = logits._backward
        else:
            logits_data = np.asarray(logits)
            prev_back = None

        labels = np.asarray(labels)
        max_log = np.max(logits_data, axis=1, keepdims=True)
        exp_log = np.exp(logits_data - max_log)
        softmax = exp_log / np.sum(exp_log, axis=1, keepdims=True)

        N = len(labels)
        correct_logprobs = -np.log(softmax[np.arange(N), labels] + 1e-8)
        loss_value = float(np.mean(correct_logprobs))

        if not is_grad_enabled() or prev_back is None:
            return Tensor(loss_value)

        def _back(grad):
            dscores = softmax.copy()
            dscores[np.arange(N), labels] -= 1
            dscores = dscores * (grad / N)
            prev_back(dscores)

        return Tensor(loss_value, _back)
