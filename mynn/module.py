import numpy as np


_GRAD_ENABLED = True


class no_grad:
    def __enter__(self):
        global _GRAD_ENABLED
        self._prev = _GRAD_ENABLED
        _GRAD_ENABLED = False
        return self

    def __exit__(self, exc_type, exc_val, exc_tb):
        global _GRAD_ENABLED
        _GRAD_ENABLED = self._prev
        return False


def is_grad_enabled():
    return _GRAD_ENABLED


class Parameter:
    def __init__(self, data):
        self.data = np.asarray(data, dtype=np.float32)
        self.grad = np.zeros_like(self.data)

    @property
    def shape(self):
        return self.data.shape

    def zero_grad(self):
        self.grad.fill(0)

    def __repr__(self):
        return f"Parameter(shape={self.shape})"


class Tensor:
    def __init__(self, data, _backward=None):
        self.data = np.asarray(data)
        self._backward = _backward

    @property
    def shape(self):
        return self.data.shape

    def backward(self, grad=None):
        if grad is None:
            grad = np.ones_like(self.data)
        if self._backward is not None:
            self._backward(grad)

    def mean(self):
        size = self.data.size
        prev = self._backward
        if _GRAD_ENABLED and prev is not None:
            shape = self.data.shape
            dtype = self.data.dtype

            def _back(g):
                full = np.full(shape, g / size, dtype=dtype)
                prev(full)
            return Tensor(np.mean(self.data), _back)
        return Tensor(np.mean(self.data))

    def sum(self):
        prev = self._backward
        if _GRAD_ENABLED and prev is not None:
            shape = self.data.shape
            dtype = self.data.dtype

            def _back(g):
                full = np.full(shape, g, dtype=dtype)
                prev(full)
            return Tensor(np.sum(self.data), _back)
        return Tensor(np.sum(self.data))

    def item(self):
        return float(self.data)

    def __float__(self):
        return float(self.data)

    def __repr__(self):
        return f"Tensor({self.data!r})"


class Module:
    def __init__(self):
        object.__setattr__(self, "_parameters", {})
        object.__setattr__(self, "_modules", {})
        object.__setattr__(self, "training", True)

    def __setattr__(self, name, value):
        if isinstance(value, Parameter):
            self.__dict__.setdefault("_parameters", {})[name] = value
        elif isinstance(value, Module):
            self.__dict__.setdefault("_modules", {})[name] = value
        object.__setattr__(self, name, value)

    def forward(self, x):
        raise NotImplementedError

    def backward(self, dout):
        raise NotImplementedError

    def __call__(self, x):
        if isinstance(x, Tensor):
            x_data = x.data
            prev_back = x._backward
        else:
            x_data = x
            prev_back = None

        out_data = self.forward(x_data)

        if not _GRAD_ENABLED:
            return Tensor(out_data)

        def _back(grad):
            dinput = self.backward(grad)
            if prev_back is not None:
                prev_back(dinput)

        return Tensor(out_data, _back)

    def parameters(self):
        for p in self._parameters.values():
            yield p
        for m in self._modules.values():
            yield from m.parameters()

    def train(self):
        self.training = True
        for m in self._modules.values():
            m.train()
        return self

    def eval(self):
        self.training = False
        for m in self._modules.values():
            m.eval()
        return self

    def zero_grad(self):
        for p in self.parameters():
            p.zero_grad()


class Sequential(Module):
    def __init__(self, *layers):
        super().__init__()
        self.layers = list(layers)
        for i, layer in enumerate(layers):
            self._modules[str(i)] = layer

    def __call__(self, x):
        for layer in self.layers:
            x = layer(x)
        return x

    def forward(self, x):
        for layer in self.layers:
            if isinstance(layer, Module):
                x = layer.forward(x)
            else:
                x = layer.forward(x)
        return x

    def backward(self, dout):
        for layer in reversed(self.layers):
            dout = layer.backward(dout)
        return dout
