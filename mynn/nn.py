import numpy as np
from numpy.lib.stride_tricks import sliding_window_view

from .module import Module, Parameter, Sequential, Tensor, no_grad


def kaiming(shape, fan_in):
    return np.random.randn(*shape).astype(np.float32) * np.sqrt(2.0 / fan_in)


def im2col(x, kernel_size, stride=1, padding=0):
    if padding:
        x = np.pad(
            x,
            ((0, 0), (0, 0), (padding, padding), (padding, padding)),
            mode="constant",
        )

    N, C, H, W = x.shape
    Kh, Kw = kernel_size
    Hout = (H - Kh) // stride + 1
    Wout = (W - Kw) // stride + 1

    col = np.zeros((N, C * Kh * Kw, Hout * Wout), dtype=x.dtype)
    for n in range(N):
        col_idx = 0
        for i in range(Hout):
            for j in range(Wout):
                patch = x[n, :, i * stride:i * stride + Kh, j * stride:j * stride + Kw]
                col[n, :, col_idx] = patch.flatten()
                col_idx += 1
    return col, Hout, Wout


def col2im(dX_col, input_shape, kernel_size, stride=1, pad=0):
    N, C_in, H, W = input_shape
    Kh, Kw = kernel_size
    Hout = (H - Kh + 2 * pad) // stride + 1
    Wout = (W - Kw + 2 * pad) // stride + 1

    dX = np.zeros((N, C_in, H + 2 * pad, W + 2 * pad), dtype=dX_col.dtype)
    for n in range(N):
        col_idx = 0
        for i in range(Hout):
            for j in range(Wout):
                patch_grad = dX_col[n, :, col_idx].reshape(C_in, Kh, Kw)
                dX[n, :, i * stride:i * stride + Kh, j * stride:j * stride + Kw] += patch_grad
                col_idx += 1
    if pad > 0:
        dX = dX[:, :, pad:-pad, pad:-pad]
    return dX


class Conv2D(Module):
    def __init__(self, in_channels, out_channels, kernel_size, stride=1, padding=0, bias=True):
        super().__init__()
        if isinstance(kernel_size, int):
            kernel_size = (kernel_size, kernel_size)
        self.in_channels = in_channels
        self.out_channels = out_channels
        self.kernel_size = kernel_size
        self.stride = stride
        self.padding = padding
        self.use_bias = bias
        fan_in = in_channels * kernel_size[0] * kernel_size[1]
        self.W = Parameter(
            kaiming((out_channels, in_channels, kernel_size[0], kernel_size[1]), fan_in)
        )
        if bias:
            self.b = Parameter(np.zeros(out_channels))
        else:
            self.b = None
        self.cache_col = None
        self.cache_shape = None

    def forward(self, x):
        self.cache_shape = x.shape
        col, Hout, Wout = im2col(x, self.kernel_size, self.stride, self.padding)
        self.cache_col = col
        self.cache_hout, self.cache_wout = Hout, Wout

        N = x.shape[0]
        W_flat = self.W.data.reshape(self.out_channels, -1)
        out = np.einsum("oc,ncm->nom", W_flat, col)
        if self.use_bias:
            out += self.b.data.reshape(1, self.out_channels, 1)
        return out.reshape(N, self.out_channels, Hout, Wout)

    def backward(self, dout):
        N = self.cache_shape[0]
        W_flat = self.W.data.reshape(self.out_channels, -1)

        dout_flat = dout.reshape(N, self.out_channels, -1)
        col = self.cache_col

        dW = sum(np.matmul(dout_flat[n], col[n].T) for n in range(N))
        self.W.grad[:] = dW.reshape(self.W.shape)

        if self.use_bias:
            self.b.grad[:] = np.sum(dout, axis=(0, 2, 3))

        dx_col = np.zeros(
            (
                N,
                self.in_channels * self.kernel_size[0] * self.kernel_size[1],
                self.cache_hout * self.cache_wout,
            ),
            dtype=dout.dtype,
        )
        for n in range(N):
            dx_col[n] = np.matmul(W_flat.T, dout_flat[n])

        return col2im(dx_col, self.cache_shape, self.kernel_size, self.stride, self.padding)


class Linear(Module):
    def __init__(self, in_features, out_features, bias=True):
        super().__init__()
        self.in_features = in_features
        self.out_features = out_features
        self.use_bias = bias
        self.W = Parameter(kaiming((in_features, out_features), in_features))
        if bias:
            self.b = Parameter(np.zeros(out_features))
        else:
            self.b = None
        self.cache_x = None

    def forward(self, x):
        self.cache_x = x
        out = np.matmul(x, self.W.data)
        if self.use_bias:
            out = out + self.b.data
        return out

    def backward(self, dout):
        x = self.cache_x
        self.W.grad[:] = np.matmul(x.T, dout)
        if self.use_bias:
            self.b.grad[:] = dout.sum(axis=0)
        return np.matmul(dout, self.W.data.T)


class ReLU(Module):
    def __init__(self):
        super().__init__()
        self.mask = None

    def forward(self, x):
        self.mask = x > 0
        return np.where(self.mask, x, 0)

    def backward(self, dout):
        return dout * self.mask


Relu = ReLU


class MaxPool2d(Module):
    def __init__(self, kernel_size, stride=None, padding=0):
        super().__init__()
        if isinstance(kernel_size, int):
            kernel_size = (kernel_size, kernel_size)
        self.kernel_size = kernel_size
        self.stride = stride if stride else kernel_size[0]
        self.padding = padding
        self.cache = None

    def forward(self, x):
        if self.padding > 0:
            x = np.pad(
                x,
                ((0, 0), (0, 0), (self.padding, self.padding), (self.padding, self.padding)),
                mode="constant",
            )

        N, C, H, W = x.shape
        K_h, K_w = self.kernel_size
        H_out = (H - K_h) // self.stride + 1
        W_out = (W - K_w) // self.stride + 1

        patches = sliding_window_view(x, (K_h, K_w), axis=(-2, -1))
        patches = patches[:, :, ::self.stride, ::self.stride, :, :]

        patches_flat = patches.reshape(N, C, H_out, W_out, K_h * K_w)
        max_indices = np.argmax(patches_flat, axis=-1)

        out = np.max(patches, axis=(-2, -1))

        self.cache = (x.shape, max_indices, K_h, K_w)
        return out

    def backward(self, dout):
        input_shape, max_indices, K_h, K_w = self.cache
        N, C, H_out, W_out = max_indices.shape

        dx = np.zeros(input_shape, dtype=dout.dtype)

        n_idx = np.arange(N)[:, None, None, None]
        c_idx = np.arange(C)[None, :, None, None]
        h_idx = np.arange(H_out)[None, None, :, None]
        w_idx = np.arange(W_out)[None, None, None, :]

        kh_offset = max_indices // K_w
        kw_offset = max_indices % K_w

        abs_h = h_idx * self.stride + kh_offset
        abs_w = w_idx * self.stride + kw_offset

        np.add.at(dx, (n_idx, c_idx, abs_h, abs_w), dout)

        if self.padding > 0:
            dx = dx[:, :, self.padding:-self.padding, self.padding:-self.padding]
        return dx


class Dropout(Module):
    def __init__(self, p=0.3):
        super().__init__()
        self.p = p
        self.mask = None

    def forward(self, x):
        if not self.training or self.p == 0:
            return x
        self.mask = (np.random.rand(*x.shape) > self.p).astype(x.dtype)
        return x * self.mask / (1 - self.p)

    def backward(self, dout):
        if not self.training or self.p == 0:
            return dout
        return dout * self.mask / (1 - self.p)


class Flatten(Module):
    def __init__(self):
        super().__init__()
        self.original_shape = None

    def forward(self, x):
        self.original_shape = x.shape
        return x.reshape(x.shape[0], -1)

    def backward(self, dout):
        return dout.reshape(self.original_shape)
