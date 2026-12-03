import math

import numpy as np
import torch
from torch import nn


def gen_ortho_matrix(dim, rng):
    q, r = np.linalg.qr(rng.normal(size=(dim, dim)))
    signs = np.sign(np.diag(r))
    signs[signs == 0] = 1
    return q * signs


def activation_fn(name):
    if name == "relu":
        return torch.relu
    if name == "softplus":
        return torch.nn.functional.softplus
    if name == "tanh":
        return torch.tanh
    if name == "power":
        return lambda x: torch.relu(x).square()
    if name == "retanh":
        return lambda x: torch.tanh(torch.relu(x))
    if name == "relu+":
        return lambda x: torch.relu(x + 1.0)
    raise ValueError(f"unknown activation {name!r}")


def activation_derivative(name, pre):
    if name == "relu":
        return (pre > 0).to(pre.dtype)
    if name == "softplus":
        return torch.sigmoid(pre)
    if name == "tanh":
        y = torch.tanh(pre)
        return 1.0 - y * y
    if name == "power":
        return 2.0 * torch.relu(pre) * (pre > 0).to(pre.dtype)
    if name == "retanh":
        relu_pre = torch.relu(pre)
        return (1.0 - torch.tanh(relu_pre).square()) * (pre > 0).to(pre.dtype)
    if name == "relu+":
        return (pre > -1.0).to(pre.dtype)
    raise ValueError(f"unknown activation {name!r}")


class LeakyRNN(nn.Module):
    def __init__(
        self,
        n_input,
        n_hidden,
        n_output,
        alpha,
        sigma_rec=0.05,
        activation="relu",
        w_rec_init="randortho",
        w_rec_coeff=0.8,
        seed=0,
    ):
        super().__init__()
        self.n_hidden = n_hidden
        self.alpha = float(alpha)
        self.sigma_rec = float(sigma_rec)
        self.activation_name = activation
        self.act = activation_fn(activation)

        rng = np.random.RandomState(seed)
        w_in = rng.randn(n_input, n_hidden) / math.sqrt(n_input)
        if w_rec_init == "diag":
            w_rec = w_rec_coeff * np.eye(n_hidden)
        elif w_rec_init == "randortho":
            w_rec = w_rec_coeff * gen_ortho_matrix(n_hidden, rng)
        elif w_rec_init == "randgauss":
            w_rec = w_rec_coeff * rng.randn(n_hidden, n_hidden) / math.sqrt(n_hidden)
        elif w_rec_init == "xavier":
            limit = math.sqrt(6.0 / (2.0 * n_hidden))
            w_rec = w_rec_coeff * rng.uniform(-limit, limit, size=(n_hidden, n_hidden))
        else:
            raise ValueError(f"unknown w_rec_init {w_rec_init!r}")

        self.w_in = nn.Parameter(torch.as_tensor(w_in, dtype=torch.float32))
        self.w_rec = nn.Parameter(torch.as_tensor(w_rec, dtype=torch.float32))
        self.b_rec = nn.Parameter(torch.zeros(n_hidden))
        self.w_out = nn.Parameter(torch.empty(n_hidden, n_output))
        self.b_out = nn.Parameter(torch.zeros(n_output))
        nn.init.xavier_uniform_(self.w_out)

    def forward(self, x, noise=True, return_hidden=False):
        """Run time-major inputs with shape (time, batch, input)."""
        h = x.new_zeros(x.shape[1], self.n_hidden)
        hs = []
        rec_noise_std = math.sqrt(2.0 / self.alpha) * self.sigma_rec
        for xt in x:
            pre = xt @ self.w_in + h @ self.w_rec + self.b_rec
            if noise and rec_noise_std > 0:
                pre = pre + torch.randn_like(pre) * rec_noise_std
            h = (1.0 - self.alpha) * h + self.alpha * self.act(pre)
            hs.append(h)
        h_seq = torch.stack(hs, dim=0)
        y = h_seq @ self.w_out + self.b_out
        if return_hidden:
            return y, h_seq
        return y


def popvec(y):
    loc = np.arctan2(y[:, 0], y[:, 1])
    return np.mod(loc, 2 * np.pi)


def get_perf(y_hat, y_loc):
    y_loc = y_loc[-1]
    y_hat = y_hat[-1]
    y_hat_fix = y_hat[..., 0]
    y_hat_loc = popvec(y_hat[..., 1:])
    fixating = y_hat_fix > 0.5
    dist = np.minimum(abs(y_loc - y_hat_loc), 2 * np.pi - abs(y_loc - y_hat_loc))
    corr_loc = dist < 0.1 * np.pi
    should_fix = y_loc < 0
    return should_fix * fixating + (1 - should_fix) * corr_loc * (1 - fixating)


def masked_lsq_loss(y_hat, y, c_mask):
    return torch.mean(((y - y_hat) * c_mask) ** 2)
