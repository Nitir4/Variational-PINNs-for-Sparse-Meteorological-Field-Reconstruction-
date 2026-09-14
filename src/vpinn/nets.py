"""Batched MLP: many independent tiny networks trained simultaneously.

Each (snapshot, realisation) pair is its own reconstruction problem -- same shape,
independent data -- so the natural batch dimension is the problem index, not the
sample index. One model per GPU call would leave a 4 GB card ~99% idle and spend
the wall clock on kernel launches; batching hundreds of models into `bmm` turns
15 sequential hours into minutes.

The trunk is shared across all methods (MLP, strong PINN, VPINN). Only the loss
differs. That is what makes the comparison a comparison.
"""
from __future__ import annotations
import numpy as np
import torch


def device():
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA unavailable -- refusing to fall back silently to CPU")
    return torch.device("cuda")


class BatchedMLP(torch.nn.Module):
    """B independent MLPs with identical architecture, evaluated as batched matmuls."""

    def __init__(self, B, d_in=2, d_out=3, width=64, depth=3, seed=0, dev=None):
        super().__init__()
        dev = dev or device()
        g = torch.Generator(device="cpu").manual_seed(seed)
        dims = [d_in] + [width] * depth + [d_out]
        self.W, self.b = torch.nn.ParameterList(), torch.nn.ParameterList()
        for i in range(len(dims) - 1):
            fan_in = dims[i]
            w = torch.randn(B, dims[i], dims[i + 1], generator=g) * (1.0 / np.sqrt(fan_in))
            self.W.append(torch.nn.Parameter(w.to(dev)))
            self.b.append(torch.nn.Parameter(torch.zeros(B, 1, dims[i + 1], device=dev)))
        self.depth = depth

    def forward(self, x):                       # x: (B, N, d_in)
        h = x
        for i in range(self.depth):
            h = torch.tanh(torch.baddbmm(self.b[i], h, self.W[i]))
        return torch.baddbmm(self.b[-1], h, self.W[-1])

    @property
    def n_params_each(self):
        return sum(int(np.prod(p.shape[1:])) for p in list(self.W) + list(self.b))


def fit(x_obs, y_obs, x_qry, steps=3000, lr=3e-3, weight_decay=0.0,
        width=64, depth=3, seed=0, extra_loss=None):
    """Fit B models to B independent observation sets; predict at x_qry.

    x_obs (B,N,2)  y_obs (B,N,3)  x_qry (B,M,2)  ->  (B,M,3) numpy

    `extra_loss(net, step) -> scalar` is where the physics residual attaches in
    Stages 4-6. Passing None gives the data-only joint MLP, which is the control
    every physics method is scored against.
    """
    dev = device()
    xo = torch.as_tensor(x_obs, dtype=torch.float32, device=dev)
    yo = torch.as_tensor(y_obs, dtype=torch.float32, device=dev)
    xq = torch.as_tensor(x_qry, dtype=torch.float32, device=dev)
    net = BatchedMLP(xo.shape[0], width=width, depth=depth, seed=seed, dev=dev)
    opt = torch.optim.Adam(net.parameters(), lr=lr, weight_decay=weight_decay)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=steps)

    for s in range(steps):
        opt.zero_grad(set_to_none=True)
        loss = ((net(xo) - yo) ** 2).mean()
        if extra_loss is not None:
            loss = loss + extra_loss(net, s)
        loss.backward()
        opt.step(); sched.step()

    with torch.no_grad():
        pred = net(xq).cpu().numpy()
    data_mse = float(((net(xo) - yo) ** 2).mean().detach().cpu())
    del net, opt
    torch.cuda.empty_cache()
    return pred, data_mse
