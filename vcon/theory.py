"""Per-step logger: loss, gradient norm on phi and, for each VCON block, <dL/dout, f-g> = dL/dbeta (disabled in the paper runs: log_theory false)."""
import numpy as np
import torch
from transformersurgeon.blocks import VCONBlock


class TheoryLogger:
    def __init__(self, model, phi_params, max_steps):
        self.phi = list(phi_params)
        self.blocks = [(n, m) for n, m in model.named_modules() if isinstance(m, VCONBlock)]
        self.names = [n for n, _ in self.blocks]
        dev = next(model.parameters()).device
        self.loss = torch.zeros(max_steps, device=dev)
        self.gnorm = torch.zeros(max_steps, device=dev)
        self.dldb = torch.full((max_steps, len(self.blocks)), float("nan"), device=dev)
        self.beta = np.full(max_steps, np.nan)
        self.step = 0
        self._cur = {}
        self._pending = {}
        self.enabled = True
        for k, (n, m) in enumerate(self.blocks):
            m.register_forward_pre_hook(lambda mod, i, k=k: self._cur.pop(k, None) and None)  # no state left over from previous forwards
            m.block_a.register_forward_hook(lambda mod, i, o, k=k: self._store(k, "a", o))
            m.block_b.register_forward_hook(lambda mod, i, o, k=k: self._store(k, "b", o))
            m.register_forward_hook(lambda mod, i, o, k=k: self._on_out(k, o))

    def _store(self, k, which, o):
        # training only: in eval/no_grad it is not needed and would keep activations (large batches) for all blocks
        if self.enabled and torch.is_grad_enabled():
            self._cur.setdefault(k, {})[which] = o.detach()

    def _on_out(self, k, out):
        d = self._cur.get(k)
        if d and "a" in d and "b" in d and out.requires_grad:
            diff = d.pop("a") - d.pop("b")  # a single f-g tensor per block (not a and b separately)
            out.register_hook(lambda g, k=k, diff=diff: self._dot(k, g, diff))  # no retain_grad: the gradient is not kept in memory
        self._cur.pop(k, None)

    def _dot(self, k, g, diff):
        self._pending[k] = (g.float() * diff.float()).sum()

    def after_backward(self, loss, beta=None):
        t = self.step
        self.loss[t] = loss.detach().float()
        self.gnorm[t] = torch.sqrt(sum((p.grad.float() ** 2).sum() for p in self.phi if p.grad is not None))
        for k, v in self._pending.items():
            self.dldb[t, k] = v
        self._pending = {}
        self.beta[t] = np.nan if beta is None else beta
        self._cur = {}
        self.step += 1

    def save(self, path):
        t = self.step
        np.savez(path, loss=self.loss[:t].cpu().numpy(), grad_norm_phi=self.gnorm[:t].cpu().numpy(),
                 dL_dbeta=self.dldb[:t].cpu().numpy(), beta=self.beta[:t], block_names=np.array(self.names))
