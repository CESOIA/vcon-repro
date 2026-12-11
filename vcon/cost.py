"""Analytic count of the training FLOPs. Only matmul/conv/attention; norms, softmax and activations are ignored."""
import torch
import torch.nn as nn
from transformersurgeon.blocks import VCONBlock


def _eff_dims(model, batch):
    """For every nn.Linear/Conv: (in, out, eff_in, eff_out, n_pos). eff_in = input channels that are not identically zero."""
    stats, hs = {}, []
    for n, m in model.named_modules():
        if isinstance(m, (nn.Linear, nn.Conv2d)) and getattr(m, "weight", None) is not None:
            def hook(mod, inp, out, n=n):
                x = inp[0].detach()
                if isinstance(mod, nn.Conv2d):
                    stats[n] = (mod.weight.shape[1] * mod.weight.shape[2] * mod.weight.shape[3], mod.weight.shape[0], None, out.shape[-1] * out.shape[-2])
                    return
                nz = (x.reshape(-1, x.shape[-1]).abs().amax(0) > 0).sum().item()
                fi = mod.in_features
                if getattr(mod, "linear_V", None) is not None:  # LRD: W [out, r]; the product with V [r, in] is counted on linear_V
                    fi = nz = mod.weight.shape[1]
                stats[n] = (fi, mod.out_features, nz, x.numel() // x.shape[-1] // x.shape[0])
            hs.append(m.register_forward_hook(hook))
    with torch.no_grad():
        model(**batch)
    for h in hs:
        h.remove()
    res = {}
    for n, m in model.named_modules():
        if n in stats:
            fi, fo, nz, pos = stats[n]
            w = m.weight.detach().reshape(m.weight.shape[0], -1)
            eo = (w.abs().amax(1) > 0).sum().item()
            res[n] = dict(i=fi, o=fo, ei=fi if nz is None else nz, eo=eo, pos=pos)
    for n in res:
        if n.endswith(".linear_V"):  # LinearCompressed flattens the input to rank 2: the positions are those of the parent layer
            res[n]["pos"] = res[n[:-len(".linear_V")]]["pos"]
    return res


Q_NAMES = ("attention.q_proj", "attention.self.query")


class FlopsModel:
    """Built on the model in its final compressed state (beta = 0 for VCON); returns FLOPs per sample per step."""

    def __init__(self, model, sample_batch, tokens, theta_frozen=True, set_beta=None):
        """set_beta(b): sets beta on all VCON blocks (None if there are none). Effective dimensions measured at beta = 0
        (block_b, rest of the compressed model); block_a (dense) measured at beta = 1."""
        self.theta_frozen = theta_frozen
        self.tokens = tokens  # sequence length for the attention (197 ViT, 128 BERT)
        if set_beta:
            set_beta(1.0)
            dims_a = _eff_dims(model, sample_batch)
            set_beta(0.0)
            self.dims = {**dims_a, **_eff_dims(model, sample_batch)}
            set_beta(1.0)
        else:
            self.dims = _eff_dims(model, sample_batch)
        self.vcon = {n for n, m in model.named_modules() if isinstance(m, VCONBlock)}

    def _lin(self, n, eff):
        d = self.dims[n]
        if eff:
            return 2 * d["pos"] * d["ei"] * d["eo"]
        return 2 * d["pos"] * d["i"] * d["o"]

    def step_flops_per_sample(self, beta=None):
        """beta=None: run without VCON (compressed model, everything trainable). Frozen dense branch: 2x (fwd + input grad); trainable: 3x."""
        total, vcon_mode = 0.0, beta is not None
        mixing = vcon_mode and beta > 0
        for n, d in self.dims.items():
            parent = n.rsplit(".", 1)[0] if n.endswith((".block_a", ".block_b")) else None
            if parent in self.vcon or any(n.startswith(p + ".") for p in self.vcon):
                continue  # handled below
            total += 3 * self._lin(n, eff=not mixing)
        for p in self.vcon:
            # block_a / block_b may be a linear layer (possibly with linear_V) or a whole module (attention/MLP)
            fa = sum(self._lin(n, False) for n in self.dims if n == p + ".block_a" or n.startswith(p + ".block_a."))
            fb = sum(self._lin(n, True) for n in self.dims if n == p + ".block_b" or n.startswith(p + ".block_b."))
            if beta >= 1:
                total += (2 if self.theta_frozen else 3) * fa
            elif beta <= 0:
                total += 3 * fb
            else:
                total += (2 if self.theta_frozen else 3) * fa + 3 * fb
        # attention: QK^T and AV, fwd+bwd = 3x; dimension from q_proj (dense while blending, effective otherwise)
        for n, d in self.dims.items():
            if n.endswith(Q_NAMES):
                dq = d["o"] if mixing else d["eo"]
            elif n.endswith(tuple(q + ".block_b" for q in Q_NAMES)):
                dq = self.dims[n[:-1] + "a"]["o"] if mixing else d["eo"]
            elif n.endswith(".block_a.q_proj"):  # block-level VCON: each branch computes its own attention
                if not mixing:
                    continue
                dq = d["o"]
            elif n.endswith(".block_b.q_proj"):
                if beta is not None and beta >= 1:
                    continue
                dq = d["o"] if mixing else d["eo"]
            else:
                continue
            total += 3 * 4 * self.tokens * self.tokens * dq
        return total
