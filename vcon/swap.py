"""stochastic_swap arm: for every VCON unit (one VCONBlock = one linear layer, as in the VCON runs) and every optimisation step t,
z ~ Bernoulli(alpha_t), alpha_t = min(t/Q, 1). z = 0 -> only the frozen original branch (block_a), z = 1 -> only the trainable
compressed branch (block_b). One draw per unit per step, shared by the whole batch and by all accumulated micro-batches. Dedicated
(CPU) generator derived from the run seed: data order and augmentation are untouched.

Implementation: VCONBlock.forward runs only block_a if beta >= 1 and only block_b if beta <= 0, so it is enough to set the per-block
beta to 1 (z = 0) or 0 (z = 1). An unselected block_b is not in the graph: grad = None and AdamW does not update it."""
import torch
from transformersurgeon.blocks import VCONBlock

SWAP_SEED_OFFSET = 0x5A4B  # dedicated generator: run seed + fixed offset


class SwapController:
    def __init__(self, model, Q, seed):
        self.names, self.blocks = zip(*[(n, m) for n, m in model.named_modules() if isinstance(m, VCONBlock)])
        self.Q = Q
        self.gen = torch.Generator(device="cpu").manual_seed(int(seed) + SWAP_SEED_OFFSET)
        self.z = None
        self.history = []  # (step, alpha, n_z1, n_units) for every step

    def alpha(self, step):
        return min(step / self.Q, 1.0) if self.Q > 0 else 1.0

    def draw(self, step):
        """Draw z for the step and set the branches. From Q on every unit uses the compressed branch (no draw)."""
        a = self.alpha(step)
        if a >= 1.0:
            z = torch.ones(len(self.blocks), dtype=torch.bool)
        else:
            z = torch.rand(len(self.blocks), generator=self.gen) < a
        self.set_z(z)
        self.history.append((step, a, int(z.sum()), len(self.blocks)))
        return z

    def set_z(self, z):
        self.z = z
        for b, zi in zip(self.blocks, z.tolist()):
            b.set_beta(0.0 if zi else 1.0)

    def all_compressed(self):
        self.set_z(torch.ones(len(self.blocks), dtype=torch.bool))

    def all_original(self):
        self.set_z(torch.zeros(len(self.blocks), dtype=torch.bool))


def vitbert_step_flops_swap(fm, names, z):
    """FLOPs per sample of a swap step, same convention as cost.FlopsModel.step_flops_per_sample: frozen original branch 2x
    (fwd + input gradient), compressed branch 3x at effective dimensions, branches not executed are not counted. Layers outside VCON
    and attention: full dimensions if some unit uses the dense branch (as while blending), effective if all use the compressed branch;
    for the attention the dimension is that of the q of the branch executed in that layer."""
    zmap = dict(zip(names, z.tolist()))
    any_dense = not all(zmap.values())
    total = 0.0
    vset = set(names)
    for n, d in fm.dims.items():
        parent = n.rsplit(".", 1)[0] if n.endswith((".block_a", ".block_b")) else None
        if parent in vset or any(n.startswith(p + ".") for p in vset):
            continue
        total += 3 * fm._lin(n, eff=not any_dense)
    for p in names:
        if zmap[p]:
            total += 3 * sum(fm._lin(n, True) for n in fm.dims if n == p + ".block_b" or n.startswith(p + ".block_b."))
        else:
            total += (2 if fm.theta_frozen else 3) * sum(fm._lin(n, False) for n in fm.dims if n == p + ".block_a" or n.startswith(p + ".block_a."))
    from .cost import Q_NAMES
    for n, d in fm.dims.items():
        if n.endswith(tuple(q + ".block_b" for q in Q_NAMES)):
            p = n[: -len(".block_b")]
            dq = d["eo"] if zmap[p] else fm.dims[n[:-1] + "a"]["o"]
            total += 3 * 4 * fm.tokens * fm.tokens * dq
    return total
