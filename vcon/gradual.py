"""Ablation 8: gradual Wanda with a fixed mask, a direct control of VCON with the same final mask.
The Wanda scores (|W| * sqrt(mean x^2), same formula and calibration as the framework) are computed once on the dense model:
they fix the per-neuron removal order and the final mask, identical to one-shot Wanda and VCON (verified bit for bit).
Training starts from the dense model; at step t every neuron keeps its highest-score weights, pruning the fraction
s(t) = ratio * (1 - beta_t), with beta_t the VCON blend schedule (same Q): from Q on s = ratio, i.e. the final mask. Removed weights stay
at zero (weight_mask + the framework's reapply_masks); the EMA copies are masked too, otherwise the just-removed weights would decay
only slowly in evaluation.
Use: g = GradualMask(manager, criteria) before manager.apply; g.check() after apply (the model stays compressed: the pre-FT evaluation
is the one-shot one); g.start() at the start of training, before creating EMA and optimizer; g.set_ratio(s) every step before the forward;
g.mask_ema(params, ema) after the EMA update."""
import torch


class GradualMask:
    def __init__(self, manager, criteria):
        self.items = []
        for sc in manager.iter_filtered(criteria=criteria):
            pr = sc.compressors.get("unstructured_pruning")
            if pr is None or not pr._to_compress(): continue
            mod = sc.get_compression_module()
            self.items.append(dict(sc=sc, pr=pr, mod=mod, w0=mod.weight.detach().clone()))
        assert self.items, "GradualMask: no layer with unstructured pruning"
        self.ratio, self.k = None, None

    @torch.no_grad()
    def check(self):
        """After manager.apply: per-row score ranks and check that the final mask equals the framework one."""
        for it in self.items:
            pr, mod, w0 = it["pr"], it["mod"], it["w0"]
            assert pr.method == "wanda" and pr.granularity == "neuron", (pr.method, pr.granularity)
            self.ratio = pr.ratio if self.ratio is None else self.ratio
            assert abs(pr.ratio - self.ratio) < 1e-9, "GradualMask: different ratios across layers"
            ism = it["sc"].calibration_data["input_sq_mean"]
            S = torch.abs(w0).float() * torch.sqrt(ism.to(w0.device, torch.float32)).unsqueeze(0)
            n = S.size(1); assert n < 32768
            k = int(round(self.ratio * n))  # as in mask_generation (granularity "neuron")
            fin = mod._buffers["weight_mask"].bool()
            # removal order: first the weights pruned by one-shot Wanda, then the others, each group by increasing score.
            # It equals the score order except for exact ties at the boundary (the framework's topk and argsort break them differently):
            # this way the final mask is the one-shot one by construction.
            idx = S.argsort(dim=1, stable=True)
            idx = idx.gather(1, fin.gather(1, idx).to(torch.int8).argsort(dim=1, stable=True))
            rank = idx.argsort(dim=1).to(torch.int16)  # 0 = pruned first
            self.ties = getattr(self, "ties", 0) + int(((S.argsort(dim=1).argsort(dim=1) >= k) != fin).sum())
            assert bool(((rank >= k) == fin).all()), "GradualMask: number of pruned weights per row differs from one-shot Wanda"
            it.update(rank=rank, n=n)
        print(f"GradualMask: {len(self.items)} layers, ratio {self.ratio}, final mask = one-shot Wanda; boundary ties resolved as one-shot: {self.ties} elements", flush=True)

    @torch.no_grad()
    def start(self):
        """Dense model, mask all ones (s = 0)."""
        for it in self.items:
            it["mod"].weight.copy_(it.pop("w0"))
            it["mod"]._buffers["weight_mask"].fill_(True)
        self.k = 0.0

    @torch.no_grad()
    def set_ratio(self, s):
        """Prune the fraction s (0 <= s <= ratio) of every row, in the order fixed by the scores."""
        if s == self.k: return
        for it in self.items:
            m = it["rank"] >= int(round(s * it["n"]))
            it["mod"]._buffers["weight_mask"].copy_(m)
            it["mod"].weight.mul_(m.to(it["mod"].weight.dtype))
        self.k = s

    @torch.no_grad()
    def mask_ema(self, params, ema):
        if ema is None: return
        if not hasattr(self, "_ema_idx"):
            pos = {id(p): i for i, p in enumerate(params)}
            self._ema_idx = [pos[id(it["mod"].weight)] for it in self.items]
        for it, i in zip(self.items, self._ema_idx):
            ema[i].mul_(it["mod"]._buffers["weight_mask"].to(ema[i].dtype))

    def density(self):
        tot = sum(it["mod"]._buffers["weight_mask"].numel() for it in self.items)
        return sum(int(it["mod"]._buffers["weight_mask"].sum()) for it in self.items) / tot
