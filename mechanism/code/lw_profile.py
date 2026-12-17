"""Profilo dell'errore per layer (ViT), v2: oltre all'errore relativo (v1) registra misure assolute e di direzione, perche' l'errore relativo
satura vicino a 1 sia se lo stato nascosto collassa a ~0 sia se e' scorrelato dal denso.
Per ogni layer l = 1..L, rete corrente (acc_*: ingresso = uscita del layer precedente della rete corrente) e locale (local_*: ingresso = stato denso h_{l-1}^dense):
  acc_err / local_err          ||h - h_d||_F / ||h_d||_F                         (relativo, come v1)
  acc_abs_rms / local_abs_rms  ||h - h_d||_F / sqrt(n_elementi)                  (assoluto, RMS per elemento)
  rms_h, rms_hd                ||h||_F / sqrt(n),  ||h_d||_F / sqrt(n)           (scala della rete corrente e del denso)
  acc_cos / local_cos          coseno tra h e h_d sui vettori appiattiti
  acc_cos_tok                  coseno medio per token (immune ai canali con valori enormi)
  acc_err_tok                  errore relativo medio per token ||h_t - h_d,t|| / ||h_d,t||  (ogni token pesa uguale)
layer=0: logit (stesse misure sull'uscita), loss e accuratezza sul batch. Nessun consumo del generatore casuale (eval, no_grad)."""
import csv
import torch
import torch.nn.functional as F


class ErrProfile:
    def __init__(self, model, dense, kw, labels, layer_path="vit.layers"):
        self.model, self.kw, self.y = model, kw, labels
        self.layers = self._get(model, layer_path)
        dense.eval()
        with torch.no_grad(), torch.autocast("cuda", dtype=torch.bfloat16):
            o = dense(**kw, output_hidden_states=True)
        self.H = [h.float() for h in o.hidden_states]  # H[0] = embeddings, H[l] = uscita del layer l
        self.logit_d = o.logits.float()
        self.L = len(self.layers)
        assert len(self.H) == self.L + 1, (len(self.H), self.L)
        self.rows = []

    @staticmethod
    def _get(m, path):
        for p in path.split("."): m = getattr(m, p) if not p.isdigit() else m[int(p)]
        return m

    @staticmethod
    def _stats(h, hd, pre):
        n = hd.numel(); d = h - hd
        out = {f"{pre}_err": (d.norm() / hd.norm().clamp_min(1e-12)).item(), f"{pre}_abs_rms": (d.norm() / n ** 0.5).item(),
               f"{pre}_cos": F.cosine_similarity(h.flatten(), hd.flatten(), dim=0).item()}
        if h.dim() == 3:  # [B, tokens, dim]: misure per token
            out[f"{pre}_cos_tok"] = F.cosine_similarity(h, hd, dim=-1).mean().item()
            out[f"{pre}_err_tok"] = (d.norm(dim=-1) / hd.norm(dim=-1).clamp_min(1e-12)).mean().item()
        return out

    @torch.no_grad()
    def measure(self, step, beta):
        m = self.model; was = m.training; m.eval()
        with torch.autocast("cuda", dtype=torch.bfloat16):
            o = m(**self.kw, output_hidden_states=True)
            hs = [h.float() for h in o.hidden_states]
            lg = o.logits.float()
            loc = []
            for l in range(1, self.L + 1):
                out = self.layers[l - 1](self.H[l - 1])
                out = (out[0] if isinstance(out, (tuple, list)) else out).float()
                loc.append(out)
        b = "" if beta is None else round(float(beta), 6)
        for l in range(1, self.L + 1):
            r = dict(step=step, beta=b, layer=l, rms_h=(hs[l].norm() / hs[l].numel() ** 0.5).item(), rms_hd=(self.H[l].norm() / self.H[l].numel() ** 0.5).item())
            r.update(self._stats(hs[l], self.H[l], "acc")); r.update(self._stats(loc[l - 1], self.H[l], "local"))
            self.rows.append(r)
        r = dict(step=step, beta=b, layer=0, rms_h=(lg.norm() / lg.numel() ** 0.5).item(), rms_hd=(self.logit_d.norm() / lg.numel() ** 0.5).item(),
                 loss=F.cross_entropy(lg, self.y).item(), acc=(lg.argmax(-1) == self.y).float().mean().item() * 100)
        r.update(self._stats(lg, self.logit_d, "acc"))
        self.rows.append(r)
        m.train(was)

    KEYS = ["step", "beta", "layer", "acc_err", "local_err", "acc_abs_rms", "local_abs_rms", "rms_h", "rms_hd", "acc_cos", "local_cos",
            "acc_cos_tok", "local_cos_tok", "acc_err_tok", "local_err_tok", "loss", "acc"]

    def save(self, path):
        with open(path, "w", newline="") as f:
            w = csv.DictWriter(f, self.KEYS); w.writeheader()
            for r in self.rows: w.writerow({k: r.get(k, "") for k in self.KEYS})
