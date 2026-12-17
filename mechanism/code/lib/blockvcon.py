"""A11: VCON a granularità di blocco. Il blend β·A(x) + (1-β)·B(x) agisce sull'uscita dell'intero modulo
(attention o MLP) e non su ogni layer lineare. Nessuna modifica al framework: BlockBlend estende VCONBlock
(solo per gestire l'uscita (tensore, pesi) di ViTAttention) e BlockVCON espone la stessa interfaccia del manager."""
import copy
import torch.nn as nn
from transformersurgeon.blocks import VCONBlock


class BlockBlend(VCONBlock):
    def forward(self, *args, **kwargs):
        if self.beta is None or self.beta >= 1:
            return self.block_a(*args, **kwargs)
        if self.beta <= 0:
            return self.block_b(*args, **kwargs)
        ra, rb = self.block_a(*args, **kwargs), self.block_b(*args, **kwargs)
        if isinstance(ra, tuple):  # ViTAttention: (uscita, pesi di attenzione)
            return (self.beta * ra[0] + (1 - self.beta) * rb[0],) + tuple(ra[1:])
        return self.beta * ra + (1 - self.beta) * rb


class BlockVCON:
    """Stessa interfaccia usata da run.py/engine (init_vcon, apply, freeze_uncompressed_vcon, set_vcon_beta, cancel_vcon, reapply_masks).
    `model_c` è una copia del modello già configurata (manager `mgr_c`): i suoi moduli compressi diventano block_b."""
    UNITS = ("attention", "mlp")

    def __init__(self, model, model_c, mgr_c):
        self.model, self.model_c, self.mgr_c = model, model_c, mgr_c
        self.blocks = []

    def init_vcon(self, criteria=None):
        pass

    def apply(self, hard=False, criteria=None):
        self.mgr_c.apply(hard=hard, criteria=criteria)
        for layer, layer_c in zip(self.model.vit.layers, self.model_c.vit.layers):
            for u in self.UNITS:
                blk = BlockBlend(block_a=getattr(layer, u), block_b=getattr(layer_c, u))
                setattr(layer, u, blk)
                self.blocks.append((layer, u, blk))

    def freeze_uncompressed_vcon(self):
        for _, _, blk in self.blocks:
            for p in blk.block_a.parameters():
                p.requires_grad_(False)

    def set_vcon_beta(self, beta, criteria=None):
        for _, _, blk in self.blocks:
            blk.set_beta(beta)

    def cancel_vcon(self, keep_block_b=True, criteria=None):
        for layer, u, blk in self.blocks:
            setattr(layer, u, blk.block_b if keep_block_b else blk.block_a)
        self.blocks = []

    def reapply_masks(self):
        pass
