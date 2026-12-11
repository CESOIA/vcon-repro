"""output_mix arm: two separate networks, the frozen dense original network (orig) and the trainable compressed one (model).
y_t = (1 - alpha_t) * y_orig + alpha_t * y_comp(phi), alpha_t = min(t/Q, 1); the task loss is computed on y_t.
Only what is needed is executed: alpha = 0 -> orig only (no gradient, optimizer step skipped); alpha = 1 -> model only.
The caller opens torch.autocast; logits are mixed here in fp32."""
import torch


def omix_alpha(step, Q):
    return 1.0 if step >= Q else step / Q


def mix_logits(model, orig, kw, alpha):
    """Mixed logits (fp32). orig may be None only if alpha >= 1."""
    lg = None
    if alpha > 0:
        lg = model(**kw).logits.float()
    if alpha < 1:
        with torch.no_grad():
            tg = orig(**kw).logits.float()
        lg = tg if lg is None else (1.0 - alpha) * tg + alpha * lg
    return lg


class OrigHolder:
    """Holds the only reference to the original network, so that it can be freed from the GPU at t >= Q."""
    def __init__(self, m):
        self.m = m

    def release(self):
        if self.m is not None:
            self.m = None; torch.cuda.empty_cache()
