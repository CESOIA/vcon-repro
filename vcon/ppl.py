"""Perplexity on WikiText-2 test (non-overlapping 2048-token windows, SVD-LLM / Wanda protocol)."""
import math, torch
from transformersurgeon.calibration.datasets import wikitext2_token_ids, token_windows_loader


@torch.no_grad()
def perplexity(model, tokenizer, seq_len=2048, split="test"):
    ids = wikitext2_token_ids(tokenizer, split)
    loader = token_windows_loader(ids, 10**9, seq_len, sequential=True, labels=True)
    dev = next(model.parameters()).device
    nll = n = 0
    for b in loader:
        x = b["input_ids"].to(dev)
        logits = model(input_ids=x).logits.float()
        loss = torch.nn.functional.cross_entropy(logits[0, :-1], x[0, 1:], reduction="sum")
        nll += loss.item(); n += x.shape[1] - 1
    return math.exp(nll / n)
