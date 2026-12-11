"""Datasets. CIFAR-100 and QNLI are held in (GPU) memory, with GPU augmentation for CIFAR-100 (crop + flip; mixup in the engine)
and upsampling to 224. WikiText-2 / C4 token files for Qwen2.5-0.5B."""
import os, urllib.request
import numpy as np
import torch
import torch.nn.functional as F

BASE = "https://huggingface.co/datasets/uoft-cs/cifar100/resolve/main/cifar100/{}-00000-of-00001.parquet"


def load_cifar100(root):
    """CIFAR-100 from the HF parquet files (uoft-cs/cifar100); cached as .pt in root."""
    cache = os.path.join(root, "cifar100.pt")
    if os.path.exists(cache):
        return torch.load(cache)
    import io, pyarrow.parquet as pq
    from PIL import Image
    os.makedirs(root, exist_ok=True)
    out = {}
    for split in ("train", "test"):
        f = os.path.join(root, f"{split}.parquet")
        if not os.path.exists(f):
            urllib.request.urlretrieve(BASE.format(split), f)
        t = pq.read_table(f).to_pydict()
        x = np.stack([np.asarray(Image.open(io.BytesIO(d["bytes"])).convert("RGB")) for d in t["img"]])
        out[split] = (torch.from_numpy(x).permute(0, 3, 1, 2).contiguous(), torch.tensor(t["fine_label"]))
    torch.save(out, cache)
    return out


def preprocess(x_u8, size=224):
    x = x_u8.float() / 255.0
    x = F.interpolate(x, size=(size, size), mode="bilinear", align_corners=False)
    return (x - 0.5) / 0.5


def augment(x_u8, gen):
    """Random crop (pad 4) + horizontal flip on a uint8 batch [B,3,32,32] (already on GPU)."""
    B = x_u8.shape[0]
    xp = F.pad(x_u8, (4, 4, 4, 4), mode="reflect" if False else "constant")
    i = torch.randint(0, 9, (B,), device=x_u8.device, generator=gen)
    j = torch.randint(0, 9, (B,), device=x_u8.device, generator=gen)
    ar = torch.arange(32, device=x_u8.device)
    rows = (i[:, None] + ar)[:, :, None].expand(B, 32, 32)
    cols = (j[:, None] + ar)[:, None, :].expand(B, 32, 32)
    flip = torch.rand(B, device=x_u8.device, generator=gen) < 0.5
    cols = torch.where(flip[:, None, None], (j[:, None] + 31 - ar)[:, None, :].expand(B, 32, 32), cols)
    bidx = torch.arange(B, device=x_u8.device)[:, None, None]
    return xp.permute(0, 2, 3, 1)[bidx, rows, cols].permute(0, 3, 1, 2).contiguous()


def load_qnli(root, model_name="google-bert/bert-base-uncased", max_len=128):
    """Tokenised QNLI (GLUE), all in memory. x: [N,3,L] long = (input_ids, attention_mask, token_type_ids).
    The GLUE test split has no labels: the GLUE validation split (5463 examples) is used as test set."""
    cache = os.path.join(root, f"qnli_{max_len}.pt")
    if os.path.exists(cache):
        return torch.load(cache)
    from datasets import load_dataset
    from transformers import AutoTokenizer
    tok = AutoTokenizer.from_pretrained(model_name)
    ds = load_dataset("nyu-mll/glue", "qnli")
    out = {}
    for split, key in (("train", "train"), ("test", "validation")):
        d = ds[key]
        e = tok(list(d["question"]), list(d["sentence"]), truncation=True, max_length=max_len, padding="max_length", return_tensors="pt")
        x = torch.stack([e["input_ids"], e["attention_mask"], e["token_type_ids"]], 1)
        out[split] = (x, torch.tensor(list(d["label"])))
    os.makedirs(root, exist_ok=True)
    torch.save(out, cache)
    return out


# ---- Qwen2.5-0.5B token files (the training scripts read <root>/wiki_train_qwen.pt, c4_train_qwen.pt and c4_val_qwen.pt) ----

def _c4_tokens(path, tok, max_tokens):
    """Documents of a C4 shard in file order, each followed by EOS, concatenated and cut at max_tokens (int32)."""
    import gzip, json
    out, n, buf = [], 0, []
    with gzip.open(path, "rt") as fh:
        for line in fh:
            buf.append(json.loads(line)["text"])
            if len(buf) == 2000:
                for ids in tok(buf, add_special_tokens=False)["input_ids"]:
                    out.append(torch.tensor(ids + [tok.eos_token_id], dtype=torch.int32)); n += len(ids) + 1
                buf = []
                if n >= max_tokens: break
    return torch.cat(out)[:max_tokens]


def prepare_lm_data(root, name="Qwen/Qwen2.5-0.5B"):
    """WikiText-2 train tokens (training stream + held-out validation tail); the first 60M tokens of C4 train shard 0 (calibration
    data of the calibrated compression methods: 256 random windows of 2048 tokens, seed 0); 256 x 2048 C4 validation tokens (C4
    perplexity reported at the end of each run). WikiText-2 test is tokenised on the fly by ppl.perplexity."""
    from huggingface_hub import hf_hub_download
    from transformers import AutoTokenizer
    from transformersurgeon.calibration.datasets import wikitext2_token_ids
    os.makedirs(root, exist_ok=True)
    tok = AutoTokenizer.from_pretrained(name)
    p = os.path.join(root, "wiki_train_qwen.pt")
    if not os.path.exists(p):
        torch.save(torch.as_tensor(wikitext2_token_ids(tok, "train")).flatten().to(torch.int32), p)
    for split, shard, n in (("train", "c4-train.00000-of-01024.json.gz", 60_000_000), ("val", "c4-validation.00000-of-00008.json.gz", 256 * 2048)):
        p = os.path.join(root, f"c4_{split}_qwen.pt")
        if not os.path.exists(p):
            f = hf_hub_download("allenai/c4", "en/" + shard, repo_type="dataset", local_dir=os.path.join(root, "c4"))
            torch.save(_c4_tokens(f, tok, n), p)
