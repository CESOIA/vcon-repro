#!/usr/bin/env python
"""Download and cache the datasets in $VCON_DATA (default: ./data):
  cifar100.pt (uoft-cs/cifar100), qnli_128.pt (GLUE QNLI, BERT tokenizer, max 128 tokens),
  wiki_train_qwen.pt (WikiText-2 train, Qwen2.5 tokenizer), c4_train_qwen.pt (first 60M tokens of C4 train shard 0, calibration), c4_val_qwen.pt (256 x 2048 C4 validation tokens).
WikiText-2 test is tokenised on the fly by the evaluation. Model weights are downloaded by transformers on first use."""
import os, sys
REPO = os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
sys.path.insert(0, REPO)
from vcon import data as D

root = os.environ.get("VCON_DATA", os.path.join(REPO, "data"))
D.load_cifar100(root); print("CIFAR-100 ok")
D.load_qnli(root); print("QNLI ok")
D.prepare_lm_data(root); print("WikiText-2 / C4 tokens ok")
