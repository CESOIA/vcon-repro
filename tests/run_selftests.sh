#!/bin/bash
# Checks of the stochastic_swap and output_mix arms on the three models (GPU, a few minutes). Run from the repository root.
#   stochastic_swap: z = 0 -> dense, z = 1 -> compressed (max |diff| = 0), fraction of z = 1 vs alpha, original branch never run after Q,
#                    grad None on unselected units;   output_mix: alpha = 0 -> dense, 1 -> compressed, exact mixture, gradient only on
#                    the compressed network. Exit code != 0 if a check fails (tests/check_selftest.py checks the Qwen output).
set -eo pipefail
for c in configs/closure/e1_stochastic_swap/vit_s16/e1_vit_lrdp85_const_swap_s0.yaml configs/closure/e1_stochastic_swap/bert_base/e1_bert_flap90p_swap_s0.yaml \
         configs/closure/o1_output_mix/vit_s16/o1_vit_lrdp85_const_omix_s0.yaml configs/closure/o1_output_mix/bert_base/o1_bert_flap90p_omix_s0.yaml; do
  python scripts/train.py --config $c --selftest
done
for c in configs/closure/e1_stochastic_swap/qwen2.5-0.5b/x3_e1_qwen_flap70_swap_s0.yaml configs/closure/o1_output_mix/qwen2.5-0.5b/x3_o1_qwen_flap70_omix_s0.yaml; do
  PYTORCH_ALLOC_CONF=expandable_segments:True python scripts/train_lm.py --config $c --selftest 2>&1 | python tests/check_selftest.py
done
