#!/bin/bash
# train_o3.sh -- the fm_o3 model: FM2's recipe (train_fm2.sh) on the uma_o3 backbone with pseudo (mirror-odd) channels,
# fine-tuned from FM2. FM2's weights go into the ordinary channels; its W2 is dropped (PSEUDO_START zero, the default)
# or routed through the hidden pseudo channels (conv_layer_separation); the pseudo channels start at zero, so the start
# is FM2 without W2 (or FM2 with conv-layer separation) and every pseudo weight trains from the first steps.
#
# usage:  OUT=<output dir> MATERIALSSADDLES_ROOT=<v2 data> [PSEUDO_CHANNELS=64] [PSEUDO_HIDDEN_CHANNELS=64] \
#         [PSEUDO_START=zero] [PSEUDO_NUM_EXPERTS=K] [INIT=<release dir>] [RESUME_FROM=...] [MAX_STEPS=N] \
#         [EXTRA_ARGS="..."] bash examples/FM2/train_o3.sh
# Everything else (GPUs, batch, schedule, resuming) as train_fm2.sh, which this runs with MODEL=fm_o3.
exec env MODEL=fm_o3 bash "$(dirname "${BASH_SOURCE[0]}")/train_fm2.sh"
