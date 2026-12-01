#!/bin/bash
# train_conv_separation.sh -- the fm_conv_separation model: FM2's recipe (train_fm2.sh) with conv-layer separation
# (train.py --conv-layer-separation), fine-tuned from FM2. Every backbone weight is kept and no parameter is added;
# each block's two SO(2) convolutions are combined so that every edge message keeps only its mirror-commuting part,
# which makes the model mirror-equivariant by construction.
#
# usage:  OUT=<output dir> MATERIALSSADDLES_ROOT=<v2 data> [INIT=<release dir>] [RESUME_FROM=...] [MAX_STEPS=N] \
#         [EXTRA_ARGS="..."] bash examples/FM2/train_conv_separation.sh
# Everything else (GPUs, batch, schedule, resuming) as train_fm2.sh, which this runs with MODEL=fm_conv_separation.
exec env MODEL=fm_conv_separation bash "$(dirname "${BASH_SOURCE[0]}")/train_fm2.sh"
