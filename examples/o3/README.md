# o3

This folder holds the Slurm scripts that train the three mirror-equivariant SaddleFlow backbones. Stock UMA, and with
it FM1 and FM2, is equivariant under rotations only, because the W2 (quarter-turn) part of its SO(2) convolutions breaks
mirror symmetry. Each script is a full fine-tune of base UMA-M-1.1 with every block trained, as in [FM1](../FM1), under
the training conditions of [FM2](../FM2): mover-set starts with noise on a chosen set of atoms, a per-atom flag input
for those atoms (`--inject-flag`), and removal of the rigid drift in bulk systems (`--align-com`). All other settings
are FM2's. Each start applies to the backbone only, and the time-FiLM, flag layers and velocity head start from their
initialisation.

```bash
sbatch -A <account> --export=ALL,OUT=<output dir>,MATERIALSSADDLES_ROOT=<v2 data> \
    examples/o3/train_uma_o3_symmetrised.sh    # run from the repository root
```

| Script | Contents |
|---|---|
| `train_conv_layer_separation.sh` | Conv-layer separation, which keeps only the mirror-commuting part of every edge message; UMA-M's architecture and weights (1.4 B parameters), starting from UMA-M with separation applied. |
| `train_uma_o3_w2_routed.sh` | Linear-only uma_o3 with 32 per-atom pseudo (mirror-odd) channels and 128 hidden pseudo channels (about 1.9 B parameters), starting from `w2_routed`: UMA-M's W2 is routed through the hidden pseudo channels and the per-atom pseudo channels are zero, so the start equals UMA-M with conv-layer separation. |
| `train_uma_o3_symmetrised.sh` | Full uma_o3, which adds the parity gate, the paired l = 0 activation and norm, and the parity head to the linear model (about 2.0 B parameters), starting from `symmetrised`: the mirror-averaged UMA-M backbone with its odd part truncated to 32 pseudo channels. |

Each script requests 64 nodes with one GPU each and 48 hours, as in FM1 and FM2, and takes only `OUT`,
`MATERIALSSADDLES_ROOT` and an optional `RESUME_FROM`. Any node count that divides the global batch of 512 gives the same
schedule (`sbatch -N <nodes>`). The uma_o3 models use more memory and time per step than FM2, and their checkpoints are
about 30 GB. `examples/MaterialsSaddles/check_starts.py --stock uma-m-1p1` checks the w2_routed and symmetrised starts
on UMA-M on a CPU.

## Resuming, exporting and sampling

FM2's stock model took about 63 hours on 64 GH200s, so a run needs at least two allocations. A run resumes from its
latest checkpoint with `RESUME_FROM`, on the same number of GPUs, since warmup and the cosine schedule are counted in
per-rank scheduler ticks. `examples/MaterialsSaddles/export_pretrained.py` writes a checkpoint's EMA weights, the
training noise width and the inference defaults to a release directory for `SaddleFlow.from_pretrained`. The
`saddleflow propose` command and `SaddleFlow.propose` sample saddle proposals from a release, and `--traj_bias` biases
later draws away from the flow paths of earlier draws of the same structure.

```bash
sbatch -A <account> --export=ALL,OUT=<output dir>,MATERIALSSADDLES_ROOT=<v2 data>,RESUME_FROM=<output dir>/checkpoint_step_NNNNNNNN \
    examples/o3/train_uma_o3_symmetrised.sh                                                  # resume
python examples/MaterialsSaddles/export_pretrained.py --ckpt <output dir>/checkpoint_final --out <release>   # export
saddleflow propose <structure> -o <proposals.traj> --model <release> --n <draws> --traj_bias          # sample
```

`saddleflow search` also converges the proposals with Sella. The test-set evaluation in
`examples/MaterialsSaddles/dump_throws_batched.py` draws once per case and has no trajectory bias. The uma_o3 layers
compile a few small functions with `torch.compile` on GPUs, and `SADDLEFLOW_FUSE_PARITY=0` runs them eagerly where
Triton is unavailable.
