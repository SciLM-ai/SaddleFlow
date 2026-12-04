# Mirror-equivariant models trained with FM1's recipe

Three backbones that make SaddleFlow equivariant under mirrors and inversion (stock UMA, and so FM1, is equivariant only
under rotations: its SO(2) convolutions' W2, the quarter-turn, breaks mirror symmetry). Each script trains one of them
from base UMA-M-1.1 with [FM1](../FM1)'s recipe, unchanged otherwise; each start applies to the backbone, and the
time-FiLM and velocity head start fresh, as in FM1.

| script | model | parameters | start |
|---|---|---|---|
| `train_conv_layer_separation.sh` | conv-layer separation: every edge message keeps only its mirror-commuting part | 1.4 B (UMA-M's) | UMA-M with separation |
| `train_uma_o3_w2_routed.sh` | linear-only uma_o3: 32 per-atom pseudo (mirror-odd) channels, 128 hidden pseudo channels | about 1.9 B | `w2_routed`: UMA-M's W2 goes through the hidden pseudo channels, so the start is UMA-M with separation; the per-atom pseudo channels start at zero |
| `train_uma_o3_symmetrised.sh` | full uma_o3: the above plus the parity nonlinearities and the parity head | about 2.0 B | `symmetrised`: the mirror-averaged UMA-M backbone, truncated to 32 pseudo channels |

Each is a Slurm batch script (64 nodes, one GPU each, 48 h, as FM1). Submit it from the repository root, with your
cluster's account and partition options:

```bash
sbatch -A <account> --export=ALL,OUT=<output dir>,MATERIALSSADDLES_ROOT=<v2 data> examples/o3/train_uma_o3_symmetrised.sh
# after the time limit, on the same number of GPUs:
sbatch -A <account> --export=ALL,OUT=<output dir>,MATERIALSSADDLES_ROOT=<v2 data>,RESUME_FROM=<output dir>/checkpoint_step_NNNNNNNN \
    examples/o3/train_uma_o3_symmetrised.sh
```

Another node count works if it divides the global batch of 512 (`sbatch -N <nodes>`); never resume on a different one.
The uma_o3 models take longer per step and more memory than FM1, and their checkpoints are about 30 GB.

- `examples/MaterialsSaddles/check_starts.py --stock uma-m-1p1` checks the starts on UMA-M on a CPU.
- Sample and score the trained models as the paper model: `examples/MaterialsSaddles/dump_throws_batched.py`, then Sella.
- The uma_o3 layers compile a few small functions with `torch.compile` on GPUs; `SADDLEFLOW_FUSE_PARITY=0` runs them
  eagerly where Triton is unavailable.
