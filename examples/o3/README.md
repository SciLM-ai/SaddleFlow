# Mirror-equivariant models: a full fine-tune of UMA-M under FM2's conditions

Three backbones that make SaddleFlow equivariant under mirrors and inversion (stock UMA, and so FM1, is equivariant only
under rotations: its SO(2) convolutions' W2, the quarter-turn, breaks mirror symmetry). Each script trains one of them
from base UMA-M-1.1, every block trained, as [FM1](../FM1) started, under [FM2](../FM2)'s training conditions: noise on a
chosen set of atoms (mover-set starts), a per-atom flag that marks them (`--inject-flag`) and the rigid drift removed in
bulk systems (`--align-com`); every other setting is FM2's (and FM1's). Each start applies to the backbone; the
time-FiLM, the flag layers and the velocity head start fresh.

| script | model | parameters | start |
|---|---|---|---|
| `train_conv_layer_separation.sh` | conv-layer separation: every edge message keeps only its mirror-commuting part | 1.4 B (UMA-M's) | UMA-M with separation |
| `train_uma_o3_w2_routed.sh` | linear-only uma_o3: 32 per-atom pseudo (mirror-odd) channels, 128 hidden pseudo channels | about 1.9 B | `w2_routed`: UMA-M's W2 goes through the hidden pseudo channels, so the start is UMA-M with separation; the per-atom pseudo channels start at zero |
| `train_uma_o3_symmetrised.sh` | full uma_o3: the above plus the parity nonlinearities and the parity head | about 2.0 B | `symmetrised`: the mirror-averaged UMA-M backbone, truncated to 32 pseudo channels |

Each is a Slurm batch script (64 nodes, one GPU each, 48 h per allocation; FM2's stock model took about 63 h on 64
GH200s, so expect two or more allocations). Submit it from the repository root, with your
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
- Export a checkpoint with `examples/MaterialsSaddles/export_pretrained.py --ckpt <OUT>/checkpoint_final --out <release>`
  (EMA weights, the training σ and the inference defaults go with it). Then `saddleflow propose <structure> -o <out.traj>
  --model <release> --n <draws>` proposes saddles (`--traj_bias` turns later draws away from earlier ones; `saddleflow
  search` also converges them with Sella), as does `SaddleFlow.from_pretrained(<release>).propose(..., traj_bias=...)`.
  Test-set evaluation (`examples/MaterialsSaddles/dump_throws_batched.py`, then Sella) draws once per case and has no
  trajectory bias.
- The uma_o3 layers compile a few small functions with `torch.compile` on GPUs; `SADDLEFLOW_FUSE_PARITY=0` runs them
  eagerly where Triton is unavailable.
