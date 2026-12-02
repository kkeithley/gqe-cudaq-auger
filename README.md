# gqe-cudaq-auger

## Overview

The Generative Quantum Eigensolver (GQE) searches for a quantum circuit that
approximates the molecular ground state. This repository includes training
configurations for H2O (main text) and LiH (Supporting Information).
Originally developed by K. Nakaji. Modified for this study by Shunsuke Yamamoto.

## Contents

- [`train.py`](train.py) and [`gqe_cudaq/`](gqe_cudaq/): training entry point and implementation.
- [`configs/paper.yaml`](configs/paper.yaml): H2O training configuration (geometry, active space, and training settings).
- [`configs/paper_lih.yaml`](configs/paper_lih.yaml): LiH training configuration for the Supporting Information XAS calculation.
- [`requirements-paper.txt`](requirements-paper.txt) and [`environment/constraints-recorded.txt`](environment/constraints-recorded.txt): dependencies and version constraints.
- [`scripts/train_paper.sbatch`](scripts/train_paper.sbatch): Slurm job script.

## Installation

The paper configurations require Python 3.12 and an NVIDIA GPU with a
CUDA-compatible driver. From the repository root:

```bash
python3.12 -m venv .venv
.venv/bin/python -m pip install --upgrade pip
.venv/bin/python -m pip install \
  -c environment/constraints-recorded.txt -r requirements-paper.txt
```

## Running

Start each example from the repository root. Use a new run directory for each
fresh training run. Both examples run W&B offline and write training results
under `output/` in the run directory.

### Direct execution

Use this method on a machine with an available GPU where direct execution is
permitted. On a Slurm cluster, use the batch job below instead.

```bash
gqe_repo="$PWD"
run_dir="$gqe_repo/runs/h2o-local-001"
mkdir -p "$run_dir"
cd "$run_dir"
WANDB_MODE=offline "$gqe_repo/.venv/bin/python" \
  "$gqe_repo/train.py" --config-name paper "output=$run_dir/output"
```

Pass `--config-name paper_lih` for the LiH Supporting Information run.

### Slurm

Add your cluster's partition or account directives and adjust the GPU resource
request in [`scripts/train_paper.sbatch`](scripts/train_paper.sbatch) as needed.
The script checks the GPU setup before starting training.

```bash
gqe_repo="$PWD"
run_dir="$gqe_repo/runs/h2o-slurm-001"
mkdir -p "$run_dir/slurm_logs"
cd "$run_dir"
sbatch --export=ALL,GQE_REPO="$gqe_repo",GQE_OUTPUT="$run_dir/output" \
  "$gqe_repo/scripts/train_paper.sbatch"
```

Add `GQE_CONFIG=paper_lih` to `--export` (with a fresh `run_dir`) to train the
LiH circuit.

Slurm logs go to `slurm_logs/`. For either method, `output/models/last.ckpt`
contains the best circuit found and the inputs needed to replay it in
`qsceom-spectroscopy`. Set `reference_state.gqe_checkpoint_path` in the
spectroscopy YAML to that file. `output/replay_buffer.pkl` is used when
resuming training, not for spectroscopy.
