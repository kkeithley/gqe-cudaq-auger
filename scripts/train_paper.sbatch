#!/usr/bin/env bash
#SBATCH --job-name=gqe-auger-paper
#SBATCH --partition=batch
#SBATCH --nodelist=gs01
#SBATCH --gres=gpu:h200:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=64G
#SBATCH --time=3-00:00:00
#SBATCH --output=slurm_logs/gqe-auger-%j.out
#SBATCH --error=slurm_logs/gqe-auger-%j.err

set -euo pipefail

# Submit from a calculation directory; set GQE_REPO to the repository root.
repo_dir="${GQE_REPO:-$SLURM_SUBMIT_DIR}"
python_bin="${GQE_PYTHON:-$repo_dir/.venv/bin/python}"
config_name="${GQE_CONFIG:-paper}"
run_output="${GQE_OUTPUT:-$SLURM_SUBMIT_DIR/output}"
cd "$SLURM_SUBMIT_DIR"

if [[ "$run_output" != /* ]]; then
  echo 'GQE_OUTPUT must be an absolute path.' >&2
  exit 1
fi
if [[ -e "$run_output" ]]; then
  echo "Refusing an existing output directory: $run_output" >&2
  exit 1
fi
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
export NUMEXPR_NUM_THREADS=1 WANDB_MODE=offline WANDB_SILENT=true
export PYTHONPATH="$repo_dir${PYTHONPATH:+:$PYTHONPATH}"

srun --mpi=none "$python_bin" "$repo_dir/scripts/gpu_preflight.py"
srun --mpi=none "$python_bin" -u "$repo_dir/train.py" --config-name "$config_name" "output=$run_output"
