#!/bin/bash
#SBATCH --job-name=ai440-episodes
#SBATCH --output=Project3/ai440-episodes-%j.out
#SBATCH --error=Project3/ai440-episodes-%j.err
#SBATCH --time=7-00:00:00
#SBATCH --mem=16G
#SBATCH --cpus-per-task=1

set -euo pipefail

repo_root="${SLURM_SUBMIT_DIR:-$(cd -- "$(dirname -- "$0")/.." && pwd)}"
cd "$repo_root"

# Give each array task an independent scenario seed and unique output filenames.
seed=$(( ${SEED:-440} + ${SLURM_ARRAY_TASK_ID:-0} ))

# Keep NumPy's native thread pools within the Slurm CPU allocation.
export OPENBLAS_NUM_THREADS="${SLURM_CPUS_PER_TASK:-1}"
export MKL_NUM_THREADS="${SLURM_CPUS_PER_TASK:-1}"
export OMP_NUM_THREADS="${SLURM_CPUS_PER_TASK:-1}"

python3 -u -m Project3.generate_episodes \
  --grid-size "${GRID_SIZE:-50}" \
  --trials "${TRIALS:-100}" \
  --seed "$seed" \
  --output-dir "${RESULT_DIR:-$repo_root/Project3/episodes}" \
  "$@"
