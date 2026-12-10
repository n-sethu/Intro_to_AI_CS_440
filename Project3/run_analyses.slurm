#!/bin/bash
#SBATCH --job-name=ai440-analysis
#SBATCH --output=Project3/ai440-analysis-%j.out
#SBATCH --error=Project3/ai440-analysis-%j.err
#SBATCH --time=2-00:00:00
#SBATCH --mem=64G
#SBATCH --cpus-per-task=32

# Runs the comparison and extension analyses on the generated episodes.
# Override with env vars, e.g.  MODEL=Project3.regression:load_model MODEL_ARG=Project3/results/model.pt sbatch ...
set -euo pipefail
repo_root="${SLURM_SUBMIT_DIR:-$(cd -- "$(dirname -- "$0")/.." && pwd)}"
cd "$repo_root"
export OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 OMP_NUM_THREADS=1

EPISODES="${EPISODES:-Project3/episodes}"
RESULTS="${RESULTS:-Project3/results}"
TRIALS="${TRIALS:-100}"   # must equal the --trials used by generate_episodes

python3 -u -m Project3.compare_episodes --episodes "$EPISODES" --out "$RESULTS/episode_level"
python3 -u -m Project3.classify_states --episodes "$EPISODES" --out "$RESULTS/state_level" --per-episode 40

if [ -z "${MODEL:-}" ]; then
  python3 -u -m Project3.remaining_moves_model --episodes "$EPISODES" --out "$RESULTS/ridge_model.npz"
  MODEL="builtin:$RESULTS/ridge_model.npz"
fi
python3 -u -m Project3.extension --episodes "$EPISODES" --model "$MODEL" ${MODEL_ARG:+--model-arg "$MODEL_ARG"} \
  --out "$RESULTS/extension" --trials "$TRIALS" --max-episodes 40 --per-episode 30 \
  --top-k 10 --controls 5 --reps 100 --jobs "${SLURM_CPUS_PER_TASK:-1}"
