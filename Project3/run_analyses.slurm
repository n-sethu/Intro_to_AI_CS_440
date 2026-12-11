#!/bin/bash
#SBATCH --job-name=ai440-analysis
#SBATCH --array=0-3
#SBATCH --output=Project3/ai440-analysis-%A_%a.out
#SBATCH --error=Project3/ai440-analysis-%A_%a.err
#SBATCH --time=2-00:00:00
#SBATCH --mem=64G

set -euo pipefail

repo_root="${SLURM_SUBMIT_DIR:-$(cd -- "$(dirname -- "$0")/.." && pwd)}"
cd "$repo_root"

# Keep NumPy at one thread per process. The extension starts its own workers.
export OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 OMP_NUM_THREADS=1

EPISODES="${EPISODES:-Project3/episodes-8000}"
RESULTS="${RESULTS:-Project3/results}"
mkdir -p "$RESULTS"

# Each array task writes its own output, so these can run in any order.
case "${SLURM_ARRAY_TASK_ID:?Submit with sbatch or set SLURM_ARRAY_TASK_ID to 0, 1, 2, or 3}" in
  0)
    python3 -u -m Project3.compare_episodes \
      --episodes "$EPISODES" --out "$RESULTS/episode_level"
    ;;
  1)
    python3 -u -m Project3.classify_states \
      --episodes "$EPISODES" --out "$RESULTS/state_level" --per-episode 40
    ;;
  2)
    # Keep the full cluster summaries next to the other analysis results.
    mkdir -p "$RESULTS/clustering"
    python3 -u -m Project3.clustering --episodes "$EPISODES" \
      | tee "$RESULTS/clustering/clusters.txt"
    ;;
  3)
    # The full dataset has 250 scenarios per seed. Set TRIALS for other runs.
    case "${EPISODES%/}" in
      episodes-8000|*/episodes-8000) default_trials=250 ;;
      *) default_trials=100 ;;
    esac
    TRIALS="${TRIALS:-$default_trials}"

    # Keep training and the extension together so the model is ready to load.
    if [ -z "${MODEL:-}" ]; then
      python3 -u -m Project3.remaining_moves_model \
        --episodes "$EPISODES" --out "$RESULTS/ridge_model.npz"
      MODEL="builtin:$RESULTS/ridge_model.npz"
    fi

    # Pass the optional model argument as a single value, even if it has spaces.
    model_args=(--model "$MODEL")
    if [ -n "${MODEL_ARG:-}" ]; then
      model_args+=(--model-arg "$MODEL_ARG")
    fi

    # ilab rejects CPU requests. Set the worker count inside the job instead.
    python3 -u -m Project3.extension --episodes "$EPISODES" "${model_args[@]}" \
      --out "$RESULTS/extension" --trials "$TRIALS" \
      --max-episodes "${EXTENSION_MAX_EPISODES:-40}" --per-episode "${EXTENSION_STATES_PER_EPISODE:-30}" \
      --top-k "${EXTENSION_TOP_K:-10}" --controls "${EXTENSION_CONTROLS:-5}" \
      --reps "${EXTENSION_REPS:-100}" --jobs "${EXTENSION_WORKERS:-32}"
    ;;
  *)
    echo "Unknown analysis task: $SLURM_ARRAY_TASK_ID" >&2
    exit 1
    ;;
esac
