#!/bin/bash
#SBATCH --job-name=mafia-persona
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --gres=gpu:2
#SBATCH --cpus-per-task=8
#SBATCH --mem=96G
#SBATCH --time=04:00:00
#SBATCH --signal=B:TERM@60
#SBATCH --output=logs/%x-%j.out

set -euo pipefail
cd "${SLURM_SUBMIT_DIR:?Submit this job from the repository root}"
MAFIA_VENV="${MAFIA_VENV:-$PWD/.venv}"
source "$MAFIA_VENV/bin/activate"
export PYTHONUNBUFFERED=1
exec python -m experiments.persona.cluster "$@"
