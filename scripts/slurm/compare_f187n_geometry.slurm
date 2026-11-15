#!/bin/bash
#SBATCH --job-name=f187n-geometry
#SBATCH --partition=gpu1a100
#SBATCH --gres=gpu:1
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --time=04:00:00
#SBATCH --output=slurm-f187n-geometry-%j.log
set -euo pipefail
: "${AGN_ENV_PREFIX:?Set the conda environment prefix}"
: "${AGN_SNAPSHOT_ROOT:?Set the frozen comparison directory}"
: "${AGN_DATASET:?Set the shared finalized dataset}"
module load anaconda3/2024.10-1
source "$(conda info --base)/etc/profile.d/conda.sh"
conda activate "$AGN_ENV_PREFIX"
export MPLBACKEND=Agg
python scripts/maintenance/launch_f187n_pipeline.py --verify-snapshot "$AGN_SNAPSHOT_ROOT"
python scripts/cloudy/prepare_f187n_dataset.py validate --dataset "$AGN_DATASET"
python scripts/maintenance/check_f187n_environment.py --require-cuda
python scripts/cloudy/train_f187n_pilot.py --dataset "$AGN_DATASET" \
  --config configs/cloudy/f187n_train_launch.json --output "$AGN_SNAPSHOT_ROOT/training/pixel_smoke" --device cuda --smoke-test
python scripts/cloudy/train_f187n_geometry.py --dataset "$AGN_DATASET" \
  --config configs/cloudy/f187n_geometry_train_launch.json --output "$AGN_SNAPSHOT_ROOT/training/geometry_smoke" --device cuda --smoke-test
python scripts/cloudy/train_f187n_pilot.py --dataset "$AGN_DATASET" \
  --config configs/cloudy/f187n_train_launch.json --output "$AGN_SNAPSHOT_ROOT/training/pixel" --device cuda
python scripts/cloudy/train_f187n_geometry.py --dataset "$AGN_DATASET" \
  --config configs/cloudy/f187n_geometry_train_launch.json --output "$AGN_SNAPSHOT_ROOT/training/geometry" --device cuda
python scripts/cloudy/compare_f187n_geometry.py --run-root "$AGN_SNAPSHOT_ROOT"
for model in pixel geometry; do
  python scripts/cloudy/summarize_f187n_population.py --dataset "$AGN_DATASET" \
    --training-report "$AGN_SNAPSHOT_ROOT/training/$model/test_report.json" \
    --output "$AGN_SNAPSHOT_ROOT/training/$model/complexity_diagnostics"
done
python scripts/maintenance/export_f187n_review.py --run-root "$AGN_SNAPSHOT_ROOT" \
  --output "$AGN_SNAPSHOT_ROOT/review.tar.gz" --include-selected-checkpoint
