# F187N diffuse-host dataset

The v4 recipe adds a smooth extended stellar disk to the existing bulge, gas,
and nuclear light. Some disk light lies in front of the foreground screen.
The screen's patch optical depth is limited to 0.08–0.30 at Pa alpha. The disk
amplitude, scale, foreground fraction, and projected host orientation vary
across realizations. Moderate gas texture and compact emission remain. The
disk is a modeled source of light rather than a constant floor in the image.
These ranges define a controlled pilot with diffuse host light, not a measured
population prior.

The F187N bandpass, reference grid, CLOUDY spectral inputs, and nominal
projected geometric label retain their earlier definitions. As before, each
full image has a matched version made by removing only the saved cone light,
with the host, nuclear light, empirical baseline, and noise held fixed. The
analytic smooth-cone and cone-only controls also remain in the dataset.

## Split and checks

The preset `configs/cloudy/f187n_dataset_diffuse_host_v4.json` plans 1,250
distinct realizations. It reserves 125 for validation and 125 for test,
leaving 1,000 training pairs (2,000 input images). The three splits use
disjoint realization seeds, and all variants of one realization stay together.
The test split should remain fixed when comparing training set sizes.

The component archive preserves the original linear maps, noise, validity,
and the geometric mask. For the full and cone-removed images, the manifest
also reports the 10th percentile of non-cone signal divided by the local
per-pixel noise and the fraction of pixels below that noise level, in the
reference-valid 0.7–3.3 arcsecond annulus. The component calculation excludes
the empirical baseline and noise and requires positive non-cone light in
that annulus. This check describes galaxy coverage, not cone detectability.

The renderer caches bandpass response tables and integrates the continuum
once per model spectrum and optical depth. The fast template search uses the
same distance weights and falls back to the original search for near ties.
The older v3 generation config retains its previous emission prescription.

## Generation and recovery

The local run lives under `results/cloudy/f187n_diffuse_host_1000pairs_v4/`.
It contains frozen source and scientific inputs, logs, and the generated
dataset. From the repository root, verify or resume its generation as follows:

```bash
repo=$PWD
run=$repo/results/cloudy/f187n_diffuse_host_1000pairs_v4
"$repo/venv/bin/python" scripts/maintenance/launch_f187n_pipeline.py --verify-snapshot "$run"
cd "$run/code"
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 MPLBACKEND=Agg
"$repo/venv/bin/python" scripts/cloudy/prepare_f187n_dataset.py render \
  --dataset "$run/dataset" --all --workers 4
"$repo/venv/bin/python" scripts/cloudy/prepare_f187n_dataset.py finalize --dataset "$run/dataset"
"$repo/venv/bin/python" scripts/cloudy/prepare_f187n_dataset.py validate --dataset "$run/dataset"
```

Resume only after the current generation process has exited. Completed
groups are verified before being skipped. Each render attempt has its own
configuration, log, and directory. Generation alone does not fit a model
or establish performance on observed galaxies.

## Paired training run on ARC

Push the v4 source and configs to the repository's `main` branch, then run
the following on ARC from the login node:

```bash
cd ~/projects/IonizationCone-Automation &&
git checkout main &&
git pull --ff-only origin main &&
python3 scripts/maintenance/launch_f187n_geometry_comparison.py \
  --source-run /work/ppi246/agn/experiments/f187n_full_v3_retry_v1 \
  --run-root /work/ppi246/agn/experiments/f187n_geometry_diffuse_host_v4 \
  --protocol-config configs/cloudy/f187n_geometry_diffuse_host_comparison_v4.json
```

The CPU job regenerates the v4 recipe and planned split on ARC using four
worker processes. The dependent GPU job fits the same pixel and joint geometry
architectures as the previous comparison and writes the review export. Use
the job IDs printed by the launcher with `squeue -j GENERATION_ID,TRAINING_ID`.
