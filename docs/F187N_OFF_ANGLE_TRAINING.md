# F187N training with explicit off-angle supervision

The model learns the **nominal projected geometry** of a simulated ionization
cone. The full opening describes the angular span of each projected lobe, and
the radial cutoff describes how far the modeled geometry extends from the
nucleus on the sky. Ionized emission can be faint inside that geometry and can
also appear outside it. The extent of detectable emission is a different
quantity and would need its own surface-brightness or significance definition.

This pilot uses the single-channel, 256 × 256 F187N U-Net, its existing symmetric
projected bicone head, and the existing `circular_cone_envelope_v2` targets.
The axis is sky PA east of north modulo 180 degrees. The target is a projected
**full** opening and a circular radial cutoff. Multiply the radius fraction by
`128 × pixel_scale_arcsec` for the projected cutoff in arcseconds. The model
uses a shared radius and opening for both lobes.

## What changes in training

- The projected full-opening and radial-cutoff regression weights increase
  from 1 to 2. Axis, presence, segmentation and rendered-mask supervision keep
  their previous weights.
- Add a weight-0.25 background BCE term to the free pixel head on positive
  examples. It covers labeled background pixels outside **both** true lobes
  by more than 3 degrees from each angular boundary. The central three pixels
  in radius are excluded. The penalty is averaged over eligible pixels within
  each image and then across applicable images. This lets the ordinary pixel
  loss handle the immediate boundaries and keeps the extra weight independent
  of how many background pixels a particular opening leaves.
- Cone-free controls retain the ordinary segmentation and presence losses.
  Their axis, opening and extent are undefined.

The strengths are fixed starting values. The extra term discourages off-angle
bright structure, and the positive Dice and geometry terms reward recovering
the target. Check that gains in off-angle suppression do not come at the cost
of faint cone recall. The constraint itself always renders a symmetric bicone,
so an apparently plausible outline alone gives little evidence of recovery.

## Launch on ARC

To publish the change on a topic branch, stage the model, loss, trainer, tests
and two configs together:

```bash
git checkout -b f187n-off-angle-v2
git add configs/cloudy/{f187n_geometry_off_angle_comparison_v2,train_f187n_geometry_off_angle_v2}.json \
  scripts/cloudy/train_f187n_geometry.py \
  src/machine_learning/{losses,models}/cone_geometry.py \
  tests/test_f187n_geometry_head.py docs/F187N_OFF_ANGLE_TRAINING.md
git commit -m "Supervise F187N projected extent and off-angle leakage"
git push -u origin f187n-off-angle-v2
```

On ARC, check out the pushed branch and use a fresh run directory.
The launcher freezes the source and configuration, generates a new grouped
population, then starts the two GPU fits once the dataset validates. It reuses
the earlier frozen scientific inputs and environment.

```bash
cd ~/projects/IonizationCone-Automation
git fetch origin
git checkout f187n-off-angle-v2
git pull --ff-only
python3 scripts/maintenance/launch_f187n_geometry_comparison.py \
  --source-run /work/ppi246/agn/experiments/f187n_full_v3_retry_v1 \
  --run-root /work/ppi246/agn/experiments/f187n_geometry_off_angle_v2 \
  --protocol-config configs/cloudy/f187n_geometry_off_angle_comparison_v2.json
```

Append `--dry-run` to prepare without submitting. The prepared snapshot can
then be submitted with the same source and run paths plus
`--submit-prepared`, omitting the protocol option. The default is 64
realization groups and a 150-epoch cap with validation early stopping.
The new sweep uses 71000-series realization seeds and separate parameter and
split seeds. The pixel-only comparator trains on the same cases. Use the
original joint config, `train_f187n_geometry_v1.json`, on the same dataset
and seed for a matched comparison of the revised objective against the old
joint objective.

## What to read after training

`training/geometry/test_report.json` reports projected angle and radius errors
on detected positives, along with the number of such detections. Its
`positive_angular_diagnostics` section reports off-angle false positives,
in-cone recall and faint in-cone recall in the common valid 0.7–3.3 arcsecond
annulus. Faint here means at or below the per-image median inside the labeled
cone in that annulus. Read these alongside boundary F1, IoU and the paired
cone-free false-positive area. Error reductions with fewer detections or poorer
faint recall should not be read as improved recovery.

This is a controlled pilot using synthetic F187N labels. The optical HST
[O III] checkpoint and JWST/MIRI ratios require separate transfer evaluation.
