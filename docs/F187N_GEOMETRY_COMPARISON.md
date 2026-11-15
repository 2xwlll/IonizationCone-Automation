# Controlled F187N comparison: pixel masks and constrained bicone parameters

Implemented 2026-11-14. This is a controlled shared-generator pilot, not
independent real-galaxy validation. The nominal projected geometric target is
unchanged. The comparison adds a geometric output to the existing one-channel
256 x 256 U-Net and preserves a free pixel-mask output for inspection.

## Submit on ARC

After pulling the source update, run on an ARC login node:

```bash
cd ~/projects/IonizationCone-Automation &&
git pull --ff-only origin master &&
python3 scripts/maintenance/launch_f187n_geometry_comparison.py \
  --source-run /work/ppi246/agn/experiments/f187n_full_v3_retry_v1 \
  --run-root /work/ppi246/agn/experiments/f187n_geometry_compare_v1
```

The Python 3.6-compatible launcher freezes the current code/configuration and
copies the six scientific inputs from the original frozen run. It reuses that
run's environment, never its model weights. The original population, checkpoints
and logs are read-only. It submits one CPU generation job and one dependent A100
job. The GPU job runs both computation checks, fits the two models sequentially,
creates a paired report/gallery and exports a verified review archive. A failed
generation prevents GPU training from starting. Existing output directories
are protected; new attempts need new suffixes. Partial submission IDs are saved.
The scripts retain ARC's existing Anaconda/job-node setup and omit positive
memory requests because of the cluster's placeholder Slurm memory values.

Defaults are 64 groups and a 150-epoch cap per model. `--groups` and `--epochs`
are explicit overrides. `--dry-run` freezes a run without submitting; use the
same paths with `--submit-prepared` to submit that exact snapshot later.

## Fresh realizations and fixed comparison settings

The versioned protocol is `configs/cloudy/f187n_geometry_comparison_v1.json`.
It retains the v3 population ranges, physical/emission assumptions, PSF, noise
and four control representations. It uses parameter seed 1732, split seed 1731
and realization seeds starting at 51000. The launcher rejects overlap with the
inspected source population's realization seeds and an unchanged parameter seed.
The original dataset manifest and plan hashes are verified before preparation.

The new population is rendered once and used by both models. All versions of
one realization remain in one split. At the default size there are 40/12/12
train/validation/test groups; the `full` training experiment selects 80/24/24
images, including paired cone-free controls. The additional smooth/clumpy
controls remain available in the generated population. These negatives remove
cone-associated light at fixed other light, baseline and noise; they do not
represent a population of inactive galaxies.

Both models use widths [16,32,64,128], batch 4, Adam at 1e-4, seed 42, the same
maximum epochs and the same validation controller. Their shared U-Net layers
have identical initial weights. Pixel-only training retains BCE and positive-
only Dice. The joint model has a small extra head and additional parameter/mask
supervision. This is a comparison of complete prediction approaches, not a
pure parameter-count or single-loss ablation. Expanding population size or
backbone width is a separate experiment.

Development workflow checks use a separate explicit protocol override
(`--protocol-config PATH`) and 61000-series realizations with different parameter
and split seeds. The planned default comparison's test cases are not used for
local debugging. A new output path alone is not a new population: repeating
these same seeds recreates the same realizations. Shared CLOUDY spectra and
the empirical NGC 1068 reference still limit what the fresh split demonstrates.

## Implemented head and label conventions

The joint model subclasses the existing U-Net. Its final spatial features feed
an adaptive 4 x 4 pool, a 64-unit hidden layer and five raw outputs:

| Quantity | Representation |
| --- | --- |
| Modeled cone presence | One logit, sigmoid score; classification threshold 0.5. Calibration is not established. |
| Sky axis | cos(2 PA), sin(2 PA), normalized; PA east of north modulo 180 degrees. A near-zero/nonfinite axis norm is an invalid geometric output and produces no cone. |
| Projected **full** opening | Bounded sigmoid in 5–175 deg, a declared numerical domain wider than this population's targets. |
| Projected circular radial cutoff | Bounded sigmoid in 0.05–0.95 of the image half-width; convert to arcsec using the recorded pixel scale. |

The nucleus is fixed at pixel (127.5,127.5). No intrinsic opening or inclination
is inferred; the projected full opening is the dataset's already resolved
`circular_cone_envelope_v2` quantity. The radius is not a deprojected cone-axis
length. Targets are read from saved geometry and original group configuration;
out-of-domain targets fail instead of being clipped.

This first head is trained on one fixed image orientation and pixel scale. The
training matrix, scale and center are recorded in its configuration/checkpoints.
Future observations must be registered to that grid or use an explicitly
validated coordinate conversion; changing the decoder's WCS alone would not
tell the image encoder that the sky orientation changed.

The hard renderer uses the saved pixel-to-sky matrix, straight bicone sides,
a circular radial cutoff, 3x supersampling, majority rebinning and the original
central-pixel convention. Presence gates the entire mask, including the center.
Two numerical boundary pixels are the maximum tolerated discrepancy in the
pre-fit train/validation label roundtrip audit. Its actual discrepancies are
saved in `target_roundtrip.json`. This audit is a representation check, not a
test of whether the image contains enough information to recover its geometry.

Training uses a differentiable conditional mask with angular cosine-temperature
0.03 and radial smoothing of one pixel. This is numerical optimization smoothing,
not the generator's physical angular escape width, dust prescription or PSF.
Hard inference output has the declared geometric shape by construction.

The joint loss has six explicitly weighted terms, all initially weight 1:
original BCE/positive-Dice free-mask loss; presence BCE on every image; periodic
axis error 1-cos(2 deltaPA); smooth-L1 full opening normalized by pi; smooth-L1
radius fraction; and positive-only Dice on the soft rendered mask. Smooth-L1
uses beta 0.05 in those normalized coordinates. Geometry regression/rendering
losses apply only to positive targets; negative geometry is undefined. These
weights/bounds are provisional pilot choices, not fitted astrophysical priors.

## Stopping and evaluation

Both models select the maximum validation score
`0.5 * (positive full-stamp Dice + 1 - negative full-stamp predicted area)`.
Stop after 12 evaluations without an improvement exceeding 0.001, with at least
20 epochs. The actual best checkpoint is restored even if its improvement was
too small to reset patience. Test performance is computed after selection and
does not choose epochs, thresholds or weights. AMP overflow handling remains
explicit: skip an overflowed scaled update, lower its scale, log it and stop
on persistent overflow or unscaled nonfinite gradients.

Reports retain per-case/mean positive IoU and negative predicted area in the
same valid 0.7–3.3 arcsec annulus. Boundary F1 is measured on positive full stamps
with a two-pixel Euclidean tolerance and 8-neighbor inner-boundary extraction.
The original 3-deg mask-fit estimator provides angles for both primary masks,
with fit counts and undefined failures. The joint report additionally records
continuous direct-head PA/full-opening/radial errors with detected-positive
coverage and presence confusion counts. Do not mix conditional direct-head
errors with mask-fit errors or hide missed cones by averaging successful cases.

The gallery shows input, target, independent pixel-only prediction, joint
auxiliary free mask and constrained mask for every evaluated case. A straight
mask can still have a wrong opening, axis or size. Assess mask/angle errors,
missing cones, false positives and disagreement with the auxiliary mask along
with appearance. A symmetric fixed-apex bicone is an imposed prior and can be
inadequate for a real galaxy.

## Outputs and transfer

The launcher prints generation/training IDs. Monitor them with `squeue` and
`sacct`; the GPU log is `.../f187n_geometry_compare_v1/logs/compare-JOBID.log`.
`training/pixel/` and `training/geometry/` retain separate configurations,
histories, checkpoints and reports. `comparison/index.html` is the paired
gallery, with `summary.json`, `per_case.csv`, comparison bars and learning curves.
The GPU job creates `review.tar.gz` plus its `.sha256` after successful reporting.
The archive contains the same test input/mask subset, both selected checkpoints,
all prediction arrays/plots/reports, logs and frozen source/scientific inputs.
Other epoch checkpoints, full training arrays and environments stay on ARC.

After completion, run on the local computer outside SSH:

```bash
cd /home/wlll2x/Programming/AGN/IonizationCone-Automation &&
mkdir -p results/transfers/f187n_geometry_compare_v1 &&
scp 'ppi246@arc.utsa.edu:/work/ppi246/agn/experiments/f187n_geometry_compare_v1/review.tar.gz*' results/transfers/f187n_geometry_compare_v1/ &&
venv/bin/python scripts/maintenance/export_f187n_review.py \
  --verify results/transfers/f187n_geometry_compare_v1/review.tar.gz
```

Keep the original ARC runs and ignored local review artifacts. One initialization
and twelve held-out physical realizations support a controlled pilot comparison,
not population-level uncertainty or independent real-galaxy validation. Inspect
errors versus the separate contrast/dust/patchiness/resolution descriptors; no
combined physical difficulty score is introduced.

## Local verification and execution limits

128 source tests passed, covering periodic axes, absence/invalid-axis gating,
finite positive/negative gradients, learning on a fixed toy batch, preservation
of the original U-Net output and initial shared weights, metadata conventions,
fresh-seed/exclusion checks, dependent submission, protocol matching and export
integrity. A separate three-group, one-epoch CPU development workflow rendered
the population, fitted both models, reloaded selected checkpoints, scored the
cases, produced the gallery and exported/verified both selected models. The
two audited training/validation masks had zero roundtrip pixel differences.
Those development scores are computation checks, not model-quality results.

The new head's CUDA execution and its 64-group comparison have not been
established locally. No ARC job was submitted by the local assistant. Old
source snapshots and research outputs remain preserved. The local development
artifacts are under ignored `results/cloudy/f187n_geometry_development_v1/`.
