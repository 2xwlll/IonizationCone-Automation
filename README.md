# IonizationCone-Automization

Automated machine learning pipeline for detecting and segmenting ionization cones in active galactic nuclei (AGN) using 2D [O III] emission maps.

## Overview

Current F187N projection conventions and the corrected pilot are documented in
[F187N cone geometry](configs/cloudy/F187N_CONE_GEOMETRY.md). The older optical
and spectral-cube workflows remain separate research branches of the code.
See [repository and SSH synchronization](docs/REPOSITORY_SYNC.md) for what Git
transfers and which research inputs must be copied separately.
The [F187N training readiness check](configs/cloudy/F187N_TRAINING_READINESS.md)
records the local pipeline checks and remaining cluster verification.
Use [F187N ARC setup](docs/F187N_ARC_SETUP.md) for the explicit F187N dataset,
environment, and one-command Slurm generation/training workflow with paired
cone-free controls. The [F187N model audit](configs/cloudy/F187N_MODEL_AUDIT.md)
describes the loss and separate positive/negative evaluation.
The current [v3 generation controls and descriptors](configs/cloudy/F187N_VARIATION_AND_DESCRIPTORS.md)
vary dust and competing emission, then measure contrast, patchiness and
obscuration for categorization and performance plots.
The [3D descriptor atlas](docs/F187N_3D_ATLAS.md) pairs spatial measurement
surfaces and 3D descriptor scatter plots with their synthetic source images.
The [ARC training failure review](docs/F187N_TRAINING_FAILURE_857188.md)
records the first full run's partial learning, the numerical correction, and
the training-only retry that reuses its dataset.
The [ARC boundary-recovery diagnostic](docs/F187N_OVERFIT_DIAGNOSTIC.md)
tests whether the current model can memorize sharp targets on a few training
examples before expanding the population or network.
The [constrained geometry design](docs/F187N_CONSTRAINED_GEOMETRY_PROPOSAL.md)
records the successful memorization result and validation safeguards.
The implemented [pixel/geometry comparison](docs/F187N_GEOMETRY_COMPARISON.md)
adds a cone-parameter head and geometric renderer, retains a free mask, and
provides a fresh-seed ARC workflow with paired evaluation and review export.

Saved NGC 1068 parameters, source settings, previews, and local data links are in
[saved_runs/ngc1068_20260514](saved_runs/ngc1068_20260514/README.md).

Ionization cones are anisotropic emission structures associated with active galactic nuclei and trace the geometry and orientation of the narrow-line region. They provide insight into radiation escape, AGN feedback, and host galaxy interaction.

Manual identification of these structures is time-consuming and subjective. This project implements a machine learning pipeline to automate segmentation of ionization cones from imaging data.

## Objectives
Develop a reproducible pipeline for ionization cone segmentation in AGN emission maps
Train a 2D U-Net model using synthetic and real [O III] datasets
Evaluate model performance using standard segmentation metrics
Generate qualitative visualizations of predictions for analysis

## Methodology

### The pipeline consists of the following stages:

FITS / Synthetic Data
→ preprocessing (scripts/) (no current preprocessing needed right now)
→ dataset construction (src/machine_learning/datasets)
→ training (scripts/2d/train.py)
→ inference (scripts/2d/predict.py)
→ visualization (scripts/2d/visualize_*.py)

Synthetic data generation is used to provide controlled geometries for initial model validation, while real data supports generalization to observational regimes.

## Functionality

### The system supports:

Training of a 2D U-Net segmentation model on AGN emission maps
Binary segmentation of ionization cone regions
Inference on FITS or NumPy-based inputs
Visualization of predictions and training performance
Evaluation using metrics such as Dice coefficient and IoU
Results

### Model outputs include:

Segmentation masks of ionization cones
Training and validation loss curves
Qualitative prediction overlays comparing input maps and model outputs

### Representative outputs are stored in:

results/visualizations/
results/training_curves.png
results/sample_cones.png

### Repository Structure

```bash
IonizationCone-Automization/
├── scripts/        # Training, inference, preprocessing pipelines
├── src/            # Core models, datasets, losses, utilities
├── results/        # Model outputs and visualizations
├── data/           # Local datasets (not fully tracked)
├── archive/        # Legacy and experimental code
├── README.md
```

## Installation
Clone repository
git clone https://github.com/yourusername/IonizationCone-Automization.git
cd IonizationCone-Automization
Create environment
python3 -m venv venv
source venv/bin/activate
pip install -r requirements.txt
Set Python path
export PYTHONPATH=src
Training

Train a 2D U-Net model:

PYTHONPATH=src python scripts/2d/train.py
Inference

Run predictions on new data:

PYTHONPATH=src python scripts/2d/predict.py --input <fits_file>
Visualization

Generate prediction visualizations:

PYTHONPATH=src python scripts/2d/visualize_predictions.py
Data Notes
Synthetic and real datasets are supported
Local data directories are not fully tracked in the repository
Example outputs are provided in the results/ directory
Legacy Code

The archive/ directory contains experimental and deprecated implementations. These are not part of the primary training or inference pipeline but are retained for reference.

## Acknowledgments
Dr. Chris Packham
John Schneider
Lulu Zhang
UTSA MAE Group
Data sources: SDSS, MaNGA, JWST mock catalogs
Project Status

This project is actively developed. Structure and components may evolve as new datasets and experiments are incorporated.
