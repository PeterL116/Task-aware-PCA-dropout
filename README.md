# PCA Dropout

Research codebase for PCA Dropout experiments.

## Project Structure

```text
pca-dropout/
├── clip/
├── datacreation_scripts/
├── src/
│   ├── datasets/
│   ├── models/
│   ├── templates/
│   └── utils/
└── datasets/
    └── README.md
```

## Data

Dataset files, downloaded archives, model checkpoints, and experiment outputs are not included in this repository.

Datasets should be downloaded or prepared separately on the machine used for experiments.

The iWildCam preparation script uses the following default paths:

- `./datasets/data/iwildcam_v2.0/metadata.csv`
- `./datasets/data/iwildcam_v2.0/train/`
- Generated training CSV: `./datasets/csv/iwildcam_v2.0/train.csv`

The training code exposes `--data-location` to specify the WILDS dataset root. Its default value is `~/data`.

Please configure the appropriate data paths on each machine before running experiments.

## Development

Source-code changes are managed using Git.

Experiment outputs and model checkpoints should be stored separately from this repository.