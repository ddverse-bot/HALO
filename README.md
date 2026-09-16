# HALO: Heterogeneous Affective Latent-manifold Optimal Transport

HALO is a geometry-aware framework for **cross-dataset affective transfer** across heterogeneous physiological datasets. It learns corpus-specific representations and maps them into a **shared affective latent space**, enabling transfer with limited target labels.

## Main Pipeline

```text
Physiological Signals
        ↓
Covariance / Tangent Representation
        ↓
Domain-specific Encoder
        ↓
Shared Affective Latent Space
        ↓
Fisher–Rao + Semantic FGW Alignment
        ↓
Affective Prediction
```
## Architecture

<img width="1600" height="900" alt="image" src="https://github.com/user-attachments/assets/7c980983-e5fe-4997-a4cd-02d548174a89" />

**Figure:** Overview of the HALO framework for learning transferable affective representations across heterogeneous physiological datasets.

## Repository
```text
HALO/
├── src/
│   ├── datasets/      # Dataset loading & preprocessing
│   ├── models/        # HALO encoders & prediction heads
│   ├── metrics.py     # Evaluation metrics
│   ├── train.py       # Dataset-agnostic training
│   └── utils.py       # Reproducibility & device setup
├── configs/
│   └── datasets.yaml  # Dataset paths & settings
├── scripts/
│   └── run_sweep.py   # Label-budget experiments
└── requirements.txt
```

The implementation supports experiments on SEED, CASE, WESAD, SWELL, and Brainwave EEG datasets.
