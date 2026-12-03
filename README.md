# HALO: Transferring Affect Across Sensors and Label Types by Matching Geometry

**HALO (Affective Transfer by Matching Geometry)** is a geometry-aware framework for cross-corpus affective transfer. It addresses two challenges in physiological affective computing:

- **Heterogeneous sensor spaces:** Source and target datasets may contain different numbers of channels and different signal modalities.
- **Heterogeneous label spaces:** Datasets may use discrete emotion classes, continuous valence–arousal annotations, or stress labels.

Rather than requiring identical feature dimensions and label sets, HALO aligns the internal geometry of covariance representations and maps different affective labels onto a shared valence–arousal plane.

## 1. Method Overview

HALO combines four main components:

1. **Covariance representation:** Each signal window is represented by a shrinkage covariance matrix, providing a symmetric positive-definite (SPD) representation.
2. **Riemannian geometry:** Covariance matrices are compared using the affine-invariant Riemannian metric, corresponding to the Fisher–Rao metric for Gaussian signals. Each corpus is represented as a metric measure space.
3. **Fused Gromov–Wasserstein alignment:** An entropic, unbalanced FGW objective aligns source and target distributions using their internal geometric structure alongside feature and label information. This permits alignment across different sensor dimensions.
4. **Shared affect representation:** Corpus-specific encoders map representations onto a common valence–arousal plane. Discrete emotions, continuous affect ratings and stress labels are interpreted as different readings of this shared space.

A target similarity graph and semi-supervised label propagation incorporate the limited labelled target observations. The encoders and prediction head are trained jointly with the transport alignment.

## 2. Supported Datasets

The paper evaluates HALO on five physiological datasets spanning two modalities and multiple label types.

| Dataset | Modality | Channels | Label type |
|---|---|---:|---|
| SEED | EEG | 62 | 3 emotion classes |
| SEED-IV | EEG | 62 | 4 emotion classes |
| Brainwave | EEG | 4 | 3 emotion classes |
| CASE | Physiological signals | Multiple | Continuous valence and arousal |
| SWELL | Physiological signals | Multiple | Stress labels |

The experiments consider target-label budgets of **1%, 3%, 5%, 10% and 20%**. 

Raw datasets are not included in this repository. Users must obtain them independently and comply with their respective access conditions and licences.

## Architecture

<img width="1600" height="900" alt="image" src="https://github.com/user-attachments/assets/7c980983-e5fe-4997-a4cd-02d548174a89" />

**Figure:** Overview of the HALO framework for learning transferable affective representations across heterogeneous physiological datasets.
## 3. Baselines

HALO is compared against six baseline methods covering source-only learning, target-only learning, adversarial adaptation, feature-distribution alignment, semi-supervised adaptation and optimal transport.

| Baseline | Description |
|---|---|
| Source Only | Trains on labelled source data without target-domain adaptation, using the same Fréchet-mean recentring as HALO. |
| Target Only | Trains using only the available labelled target-domain samples. |
| DANN | Domain-Adversarial Neural Network, which learns domain-invariant representations through adversarial training. |
| Deep CORAL | Aligns source and target feature distributions by minimising their second-order statistical differences. |
| MME | Minimax Entropy-based semi-supervised domain adaptation. |
| Sinkhorn OTDA | Uses entropically regularised optimal transport for domain adaptation. |
| JDOT | Joint Distribution Optimal Transport, which aligns feature and label distributions across domains. |

## 4. Evaluation Metrics

The evaluation uses metrics appropriate to the target dataset's label type.

| Metric | Application | Purpose |
|---|---|---|
| Concordance Correlation Coefficient (CCC) | Continuous valence and arousal prediction on CASE | Measures agreement between predicted and ground-truth continuous affect values. |
| Macro F1-score | Discrete emotion and stress classification | Evaluates class-wise precision and recall while giving equal importance to each class. |
| Accuracy | Additional classification reporting | Measures the proportion of correctly classified samples. |
