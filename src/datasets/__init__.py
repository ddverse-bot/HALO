from .seed import load_seed
from .case import load_case
from .wesad import load_wesad
from .swell import load_swell
from .brainwave_eeg import load_brainwave_eeg

from .base import (
    TangentDataset,
    make_loader,
    split_dataset,
    sample_label_budget,
    covariances_to_tangent,
    raw_epochs_to_covariances,
    encode_labels,
    tree,
    preview_csvs,
)

LOADERS = {
    "seed": load_seed,
    "case": load_case,
    "wesad": load_wesad,
    "swell": load_swell,
    "emotions": load_brainwave_eeg,
    "brainwave_eeg": load_brainwave_eeg,
}
