"""
Dataset-agnostic training loop for a single (label budget, seed) run.

Ported from `train_one_run` in halo_case_case_metrics.ipynb /
halo_emotions_emotions_metrics.ipynb, generalized to take any dataset dict
of the standard shape (tangent/y/valence/arousal/subject) instead of being
hardcoded to CASE or Emotions.
"""
import torch
import torch.nn.functional as F

from .utils import DEVICE, set_seed
from .metrics import compute_metrics
from .models.domain_encoder import HALOSingleDomain
from .datasets.base import sample_label_budget, make_loader


def train_one_run(dataset_name: str, data_train: dict, data_val: dict, data_test: dict,
                   frac: float, seed: int, n_classes: int,
                   n_epochs: int = 60, lr: float = 1e-3, patience: int = 10,
                   batch_size: int = 64, verbose: bool = True) -> dict:

    set_seed(seed)

    labeled_idx, unlabeled_idx = sample_label_budget(data_train, frac, seed)
    loader = make_loader(data_train, labeled_idx, batch_size=batch_size)

    in_dim = data_train["tangent"].shape[1]

    model = HALOSingleDomain(in_dim, n_classes=n_classes).to(DEVICE)

    opt = torch.optim.Adam(model.parameters(), lr=lr, weight_decay=1e-4)

    val_X = torch.tensor(data_val["tangent"], dtype=torch.float32).to(DEVICE)
    val_y = data_val["y"]

    test_X = torch.tensor(data_test["tangent"], dtype=torch.float32).to(DEVICE)
    test_y = data_test["y"]

    best_val_f1 = -1e9
    best_state = None
    best_epoch = 0
    epochs_no_improve = 0

    print("=" * 70)
    print(f"HALO ({dataset_name}-only) | Fraction: {frac:.2%} | Seed: {seed}")
    print(f"Labeled samples: {len(labeled_idx)}")
    print(f"Unlabeled (unused) samples: {len(unlabeled_idx)}")
    print("=" * 70)

    for epoch in range(n_epochs):
        model.train()
        epoch_loss = 0.0
        n_batches = len(loader)

        for xb, yb in loader:
            xb, yb = xb.to(DEVICE), yb.to(DEVICE)
            opt.zero_grad()

            # sampled latent z ~ N(mu, sigma) during training
            logits, mu, sigma = model(xb, sample=True)
            loss = F.cross_entropy(logits, yb)

            loss.backward()
            opt.step()
            epoch_loss += loss.item()

        epoch_loss /= max(n_batches, 1)

        # deterministic eval: z = mu, sample=False
        model.eval()
        with torch.no_grad():
            val_logits, _, _ = model(val_X, sample=False)
            val_pred = val_logits.argmax(dim=1).cpu().numpy()

        val_acc, val_prec, val_rec, val_f1 = compute_metrics(val_y, val_pred)

        if verbose:
            print(
                f"Epoch {epoch + 1:02d}/{n_epochs} | "
                f"Loss: {epoch_loss:.4f} | "
                f"Val Acc: {val_acc:.4f} | "
                f"Val Precision: {val_prec:.4f} | "
                f"Val Recall: {val_rec:.4f} | "
                f"Val Macro F1: {val_f1:.4f}"
            )

        # best model selected on macro F1
        if val_f1 > best_val_f1:
            best_val_f1 = val_f1
            best_epoch = epoch + 1
            best_state = {k: v.detach().clone() for k, v in model.state_dict().items()}
            epochs_no_improve = 0
        else:
            epochs_no_improve += 1
            if epochs_no_improve >= patience:
                print(f"Early stopping at epoch {epoch + 1} "
                      f"(no val Macro F1 improvement for {patience} epochs, "
                      f"best epoch was {best_epoch} with Macro F1={best_val_f1:.4f})")
                break

    # ---- final test-set evaluation with the best checkpoint -----------------
    model.load_state_dict(best_state)
    model.eval()
    with torch.no_grad():
        test_logits, _, _ = model(test_X, sample=False)
        test_pred = test_logits.argmax(dim=1).cpu().numpy()

    test_acc, test_prec, test_rec, test_f1 = compute_metrics(test_y, test_pred)

    return {
        "dataset": dataset_name,
        "frac": frac,
        "seed": seed,
        "best_epoch": best_epoch,
        "n_labeled": len(labeled_idx),
        "test_accuracy": test_acc,
        "test_precision": test_prec,
        "test_recall": test_rec,
        "test_macro_f1": test_f1,
    }
