"""
Run the standard 5 label-budgets x 5 seeds = 25-run HALO single-domain sweep
on any of the five registered datasets.

Usage:
    python scripts/run_sweep.py --dataset case --data-dir /path/to/case-dataset
    python scripts/run_sweep.py --dataset emotions --data-dir /path/to/eeg-brainwave-dataset-feeling-emotions
    python scripts/run_sweep.py --dataset seed --data-dir /path/to/seed-dataset
    python scripts/run_sweep.py --dataset wesad --data-dir /path/to/wesad-dataset
    python scripts/run_sweep.py --dataset swell --data-dir /path/to/swell-dataset


"""
import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src.datasets import LOADERS, split_dataset
from src.train import train_one_run
from src.utils import SEEDS, LABEL_BUDGETS, BUDGET_NAMES


def main():
    parser = argparse.ArgumentParser(description=__doc__,
                                      formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--dataset", required=True, choices=sorted(LOADERS.keys()),
                         help="Which dataset to run.")
    parser.add_argument("--data-dir", required=True, type=Path,
                         help="Directory containing the dataset's raw files.")
    parser.add_argument("--out-dir", default=Path("."), type=Path,
                         help="Where to write the results CSVs.")
    parser.add_argument("--n-epochs", default=60, type=int)
    parser.add_argument("--patience", default=10, type=int)
    parser.add_argument("--batch-size", default=64, type=int)
    parser.add_argument("--lr", default=1e-3, type=float)
    parser.add_argument("--quiet", action="store_true", help="Suppress per-epoch logs.")
    args = parser.parse_args()

    load_fn = LOADERS[args.dataset]
    print(f"Loading {args.dataset} from {args.data_dir} ...")
    data = load_fn(args.data_dir)
    print(f"{args.dataset} tangent shape: {data['tangent'].shape}, "
          f"labels: {np.unique(data['y'])}")

    data_train, data_val, data_test = split_dataset(data)
    n_classes = len(np.unique(data["y"]))
    print("N_CLASSES:", n_classes)

    results = []
    for frac, name in zip(LABEL_BUDGETS, BUDGET_NAMES):
        for seed in SEEDS:
            r = train_one_run(
                args.dataset, data_train, data_val, data_test,
                frac=frac, seed=seed, n_classes=n_classes,
                n_epochs=args.n_epochs, lr=args.lr, patience=args.patience,
                batch_size=args.batch_size, verbose=not args.quiet,
            )
            r["budget_name"] = name
            results.append(r)

    results_df = pd.DataFrame(results)
    args.out_dir.mkdir(parents=True, exist_ok=True)
    raw_path = args.out_dir / f"{args.dataset}_{args.dataset}_results_raw.csv"
    results_df.to_csv(raw_path, index=False)
    print(f"Wrote {raw_path}")

    summary = (
        results_df.groupby("budget_name")[
            ["test_accuracy", "test_precision", "test_recall", "test_macro_f1"]
        ]
        .agg(["mean", "std"])
        .reindex(BUDGET_NAMES)
    )
    summary.columns = [
        "Accuracy (mean)", "Accuracy (std)",
        "Precision (mean)", "Precision (std)",
        "Recall (mean)", "Recall (std)",
        "Macro F1 (mean)", "Macro F1 (std)",
    ]
    print(summary.T.to_string(float_format=lambda v: f"{v:.4f}"))
    summary_path = args.out_dir / f"{args.dataset}_{args.dataset}_summary_table.csv"
    summary.to_csv(summary_path)
    print(f"Wrote {summary_path}")


if __name__ == "__main__":
    main()
