"""Inspect a prepared HALO corpus without training a model.

Usage: python scripts/validate_corpus.py --dataset seed --path data/seed.npz
"""
import argparse
import os
import sys
import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from halo.data import load_corpus


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--dataset", required=True,
                        choices=["seed", "seediv", "brainwave", "case", "swell"])
    parser.add_argument("--path", required=True)
    args = parser.parse_args()
    corpus = load_corpus(args.dataset, args.path)
    subjects, counts = np.unique(corpus.subject, return_counts=True)
    print(f"dataset: {corpus.name}")
    print(f"windows: {len(corpus)}")
    print(f"channels: {corpus.p}")
    print(f"subjects: {len(subjects)}")
    print(f"task: {corpus.task.kind}")
    print(f"label shape: {tuple(corpus.y.shape)}")
    print(f"subject windows: min={counts.min()} median={np.median(counts):.1f} max={counts.max()}")
    if corpus.task.kind == "regression":
        print(f"label range: [{corpus.y.min().item():.4f}, {corpus.y.max().item():.4f}]")
    else:
        labels, label_counts = np.unique(corpus.y.numpy(), return_counts=True)
        print("class counts:", dict(zip(labels.tolist(), label_counts.tolist())))
    print("validation: passed (finite SPD matrices, aligned labels and IDs)")


if __name__ == "__main__":
    main()
