"""HALO experiments for one source -> target pair, following the paper's protocol.

Protocol (configs/default.yaml):
  1. subject-disjoint splits (halo/data.py); target labelled subset = a fraction of the target TRAIN set
  2. hyper-parameters selected ONCE per pair on the SOURCE validation fold (halo/selection.py),
     with selection seeds disjoint from evaluation seeds; target val/test never used
  3. for each label fraction: train + test with 5 seeds, report mean +- std

  python train.py --source seed --target case
  python train.py --source seed --target swell --label_fracs 0.20 --no_select
  python train.py --synthetic --source seed --target swell --seeds 0 --rounds 4     # smoke test
Dataset locations come from configs/datasets.yaml (`prepared:`) or --src_path/--tgt_path.
Any HaloConfig field can be overridden with --<field> value."""
import argparse, json, os
from dataclasses import fields, replace
import numpy as np
import yaml
from halo import HALO, HaloConfig, load_corpus
from halo.selection import select_hparams
from halo.synthetic import make_synthetic

NAMES = ["seed", "seediv", "brainwave", "case", "swell"]
ap = argparse.ArgumentParser()
ap.add_argument("--source", required=True, choices=NAMES)
ap.add_argument("--target", required=True, choices=NAMES)
ap.add_argument("--config", default="configs/default.yaml")
ap.add_argument("--datasets", default="configs/datasets.yaml")
ap.add_argument("--grid", default="configs/hparam_grid.yaml")
ap.add_argument("--src_path"); ap.add_argument("--tgt_path")
ap.add_argument("--label_fracs", type=float, nargs="+")
ap.add_argument("--seeds", type=int, nargs="+")
ap.add_argument("--no_select", action="store_true", help="skip source-validation hyper-parameter selection")
ap.add_argument("--hparams", help="JSON with hyper-parameters to use instead of selecting")
ap.add_argument("--out", default="results")
ap.add_argument("--device", default=None)
ap.add_argument("--synthetic", action="store_true")
for f in fields(HaloConfig):
    if f.type in (int, float, str):
        ap.add_argument(f"--{f.name}", type=f.type)
    elif f.type is bool:
        ap.add_argument(f"--{f.name}", type=lambda s: s.lower() in ("1", "true", "yes"))
args = ap.parse_args()

proto = yaml.safe_load(open(args.config))
P, base_over = proto["protocol"], dict(proto.get("halo", {}))
base_over.update({f.name: getattr(args, f.name) for f in fields(HaloConfig)
                  if hasattr(args, f.name) and getattr(args, f.name) is not None})
cfg = replace(HaloConfig(), **base_over)
fracs = args.label_fracs or P["label_fracs"]
seeds = args.seeds or P["seeds"]

if args.synthetic:
    src, tgt = make_synthetic(args.source, 10), make_synthetic(args.target, 6, seed=1)
else:
    dcfg = yaml.safe_load(open(args.datasets))["datasets"]
    src = load_corpus(args.source, args.src_path or dcfg[args.source]["prepared"])
    tgt = load_corpus(args.target, args.tgt_path or dcfg[args.target]["prepared"])
print(f"source {args.source}: n={len(src)} p={src.p} | target {args.target}: n={len(tgt)} p={tgt.p}")
os.makedirs(args.out, exist_ok=True)
tag = f"{args.source}_to_{args.target}"

selected, table = {}, []
if args.hparams:
    selected = json.load(open(args.hparams))
elif P.get("select_hparams", True) and not args.no_select:
    grid = yaml.safe_load(open(args.grid))
    print(f"selecting hyper-parameters on the source validation fold over {grid}")
    selected, table = select_hparams(src, tgt, cfg, grid, P["select_label_frac"], P["select_seeds"], args.device)
    print("selected:", selected)
cfg = replace(cfg, **selected)

key = "ccc" if tgt.task.kind == "regression" else "macro_f1"
results = {}
for frac in fracs:
    runs = []
    for sd in seeds:
        h = HALO(src, tgt, cfg, device=args.device).fit(frac, seed=sd, verbose=False)
        r = h.evaluate("test"); r["src_val"] = h.evaluate_source("val")
        runs.append(r); print(f"  frac={frac:.2f} seed={sd}: {key}={r[key]:.4f}")
    v = np.array([r[key] for r in runs])
    results[str(frac)] = dict(runs=runs, mean=float(v.mean()), std=float(v.std()), n_seeds=len(v))
    print(f"==> {tag} @ {frac:.0%}: {key} = {v.mean():.4f} +- {v.std():.4f}  ({len(v)} seeds)")
    json.dump(dict(config=cfg.__dict__, selected=selected, selection_table=[(o, s) for o, s in table],
                   metric=key, seeds=seeds, results=results),
              open(os.path.join(args.out, f"{tag}.json"), "w"), indent=2)
