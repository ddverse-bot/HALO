"""Print a table of mean +- std from results/*.json."""
import glob, json, os, sys
d = sys.argv[1] if len(sys.argv) > 1 else "results"
for f in sorted(glob.glob(os.path.join(d, "*.json"))):
    j = json.load(open(f))
    if 'metric' not in j: continue
    print(f"\n{os.path.basename(f)[:-5]}  [{j['metric']}]  selected={j['selected']}")
    for frac, r in j["results"].items():
        print(f"  {float(frac):>5.0%}  {r['mean']:.4f} +- {r['std']:.4f}   (n_seeds={r['n_seeds']})")
