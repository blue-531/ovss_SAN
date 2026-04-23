#!/usr/bin/env python3
"""Pick optimal LR from SAN LR sweep results.

Selection rule (Korean user spec 2026-04-24):
  1. Fewer catastrophic failures (ΔFinal < -5) is better.
  2. Tie-break: fewer regressions (ΔFinal < 0).
  3. Tie-break: higher mean ΔFinal.

Writes the chosen LR string to `/tmp/san_optimal_lr.txt` for the shell
runner to consume.
"""
import argparse
import glob
import json
import os


def collect(lr_dir):
    stats = {}
    for ds in sorted(os.listdir(lr_dir)):
        d = os.path.join(lr_dir, ds)
        if not os.path.isdir(d):
            continue
        fs = glob.glob(os.path.join(d, "san_v11_*.json"))
        if not fs:
            continue
        j = json.load(open(fs[0]))
        r = j["results"]
        base_m = r[0]["val_miou"]
        final = r[-1]["val_miou"]
        peak = max(x["val_miou"] for x in r)
        stats[ds] = {
            "base": base_m,
            "peak": peak,
            "final": final,
            "dfinal": final - base_m,
            "dpeak":  peak - base_m,
        }
    return stats


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--dir", required=True,
                   help="Base dir containing lr_<LR>/ subdirs.")
    p.add_argument("--lrs", nargs="+", default=["1e-3", "3e-4", "1e-4", "5e-5"])
    p.add_argument("--output", default="/tmp/san_optimal_lr.txt")
    args = p.parse_args()

    lr_stats = {}
    for lr in args.lrs:
        lr_dir = os.path.join(args.dir, f"lr_{lr}")
        if not os.path.isdir(lr_dir):
            print(f"[skip] {lr_dir} not found")
            continue
        ds_stats = collect(lr_dir)
        if not ds_stats:
            print(f"[skip] {lr_dir} empty")
            continue
        dfinals = [v["dfinal"] for v in ds_stats.values()]
        dpeaks  = [v["dpeak"]  for v in ds_stats.values()]
        lr_stats[lr] = {
            "n_ds": len(dfinals),
            "mean_dfinal": sum(dfinals) / len(dfinals),
            "mean_dpeak":  sum(dpeaks)  / len(dpeaks),
            "n_catastrophic": sum(1 for d in dfinals if d < -5),
            "n_regression":   sum(1 for d in dfinals if d < 0),
            "per_ds": ds_stats,
        }

    print("\n" + "=" * 78)
    print(f"{'LR':>8} | {'N':>3} | {'mΔfinal':>9} | {'mΔpeak':>9} | "
          f"{'catastr':>8} | {'regr':>5}")
    print("-" * 78)
    for lr, s in lr_stats.items():
        print(f"{lr:>8} | {s['n_ds']:>3} | {s['mean_dfinal']:>+9.2f} | "
              f"{s['mean_dpeak']:>+9.2f} | {s['n_catastrophic']:>8} | "
              f"{s['n_regression']:>5}")
    print("-" * 78)

    # Rank: catastrophic asc, regression asc, mean_dfinal desc.
    ranked = sorted(lr_stats.items(),
                    key=lambda kv: (kv[1]["n_catastrophic"],
                                    kv[1]["n_regression"],
                                    -kv[1]["mean_dfinal"]))
    if not ranked:
        print("NO RESULTS — defaulting to 3e-4")
        optimal = "3e-4"
    else:
        optimal = ranked[0][0]

    print(f"\nOPTIMAL LR: {optimal}\n")

    # Detail for optimal
    if optimal in lr_stats:
        s = lr_stats[optimal]
        print(f"Per-dataset ΔFinal at LR={optimal}:")
        for ds in sorted(s["per_ds"]):
            r = s["per_ds"][ds]
            tag = ""
            if r["dfinal"] < -5:
                tag = " CATASTROPHIC"
            elif r["dfinal"] < 0:
                tag = " regr"
            print(f"  {ds:<22} base={r['base']:>6.2f}  peak={r['peak']:>6.2f}  "
                  f"final={r['final']:>6.2f}  Δfinal={r['dfinal']:>+6.2f}{tag}")

    with open(args.output, "w") as f:
        f.write(optimal)
    print(f"\nWrote: {args.output}")


if __name__ == "__main__":
    main()
