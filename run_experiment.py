"""Run federated experiments from the command line.

Examples:
  python run_experiment.py --data synthetic --rounds 10                      # smoke test, no download
  python run_experiment.py --data nsl-kdd --train-path data/KDDTrain+.txt \
      --test-path data/KDDTest+.txt --alphas 0.1 0.5 100 --seeds 0 1 2       # the real baseline
"""
import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

from fedids.data import CLASS_NAMES, load_nsl_kdd, make_synthetic
from fedids.federated import run_centralized, run_federated
from fedids.partition import class_count_table, dirichlet_partition


def parse_args():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--data", choices=["nsl-kdd", "synthetic"], default="synthetic")
    p.add_argument("--train-path", help="path to KDDTrain+.txt")
    p.add_argument("--test-path", help="path to KDDTest+.txt")
    p.add_argument("--clients", type=int, default=10)
    p.add_argument("--clients-per-round", type=int, default=None, help="default: all clients")
    p.add_argument("--alphas", type=float, nargs="+", default=[0.5],
                   help="Dirichlet alpha values; small = more non-IID")
    p.add_argument("--seeds", type=int, nargs="+", default=[0])
    p.add_argument("--rounds", type=int, default=30)
    p.add_argument("--local-epochs", type=int, default=1)
    p.add_argument("--lr", type=float, default=0.05)
    p.add_argument("--batch-size", type=int, default=64)
    p.add_argument("--hidden", type=int, default=64)
    p.add_argument("--centralized", action="store_true", help="also train the pooled-data reference model")
    p.add_argument("--out", default="results")
    return p.parse_args()


def main():
    args = parse_args()
    if args.data == "nsl-kdd":
        if not (args.train_path and args.test_path):
            raise SystemExit("--train-path and --test-path are required for nsl-kdd")
        x_train, y_train, x_test, y_test = load_nsl_kdd(args.train_path, args.test_path)
    else:
        x_train, y_train, x_test, y_test = make_synthetic()
    n_classes = len(CLASS_NAMES)
    per_round = args.clients_per_round or args.clients
    out_dir = Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)
    print(f"train {x_train.shape}, test {x_test.shape}, classes {CLASS_NAMES}")

    rows = []
    for alpha in args.alphas:
        for seed in args.seeds:
            parts = dirichlet_partition(y_train, args.clients, alpha, seed=seed)
            if seed == args.seeds[0]:
                print(f"\nsamples per class per client, alpha={alpha}:")
                print(pd.DataFrame(class_count_table(y_train, parts, n_classes), columns=CLASS_NAMES).to_string())
            clients = [(x_train[ix], y_train[ix]) for ix in parts]
            _, history = run_federated(
                clients, x_test, y_test, n_classes, args.rounds, per_round,
                args.local_epochs, args.lr, args.batch_size, args.hidden, seed)
            last = history[-1]
            row = {"alpha": alpha, "seed": seed, "rounds": args.rounds,
                   "accuracy": last["accuracy"], "macro_f1": last["macro_f1"],
                   **{f"recall_{n}": r for n, r in zip(CLASS_NAMES, last["recall"])},
                   "mb_up": last["bytes_up"] / 1e6,
                   "mean_client_drift": float(np.mean([h["client_drift"] for h in history]))}
            rows.append(row)
            (out_dir / f"fedavg_alpha{alpha}_seed{seed}.json").write_text(json.dumps(history, indent=1))
            print(f"alpha={alpha} seed={seed}: acc={row['accuracy']:.3f} macro_f1={row['macro_f1']:.3f} "
                  f"MB up={row['mb_up']:.1f}")

    if args.centralized:
        _, m = run_centralized(x_train, y_train, x_test, y_test, n_classes,
                               args.rounds * args.local_epochs, args.lr, args.batch_size,
                               args.hidden, args.seeds[0])
        print(f"\ncentralized reference: acc={m['accuracy']:.3f} macro_f1={m['macro_f1']:.3f} "
              f"recall={ {n: round(float(r), 3) for n, r in zip(CLASS_NAMES, m['recall'])} }")

    summary = pd.DataFrame(rows)
    summary.to_csv(out_dir / "summary.csv", index=False)
    print("\n" + summary.groupby("alpha").mean(numeric_only=True).drop(columns="seed").round(3).to_string())


if __name__ == "__main__":
    main()
