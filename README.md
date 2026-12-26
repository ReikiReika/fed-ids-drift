# fed-ids-drift

How much does non-IID traffic (clients seeing different attack mixes) hurt federated intrusion detection, especially on rare attacks, and what does it cost in communication? This repo is a small testbed to measure that, starting from a plain FedAvg baseline on NSL-KDD.

## Plan

1. **Baseline** (in progress): FedAvg on NSL-KDD with Dirichlet non-IID splits, logging accuracy, macro-F1, per-class recall, bytes sent and client drift per round.
2. **One change** (next): pick one of the following and measure it against the baseline.
   - communication cost under different non-IID levels (alpha sweep, already supported)
   - one poisoned client (e.g. flipped labels) and a robust aggregation rule
   - a lightweight / continual-learning style local regulariser
3. **Write-up**: one page: problem, gap, approach, experiment, risks.

## Results

Empty until real runs are done. Fill from `results/summary.csv` (5 classes: normal, dos, probe, r2l, u2r).

| Setting | Accuracy | Macro-F1 | r2l recall | u2r recall | MB uploaded | Mean client drift | Notes |
|---|---|---|---|---|---|---|---|
| Centralized reference | | | | | n/a | n/a | |
| FedAvg, alpha=100 (near IID) | | | | | | | |
| FedAvg, alpha=0.5 | | | | | | | |
| FedAvg, alpha=0.1 | | | | | | | |

## Quick start

```
pip install -r requirements.txt
python -m pytest                       # 16 tests, a few seconds
python run_experiment.py --data synthetic --rounds 10      # smoke test, no download
python -m fedids.check data/KDDTrain+.txt data/KDDTest+.txt   # check the real files first
python run_experiment.py --data nsl-kdd \
    --train-path data/KDDTrain+.txt --test-path data/KDDTest+.txt \
    --alphas 0.1 0.5 100 --seeds 0 1 2 --rounds 30 --centralized
```

Dataset instructions: `data/README.md`. Code walkthrough: `CODE_GUIDE.md`.

## Layout

```
fedids/data.py         NSL-KDD loader + synthetic data for tests
fedids/partition.py    Dirichlet non-IID split and per-client class counts
fedids/model.py        small MLP in NumPy (forward, backward, bytes, distance)
fedids/federated.py    local training, FedAvg, federated and centralized runs
fedids/metrics.py      accuracy, macro-F1, per-class recall
fedids/check.py        checks real NSL-KDD files before a run
run_experiment.py      command line runner, writes results/summary.csv
tests/                 unit tests (including a gradient check)
```

## Limits (be honest in any write-up)

- The model is a one-hidden-layer MLP in NumPy, chosen so the whole pipeline is easy to read and test. Results are for this model, not for deep networks.
- NSL-KDD is old and is a benchmark, not real traffic. The test set contains attack types absent from training.
- The synthetic data is only for checking the code runs. Never report numbers from it.
