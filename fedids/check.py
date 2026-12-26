"""Check real NSL-KDD files before running experiments.

Usage:
    python -m fedids.check data/KDDTrain+.txt data/KDDTest+.txt

It reports, for each file, the number of rows, the class counts, and any problem
that would make the loader fail or give wrong labels. Exit code 0 = files look fine,
1 = at least one problem was found.
"""
import sys
from collections import Counter

import pandas as pd

from fedids.data import ATTACK_TO_FAMILY, CLASS_NAMES, FEATURES

N_FEATURES = len(FEATURES)            # 41
LABEL_COL = N_FEATURES                # column 41 is the attack name
EXPECTED_COLUMNS = N_FEATURES + 2     # + attack name + difficulty score


def check_file(path):
    """Look at one file. Returns (problems, family_counts, attack_names)."""
    problems = []
    raw = pd.read_csv(path, header=None)
    if raw.shape[1] != EXPECTED_COLUMNS:
        problems.append(f"{path}: {raw.shape[1]} columns, expected {EXPECTED_COLUMNS}")
        return problems, Counter(), set()

    missing = int(raw.iloc[:, :N_FEATURES].isna().sum().sum())
    if missing:
        problems.append(f"{path}: {missing} missing values in the 41 feature columns")

    names = raw[LABEL_COL].astype(str).str.strip().str.lower()
    families = names.map(lambda n: "normal" if n == "normal" else ATTACK_TO_FAMILY.get(n))
    unknown = sorted(set(names[families.isna()]))
    if unknown:
        problems.append(f"{path}: attack names with no family: {unknown} "
                        "(add them to _ATTACK_FAMILIES in fedids/data.py)")
    return problems, Counter(families.dropna()), set(names)


def main(argv=None):
    train_path, test_path = (argv if argv is not None else sys.argv[1:])[:2]
    all_problems = []
    seen = {}
    for label, path in (("train", train_path), ("test", test_path)):
        problems, counts, attack_names = check_file(path)
        all_problems += problems
        seen[label] = attack_names
        total = sum(counts.values())
        print(f"{label}: {path}")
        for cls in CLASS_NAMES:
            share = 100 * counts[cls] / total if total else 0.0
            print(f"  {cls:<7}{counts[cls]:>8}  {share:5.1f}%")
    unseen = sorted(seen["test"] - seen["train"])
    if unseen:
        print(f"note: {len(unseen)} attack names appear only in the test file "
              f"(normal for NSL-KDD): {unseen}")
    for problem in all_problems:
        print("PROBLEM:", problem)
    print("OK" if not all_problems else f"{len(all_problems)} problem(s) found")
    return 1 if all_problems else 0


if __name__ == "__main__":
    sys.exit(main())
