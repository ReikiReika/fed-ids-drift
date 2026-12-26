# Code guide

Read in this order: `data.py` -> `partition.py` -> `model.py` -> `federated.py` -> `metrics.py` -> `run_experiment.py`.
Data shapes: `x` is `(n_samples, n_features)` float32, `y` is `(n_samples,)` int class ids (0 normal, 1 dos, 2 probe, 3 r2l, 4 u2r).

## fedids/data.py
- `FEATURES`: the 41 NSL-KDD columns in file order. `CATEGORICAL` (protocol_type, service, flag) are one-hot encoded; the other 38 are standardised.
- `_ATTACK_FAMILIES` maps each attack name (neptune, satan, ...) to dos / probe / r2l / u2r. `_labels_to_ids` turns the label column into class ids and raises `ValueError` listing any name it does not know.
- `load_nsl_kdd(train_path, test_path)`: reads both files, fits the scaler and encoder on TRAIN only, applies them to test (no leakage), returns `x_train, y_train, x_test, y_test`.
- `make_synthetic()`: fake 5-class data with class priors 50/30/12/6/2 %. Only for tests.
- Debug: wrong feature count -> check the file has 43 columns and no header. `ValueError: Attack names not in...` -> add the name to `_ATTACK_FAMILIES`.

## fedids/partition.py
- `dirichlet_partition(y, n_clients, alpha, seed)`: for each class, draw shares from Dirichlet(alpha), cut that class's shuffled indices at those proportions, and give the pieces to the clients. Small alpha = each class concentrated on few clients. Retries until every client has at least `min_size` samples.
- `class_count_table(y, parts, n_classes)`: rows = clients, columns = classes. Print it to see how skewed a split is.
- Debug: `ValueError: No split with min_size...` -> raise alpha, use fewer clients, or lower `min_size`.

## fedids/model.py
- The model is a list `[W1, b1, W2, b2]`: input -> 64 ReLU units -> 5 scores.
- `forward` returns the scores and the intermediate values (`z1`, `h`) the backward pass needs.
- `loss_and_grads` computes mean cross-entropy and every gradient by hand: `probs - one_hot` at the output, then back through `W2`, the ReLU mask `z1 > 0`, and `W1`. `tests/test_model.py` checks this against finite differences.
- `num_bytes` = 4 bytes per parameter (float32). `param_distance` = Euclidean distance between two models.
- Debug: loss is NaN -> learning rate too high (try 0.01). Gradient test fails -> the backward pass has a bug; the test prints which entry.

## fedids/federated.py
- `local_train`: copies the model, runs mini-batch SGD for `epochs` passes over the client's data, returns the new model.
- `fedavg`: new model = sum over clients of (client_samples / total_samples) x client model.
- `run_federated`: each round, pick `clients_per_round` clients, train each from the current global model, record the drift (distance from each trained model to the global one), average, evaluate on the test set, count bytes. One history row per round.
- `run_centralized`: one model trained on all data pooled; the reference to compare against.
- Debug: accuracy stuck at the majority-class rate -> learning rate too small or too few rounds. Drift very large with alpha=0.1 is expected, not a bug.

## fedids/metrics.py
- `evaluate`: accuracy, macro-F1 (every class equal weight) and per-class recall. Use recall on r2l and u2r to see the rare attacks; accuracy alone hides them.

## fedids/check.py
- Run this on the real NSL-KDD files before any experiment: `python -m fedids.check data/KDDTrain+.txt data/KDDTest+.txt`.
- `check_file` reads one file and returns (problems, class counts, attack names). It checks 43 columns, missing values in the 41 features, and that every attack name has a family in `fedids/data.py`.
- `main` prints rows and class counts per file, lists attack names that appear only in the test file (normal for NSL-KDD), and exits with 1 if any problem was found.
- Debug: "attack names with no family" -> add the names to `_ATTACK_FAMILIES` in `fedids/data.py`. "columns, expected 43" -> wrong file, or a header row was added.

## run_experiment.py
- Parses arguments, loads data, then for each `alpha` and `seed`: partition, run FedAvg, save `results/fedavg_alpha<a>_seed<s>.json` (every round) and a row for `results/summary.csv` (final round).
- It prints the class-count table for the first seed so you can see the split.
- `--centralized` also trains the pooled reference. `--clients-per-round` below `--clients` makes only some clients train each round.

## Tests (python -m pytest)
- `test_partition.py`: every sample used once, minimum size respected, same seed gives same split, small alpha is more skewed, counts add up.
- `test_model.py`: softmax is stable, gradients match finite differences, byte count and distance are right.
- `test_federated.py`: FedAvg weights correctly, training learns on synthetic data, communication bytes match the formula.
- `test_data.py`: the loader works on small files in the real NSL-KDD format (the real files are not in the repo), and unknown attack names fail loudly.
- `test_check.py`: the checker passes good files, reports a wrong column count, and reports an attack name with no family.
