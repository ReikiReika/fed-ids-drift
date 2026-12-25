# Data

Download NSL-KDD (the "+" versions) and put these two files here:

- `KDDTrain+.txt`
- `KDDTest+.txt`

They are plain comma-separated text with no header row (41 features, an attack label, a difficulty score).
The files are not committed to this repository (see `.gitignore`).

Run:

```
python run_experiment.py --data nsl-kdd --train-path data/KDDTrain+.txt --test-path data/KDDTest+.txt
```
