"""Can a phone tell what a person it has never met is doing?

Reads the UCI smartphone data, compares models with cross-validation that keeps each person in one fold, then scores the
chosen model and three reference models on nine people who were held back. Writes results/results.json and the charts.
"""
import argparse
import hashlib
import io
import json
import time
import zipfile
from pathlib import Path

import matplotlib
import numpy as np
from sklearn.base import clone
from sklearn.dummy import DummyClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import confusion_matrix, f1_score
from sklearn.model_selection import GroupKFold, StratifiedKFold, cross_val_score
from sklearn.neural_network import MLPClassifier
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

HERE = Path(__file__).parent
RESULTS = HERE / "results"
SHA256 = "c00b803081a5c797cd5e4b83700a9810b38d53d9d84e01917e090e1fdbc81031"
SEED = 42
ACTIVITIES = ["Walking", "Upstairs", "Downstairs", "Sitting", "Standing", "Lying"]


def load(archive: Path):
    """The 561 ready-made features, the activity and the person for the published train and test people."""
    raw = archive.read_bytes()
    if hashlib.sha256(raw).hexdigest() != SHA256:
        raise SystemExit(f"{archive} is not the file this analysis was written for. See README.md.")
    outer = zipfile.ZipFile(io.BytesIO(raw))
    inner = zipfile.ZipFile(io.BytesIO(outer.read("UCI HAR Dataset.zip")))

    def table(name, kind=float):
        return np.loadtxt(io.BytesIO(inner.read(f"UCI HAR Dataset/{name}")), dtype=kind)

    return {
        part: (table(f"{part}/X_{part}.txt"), table(f"{part}/y_{part}.txt", int) - 1, table(f"{part}/subject_{part}.txt", int))
        for part in ("train", "test")
    }


def candidates():
    def scaled(model):
        return make_pipeline(StandardScaler(), model)

    models = {"Most common activity": DummyClassifier()}
    models["Random forest, defaults"] = RandomForestClassifier(random_state=SEED)
    models["Neural network, defaults"] = scaled(MLPClassifier(max_iter=300, random_state=SEED))
    for share in (0.02, 0.1):
        models[f"Random forest, {share:.0%} of features a split"] = RandomForestClassifier(300, max_features=share, random_state=SEED)
    for alpha in (1, 10):
        models[f"Neural network, alpha {alpha}"] = scaled(MLPClassifier(alpha=alpha, max_iter=300, early_stopping=True, random_state=SEED))
    for c in (0.001, 0.01, 0.1):
        models[f"Logistic regression, C {c}"] = scaled(LogisticRegression(C=c, max_iter=2000))
    for c in (1, 10):
        models[f"Support vector machine, C {c}"] = scaled(SVC(C=c))
    return models


def people_interval(right, person, repeats=5000):
    """95% range for accuracy when other people might have been picked: resamples people, not windows."""
    rng = np.random.default_rng(SEED)
    each = [right[person == p] for p in np.unique(person)]
    means = [np.concatenate([each[i] for i in rng.integers(len(each), size=len(each))]).mean() for _ in range(repeats)]
    return [round(float(v), 4) for v in np.percentile(means, [2.5, 97.5])]


def draw(matrix, per_person, gap):
    plt.rcParams.update({"font.size": 11, "axes.spines.top": False, "axes.spines.right": False, "figure.dpi": 150})

    fig, ax = plt.subplots(figsize=(6.4, 5.4))
    share = matrix / matrix.sum(axis=1, keepdims=True)
    ax.imshow(share, cmap="Blues", vmin=0, vmax=1)
    for i, row in enumerate(matrix):
        for j, n in enumerate(row):
            if n:
                ax.text(j, i, n, ha="center", va="center", color="white" if share[i, j] > 0.5 else "black")
    ax.set(xticks=range(6), yticks=range(6), xlabel="Model said", ylabel="Person was", title="Sitting and standing get mixed up")
    ax.set_xticklabels(ACTIVITIES, rotation=30, ha="right")
    ax.set_yticklabels(ACTIVITIES)
    ax.spines[:].set_visible(False)
    fig.savefig(RESULTS / "confusion.png", bbox_inches="tight")

    fig, ax = plt.subplots(figsize=(6.4, 3.4))
    order = sorted(per_person, key=per_person.get)
    bars = ax.barh([f"Person {p}" for p in order], [100 * per_person[p] for p in order], color="#2b6cb0")
    ax.bar_label(bars, fmt="%.0f%%", padding=3)
    ax.set(xlim=(0, 108), xlabel="Windows labelled correctly", title="The nine people held back")
    fig.savefig(RESULTS / "people.png", bbox_inches="tight")

    fig, ax = plt.subplots(figsize=(6.4, 2.8))
    names = list(gap)
    y = np.arange(len(names))
    for offset, key, colour, label in ((-0.2, "mixed", "#a0aec0", "People mixed across folds"), (0.2, "by_person", "#2b6cb0", "New people in each fold")):
        bars = ax.barh(y + offset, [100 * gap[n][key] for n in names], 0.38, color=colour, label=label)
        ax.bar_label(bars, fmt="%.1f%%", padding=3)
    ax.set(yticks=y, xlim=(0, 118), xlabel="Accuracy in cross-validation", title="Mixing people makes a model look better than it is")
    ax.set_yticklabels(names)
    ax.invert_yaxis()
    ax.legend(loc="upper center", bbox_to_anchor=(0.45, -0.28), ncols=2, frameon=False)
    fig.savefig(RESULTS / "leak.png", bbox_inches="tight")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("archive", type=Path, nargs="?", default=HERE / "data" / "har.zip")
    parser.add_argument("--jobs", type=int, default=5, help="folds to run at once")
    options = parser.parse_args()
    RESULTS.mkdir(exist_ok=True)

    parts = load(options.archive)
    x, y, person = parts["train"]
    x_test, y_test, person_test = parts["test"]
    assert not set(person) & set(person_test), "somebody is in both parts"

    models = candidates()
    by_person = GroupKFold(5)
    scores = {}
    for name, model in models.items():
        started = time.time()
        folds = cross_val_score(model, x, y, groups=person, cv=by_person, n_jobs=options.jobs)
        scores[name] = {"mean": round(folds.mean(), 4), "lowest": round(folds.min(), 4), "highest": round(folds.max(), 4)}
        print(f"{name:45} {folds.mean():.4f}  ({time.time() - started:.0f} s)", flush=True)
    chosen = max(scores, key=lambda name: scores[name]["mean"])

    gap = {}
    for name in ("Random forest, defaults", "Neural network, defaults", chosen):
        mixed = cross_val_score(models[name], x, y, cv=StratifiedKFold(5, shuffle=True, random_state=SEED), n_jobs=options.jobs)
        gap[name] = {"mixed": round(mixed.mean(), 4), "by_person": scores[name]["mean"]}

    def test(name):
        said = clone(models[name]).fit(x, y).predict(x_test)
        right = said == y_test
        return said, {
            "accuracy": round(float(right.mean()), 4),
            "right": int(right.sum()),
            "windows": len(right),
            "range_95": people_interval(right, person_test),
            "macro_f1": round(f1_score(y_test, said, average="macro"), 4),
        }

    said, final = test(chosen)
    matrix = confusion_matrix(y_test, said)
    per_person = {int(p): round(float((said == y_test)[person_test == p].mean()), 4) for p in np.unique(person_test)}
    results = {
        "windows": {"train": len(y), "test": len(y_test)},
        "people": {"train": len(set(person)), "test": len(set(person_test))},
        "cross_validation": scores,
        "chosen": chosen,
        "test": {chosen: final, **{name: test(name)[1] for name in ("Most common activity", "Random forest, defaults", "Neural network, defaults")}},
        "leak": gap,
        "errors": int(matrix.sum() - matrix.trace()),
        "sitting_standing_errors": int(matrix[3, 4] + matrix[4, 3]),
        "per_person": per_person,
        "confusion": matrix.tolist(),
    }
    (RESULTS / "results.json").write_text(json.dumps(results, indent=2) + "\n", encoding="utf-8")
    draw(matrix, per_person, gap)
    print(json.dumps({k: results[k] for k in ("chosen", "test", "leak", "errors", "sitting_standing_errors", "per_person")}, indent=2))


if __name__ == "__main__":
    main()
