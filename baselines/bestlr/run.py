"""Best-LR with per-attempt KC tags and validation-only regularization selection."""
import argparse
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
import json
from pathlib import Path
import sys

import numpy as np
from scipy import sparse
from scipy.special import expit
from sklearn.linear_model import LogisticRegression
from threadpoolctl import threadpool_limits

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.path.insert(0, str(ROOT))
from prepare import DATA, sha
from score import metrics, score_archive, summarize

RUN = HERE / "runs"
C_VALUES = (0.03, 0.1, 0.3, 1.0, 3.0, 10.0)


def encode(data, n_items, n_skills):
    """CSR columns: item identity, KC indicators, KC attempts/wins, four shared counts."""
    cols, values, ptr = [], [], [0]
    width = n_items + 3 * n_skills + 4
    y = data["y"]
    for questions, concepts, answers in zip(data["q"], data["c"], y):
        item_n, item_w, skill_n, skill_w = (Counter() for _ in range(4))
        wins = 0
        for t in range(np.count_nonzero(answers >= 0)):
            item = int(questions[t]) - 1
            skills = [int(k) - 1 for k in concepts[t] if k]
            if t:
                cols.append(item)
                values.append(1)
                for k in skills:
                    cols.extend([n_items + k, n_items + n_skills + k, n_items + 2 * n_skills + k])
                    values.extend([1, np.log1p(skill_n[k]), np.log1p(skill_w[k])])
                cols.extend(range(width - 4, width))
                values.extend(np.log1p([item_n[item], item_w[item], t, wins]))
                ptr.append(len(cols))
            outcome = int(answers[t])
            item_n[item] += 1
            item_w[item] += outcome
            for k in skills:
                skill_n[k] += 1
                skill_w[k] += outcome
            wins += outcome
    mask = y[:, 1:] >= 0
    X = sparse.csr_matrix((values, cols, ptr), shape=(int(mask.sum()), width), dtype=np.float64)
    X.eliminate_zeros()
    return X, y[:, 1:][mask], np.repeat(data["fold"], mask.sum(axis=1)), mask


def load_split(name):
    meta = json.loads((DATA / "meta.json").read_text())
    path = DATA / f"{name}.npz"
    if sha(path) != meta[name]["sha256"]:
        raise ValueError(f"Unexpected {name} input")
    with np.load(path) as data:
        return encode(data, meta["n_questions"], meta["n_concepts"])


def train_fold(fold, X, y, folds):
    folder = RUN / f"fold-{fold}"
    folder.mkdir(exist_ok=True, parents=True)
    train, valid = folds != fold, folds == fold
    x_train, x_valid = X[train], X[valid]
    model = LogisticRegression(solver="newton-cg", max_iter=200, tol=1e-7, warm_start=True)
    summaries = []
    with threadpool_limits(1):
        for i, c in enumerate(C_VALUES):
            model.set_params(C=c)
            model.fit(x_train, y[train])
            if model.n_iter_[0] == model.max_iter:
                raise RuntimeError("Optimizer hit iteration limit")
            path = folder / f"config-{i}.npz"
            np.savez_compressed(path, coef=model.coef_[0], intercept=model.intercept_[0])
            pred = model.predict_proba(x_valid)[:, 1]
            summaries.append({"C": c, "metrics": metrics(y[valid], pred),
                              "iterations": int(model.n_iter_[0]), "sha256": sha(path)})
    return summaries


def train(jobs):
    X, y, folds, _ = load_split("dev")
    with ProcessPoolExecutor(max_workers=jobs) as pool:
        runs = [pool.submit(train_fold, fold, X, y, folds) for fold in range(5)]
        fold_results = [future.result() for future in runs]
    choices = [summarize([fold[i]["metrics"] for fold in fold_results]) for i in range(len(C_VALUES))]
    best = int(np.argmax([choice["auc"] for choice in choices]))
    selection = {"dev_sha256": sha(DATA / "dev.npz"), "code_sha256": sha(Path(__file__)),
                 "candidates": C_VALUES, "validation_by_C": choices, "fold_details": fold_results,
                 "best_index": best, "best_C": C_VALUES[best]}
    (RUN / "selection.json").write_text(json.dumps(selection, indent=2) + "\n")
    print("Best validation C, AUC:", C_VALUES[best], choices[best]["auc"])


def test():
    selected = json.loads((RUN / "selection.json").read_text())
    if selected["dev_sha256"] != sha(DATA / "dev.npz") or selected["code_sha256"] != sha(Path(__file__)):
        raise ValueError("Training inputs or code differ from selection")
    index = selected["best_index"]
    models = []
    for fold in range(5):
        path = RUN / f"fold-{fold}/config-{index}.npz"
        if sha(path) != selected["fold_details"][fold][index]["sha256"]:
            raise ValueError("Selected coefficient archive mismatch")
        with np.load(path) as saved:
            models.append((saved["coef"], float(saved["intercept"])))
    X, _, _, mask = load_split("test")
    p = np.full((5, *mask.shape), np.nan)
    for fold, (coef, intercept) in enumerate(models):
        p[fold, mask] = expit(X @ coef + intercept)
    path = RUN / "test_predictions.npz"
    np.savez_compressed(path, p=p)
    selected.update(test=score_archive(DATA / "test.npz", path), test_sha256=sha(DATA / "test.npz"),
                    predictions_sha256=sha(path))
    (RUN / "result.json").write_text(json.dumps(selected, indent=2) + "\n")
    print("Test AUC:", selected["test"]["auc"])


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("mode", choices=["train", "test"])
    ap.add_argument("--jobs", type=int, default=5)
    args = ap.parse_args()
    if args.mode == "train":
        train(args.jobs)
    else:
        test()
