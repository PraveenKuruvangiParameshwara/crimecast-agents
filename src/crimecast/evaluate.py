"""Score every classifier on the same test year with one set of metrics."""
import json

import numpy as np
import pandas as pd
from scipy.optimize import minimize_scalar
from sklearn.metrics import (accuracy_score, average_precision_score, balanced_accuracy_score, confusion_matrix,
                             f1_score, matthews_corrcoef, precision_recall_fscore_support, roc_auc_score)

from .classify import prepare_splits
from .config import PROCESSED, REPORTS

NAMES = {"rf": "Random Forest", "knn": "K-Nearest Neighbours", "ann": "Neural network (ANN)",
         "tabnet": "TabNet", "lightgbm": "LightGBM"}


def temper(P, T):
    Q = np.clip(P, 1e-7, 1) ** (1 / T)
    return Q / Q.sum(1, keepdims=True)


def nll(P, y):
    return float(-np.log(np.clip(P[np.arange(len(y)), y], 1e-7, 1)).mean())


def ece(P, y, bins=15):
    conf, hit = P.max(1), P.argmax(1) == y
    b = np.minimum((conf * bins).astype(int), bins - 1)
    return float(sum(abs(hit[b == i].mean() - conf[b == i].mean()) * (b == i).mean()
                     for i in range(bins) if (b == i).any()))


def all_metrics(P, y, n):
    pred = P.argmax(1)
    rank = (P > P[np.arange(len(y)), y][:, None]).sum(1)
    onehot = np.eye(n)[y]
    return {
        "accuracy": float(accuracy_score(y, pred)),
        "balanced_accuracy": float(balanced_accuracy_score(y, pred)),
        "top2_accuracy": float((rank < 2).mean()), "top3_accuracy": float((rank < 3).mean()),
        "macro_f1": float(f1_score(y, pred, average="macro", zero_division=0)),
        "weighted_f1": float(f1_score(y, pred, average="weighted", zero_division=0)),
        "mcc": float(matthews_corrcoef(y, pred)),
        "roc_auc": float(roc_auc_score(y, P / P.sum(1, keepdims=True), multi_class="ovr", average="macro")),
        "pr_auc": float(average_precision_score(onehot, P, average="macro")),
        "log_loss": nll(P, y), "brier": float(((P - onehot) ** 2).sum(1).mean()), "ece": ece(P, y),
    }


def day_bootstrap(P, y, days, reps=1000):
    """95% interval for accuracy, resampling whole days because incidents cluster in time."""
    t = pd.DataFrame({"d": days, "hit": P.argmax(1) == y}).groupby("d").hit.agg(["sum", "size"]).to_numpy()
    idx = np.random.default_rng(0).integers(0, len(t), (reps, len(t)))
    acc = t[idx, 0].sum(1) / t[idx, 1].sum(1)
    return [float(np.quantile(acc, .025)), float(np.quantile(acc, .975))]


def main() -> None:
    _, classes, _, _, train, _, test, test_from, end = prepare_splits()
    n, days = len(classes), test.time.dt.date.to_numpy()
    y = test.y.to_numpy().astype(int)
    prior = np.bincount(train.y, minlength=n) / len(train)
    base = np.tile(prior, (len(y), 1))
    rows = [{"model": "Baseline: class frequencies", "settings": "-", **all_metrics(base, y, n),
             "accuracy_ci": day_bootstrap(base, y, days)}]
    detail = {}
    for key, label in NAMES.items():
        for variant in ("2023", "tuned"):
            f = PROCESSED / f"pred_{key}_{variant}.npz"
            if not f.exists():
                continue
            z = np.load(f)
            # Temperature is fitted on the validation window, then applied to the test year.
            T = minimize_scalar(lambda t: nll(temper(z["valid"], t), z["y_valid"]), bounds=(0.3, 5),
                                method="bounded").x
            P = temper(z["test"], T)
            assert (z["y_test"] == y).all(), f"{f.name} was made from different data; rerun it"
            rows.append({"model": label, "settings": variant, **all_metrics(P, y, n),
                         "accuracy_ci": day_bootstrap(P, y, days), "ece_before_calibration": ece(z["test"], y),
                         "temperature": float(T), "train_seconds": float(z["train_s"]),
                         "predict_seconds": float(z["predict_s"]), "params": json.loads(str(z["params"]))})
            pr, rc, f1, sup = precision_recall_fscore_support(y, P.argmax(1), labels=range(n), zero_division=0)
            detail[f"{label} ({variant})"] = {
                "confusion": confusion_matrix(y, P.argmax(1), labels=range(n)).tolist(),
                "per_class": {c: {"precision": float(a), "recall": float(b), "f1": float(d), "support": int(s)}
                              for c, a, b, d, s in zip(classes, pr, rc, f1, sup)}}
    out = {"classes": classes, "test_from": str(test_from.date()), "test_to": str(end.date()),
           "test_rows": len(y), "models": rows, "detail": detail}
    REPORTS.mkdir(exist_ok=True)
    (REPORTS / "models.json").write_text(json.dumps(out, indent=2))
    show = pd.DataFrame(rows).set_index(["model", "settings"])[
        ["accuracy", "balanced_accuracy", "top3_accuracy", "macro_f1", "mcc", "roc_auc", "log_loss", "ece"]]
    print(show.round(3).to_string())


if __name__ == "__main__":
    main()
