"""The 2023 study's classifiers, rebuilt without leaked inputs, then tuned.

Each model is run twice on the same time-ordered split:
  2023  - the study's settings and inputs (minus the incident code)
  tuned - settings searched with Optuna on the validation window, with the richer inputs
The test year is never used to choose anything. One model per process, because PyTorch and
LightGBM cannot safely share one on macOS.

Usage: python -m crimecast.zoo <rf|knn|ann|tabnet|lightgbm> [--trials N]
"""
import argparse
import json
import time

import numpy as np
from sklearn.preprocessing import StandardScaler

from .classify import prepare_splits
from .config import PROCESSED

SEARCH_ROWS = 120_000  # tuning uses a sample; the winner is refitted on all training rows
OLD_INPUTS = ["year", "week", "month", "day", "dow", "hour", "timeofday", "lon", "lat", "district_code"]


def log_loss_of(P, y):
    return float(-np.log(np.clip(P[np.arange(len(y)), y], 1e-7, 1)).mean())


def full_proba(model, X, n_classes):
    P = np.zeros((len(X), n_classes), dtype=np.float32)
    P[:, model.classes_.astype(int)] = model.predict_proba(X)
    return P


def rf(p, X, y, Xv, yv, n):
    from sklearn.ensemble import RandomForestClassifier
    m = RandomForestClassifier(n_jobs=-1, random_state=0, **p).fit(X, y)
    return lambda Z: full_proba(m, Z, n)


def knn(p, X, y, Xv, yv, n):
    from sklearn.neighbors import KNeighborsClassifier
    p = dict(p)
    sc = StandardScaler().fit(X) if p.pop("scale") else None
    tf = sc.transform if sc else (lambda Z: Z)
    m = KNeighborsClassifier(n_jobs=-1, **p).fit(tf(X), y)

    def predict(Z):
        # Laplace smoothing, so that no class gets probability exactly zero.
        k = m.n_neighbors
        return (full_proba(m, tf(Z), n) * k + 0.5) / (k + 0.5 * n)
    return predict


def ann(p, X, y, Xv, yv, n):
    import torch
    from torch import nn
    torch.manual_seed(0)
    sc = StandardScaler().fit(X)  # fitted on training rows only
    T = lambda Z: torch.tensor(sc.transform(Z), dtype=torch.float32)
    A, B, V = T(X), torch.tensor(y, dtype=torch.long), T(Xv)
    widths, layers, last = p["layers"], [], X.shape[1]
    for w in widths:
        layers += [nn.Linear(last, w), nn.ReLU(), nn.Dropout(p["dropout"])]
        last = w
    net = nn.Sequential(*layers, nn.Linear(last, n))
    opt = torch.optim.AdamW(net.parameters(), lr=p["lr"], weight_decay=p["weight_decay"])

    def proba(Z):
        net.eval()
        with torch.no_grad():
            return torch.softmax(net(Z), 1).numpy()
    best, best_state, bad = np.inf, None, 0
    for _ in range(p["epochs"]):
        net.train()
        for idx in torch.randperm(len(A)).split(p["batch"]):
            opt.zero_grad()
            nn.functional.cross_entropy(net(A[idx]), B[idx]).backward()
            opt.step()
        loss = log_loss_of(proba(V), yv)
        if loss < best - 1e-4:
            best, bad = loss, 0
            best_state = {k: v.clone() for k, v in net.state_dict().items()}
        else:
            bad += 1
            if p["early_stop"] and bad >= 4:
                break
    if p["early_stop"]:
        net.load_state_dict(best_state)
    return lambda Z: proba(T(Z))


def tabnet(p, X, y, Xv, yv, n):
    import torch
    from pytorch_tabnet.augmentations import ClassificationSMOTE
    from pytorch_tabnet.tab_model import TabNetClassifier
    p = dict(p)
    lr, epochs, batch, smote = p.pop("lr"), p.pop("epochs"), p.pop("batch"), p.pop("smote")
    sc = StandardScaler().fit(X)
    tf = lambda Z: sc.transform(Z).astype(np.float32)
    m = TabNetClassifier(optimizer_fn=torch.optim.Adam, optimizer_params=dict(lr=lr), seed=0, verbose=0,
                         scheduler_fn=torch.optim.lr_scheduler.StepLR,
                         scheduler_params={"gamma": 0.95, "step_size": 20}, **p)
    m.fit(tf(X), y, eval_set=[(tf(Xv), yv)], eval_metric=["logloss"], max_epochs=epochs, patience=8,
          batch_size=batch, virtual_batch_size=max(128, batch // 8),
          augmentations=ClassificationSMOTE(p=0.2) if smote else None)

    def predict(Z):
        P = np.zeros((len(Z), n), dtype=np.float32)
        P[:, m.classes_.astype(int)] = m.predict_proba(tf(Z))
        return P
    return predict


def lightgbm(p, X, y, Xv, yv, n):
    import lightgbm as lgb
    d = lgb.Dataset(X, y)
    m = lgb.train(dict(objective="multiclass", num_class=n, verbosity=-1, seed=0, **p), d, 1500,
                  valid_sets=[d.create_valid(Xv, yv)], callbacks=[lgb.early_stopping(40, verbose=False)])
    return m.predict


ORIGINAL = {
    "rf": dict(criterion="entropy", max_depth=10, n_estimators=50),
    "knn": dict(n_neighbors=100, scale=False),
    "ann": dict(layers=[121, 76], dropout=0.2, lr=0.01, weight_decay=0.0, batch=32, epochs=10, early_stop=False),
    "tabnet": dict(n_d=64, n_a=64, n_steps=5, gamma=1.5, n_independent=2, n_shared=2, lambda_sparse=1e-4,
                   momentum=0.3, clip_value=2.0, epsilon=1e-15, lr=0.02, epochs=40, batch=10000, smote=True),
}


def space(name, t):
    if name == "rf":
        return dict(criterion=t.suggest_categorical("criterion", ["entropy", "gini"]),
                    max_depth=t.suggest_int("max_depth", 8, 22), n_estimators=150,
                    min_samples_leaf=t.suggest_int("min_samples_leaf", 5, 200, log=True),
                    max_features=t.suggest_float("max_features", 0.2, 0.8))
    if name == "knn":
        return dict(n_neighbors=t.suggest_int("n_neighbors", 25, 600, log=True), scale=True,
                    weights=t.suggest_categorical("weights", ["uniform", "distance"]),
                    p=t.suggest_categorical("p", [1, 2]))
    if name == "ann":
        width = t.suggest_categorical("width", [64, 128, 256])
        return dict(layers=[width] * t.suggest_int("depth", 2, 3), dropout=t.suggest_float("dropout", 0, 0.4),
                    lr=t.suggest_float("lr", 3e-4, 5e-3, log=True), batch=1024, epochs=30, early_stop=True,
                    weight_decay=t.suggest_float("weight_decay", 1e-6, 1e-2, log=True))
    if name == "tabnet":
        width = t.suggest_categorical("width", [8, 16, 32])
        return dict(n_d=width, n_a=width, n_steps=t.suggest_int("n_steps", 3, 5),
                    gamma=t.suggest_float("gamma", 1.0, 1.8), lambda_sparse=1e-4,
                    lr=t.suggest_float("lr", 5e-3, 3e-2, log=True), epochs=30, batch=2048, smote=False)
    return dict(learning_rate=t.suggest_float("learning_rate", 0.01, 0.1, log=True),
                num_leaves=t.suggest_int("num_leaves", 15, 127, log=True),
                min_data_in_leaf=t.suggest_int("min_data_in_leaf", 100, 2000, log=True),
                feature_fraction=t.suggest_float("feature_fraction", 0.5, 1.0),
                lambda_l2=t.suggest_float("lambda_l2", 0.1, 20, log=True))


def main() -> None:
    import optuna
    ap = argparse.ArgumentParser()
    ap.add_argument("model", choices=["rf", "knn", "ann", "tabnet", "lightgbm"])
    ap.add_argument("--trials", type=int, default=20)
    args = ap.parse_args()
    name = args.model
    _, classes, _, cols, train, valid, test, _, _ = prepare_splits()
    n = len(classes)

    def arrays(columns):
        out = []
        for part in (train, valid, test):
            part = part.assign(year=part.time.dt.year, week=part.time.dt.isocalendar().week.astype(int),
                               timeofday=part.hour // 6)
            X = part[columns].to_numpy(np.float32)
            # An area with no incidents in the previous 12 months has no crime mix. Trees accept the
            # gap; the other three cannot, so for them it is zero ("nothing recorded").
            if name in ("knn", "ann", "tabnet"):
                X = np.nan_to_num(X)
            out.append(X)
        return out
    y, yv, yt = (part.y.to_numpy().astype(int) for part in (train, valid, test))
    fit = globals()[name]

    def run(variant, params, columns):
        X, Xv, Xt = arrays(columns)
        start = time.time()
        predict = fit(params, X, y, Xv, yv, n)
        trained = time.time() - start
        Pv = predict(Xv)
        start = time.time()
        Pt = predict(Xt)
        np.savez_compressed(PROCESSED / f"pred_{name}_{variant}.npz", valid=Pv, test=Pt, y_valid=yv,
                            y_test=yt, train_s=trained, predict_s=time.time() - start,
                            params=json.dumps(params))
        print(f"{name} {variant}: valid log loss {log_loss_of(Pv, yv):.4f}, trained in {trained:.0f}s", flush=True)

    if name in ORIGINAL:
        run("2023", ORIGINAL[name], OLD_INPUTS)

    X, Xv, _ = arrays(cols)
    pick = np.random.default_rng(0).choice(len(X), min(SEARCH_ROWS, len(X)), replace=False)
    vpick = np.random.default_rng(1).choice(len(Xv), min(30_000, len(Xv)), replace=False)

    def objective(trial):
        params = space(name, trial)
        trial.set_user_attr("params", params)
        predict = fit(params, X[pick], y[pick], Xv[vpick], yv[vpick], n)
        loss = log_loss_of(predict(Xv[vpick]), yv[vpick])
        print(f"  trial {trial.number}: {loss:.4f}", flush=True)
        return loss

    optuna.logging.set_verbosity(optuna.logging.WARNING)
    study = optuna.create_study(sampler=optuna.samplers.TPESampler(seed=0))
    study.optimize(objective, n_trials=args.trials)
    run("tuned", study.best_trial.user_attrs["params"], cols)


if __name__ == "__main__":
    main()
