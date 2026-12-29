"""Secondary result: which kind of incident is it, given only where and when.

No incident code, description, subcategory or resolution: those are recorded *about* the
crime and give the answer away. The minute of the timestamp is left out too: whether a time is
rounded to :00 or :30 reflects how the report was taken, not anything known in advance. Train on the past, test on the most recent 12 months.
"""
import json

import numpy as np
import pandas as pd
from sklearn.metrics import accuracy_score, f1_score, log_loss

from .config import PROCESSED, REPORTS, load

FEATURES = ["hour", "dow", "month", "day", "lat", "lon", "district_code"]


def add_features(df: pd.DataFrame, classes: list[str]) -> pd.DataFrame:
    """Calendar features plus the crime mix of the same cell over the previous 12 full months."""
    df = df.copy()
    t = df.time.dt
    df["hour"], df["dow"], df["month"], df["day"] = t.hour, t.dayofweek, t.month, t.day
    df["ym"] = t.to_period("M")
    counts = df.groupby(["cell", "ym", "group"]).size().unstack("group").reindex(columns=classes).fillna(0)
    months = pd.period_range(df.ym.min(), df.ym.max(), freq="M")
    full = pd.MultiIndex.from_product([counts.index.levels[0], months], names=["cell", "ym"])
    counts = counts.reindex(full).fillna(0)
    prior = counts.groupby(level="cell").transform(lambda s: s.shift(1).rolling(12, min_periods=1).sum())
    total = prior.sum(axis=1)
    mix = prior.div(total.where(total > 0), axis=0).add_prefix("mix_")
    mix["volume"] = total
    return df.join(mix, on=["cell", "ym"])


def metrics(y, P, classes) -> dict:
    top3 = np.argsort(-P, axis=1)[:, :3]
    conf, pred = P.max(1), P.argmax(1)
    bins = np.minimum((conf * 10).astype(int), 9)
    ece = sum(abs((pred[bins == b] == y[bins == b]).mean() - conf[bins == b].mean()) * (bins == b).mean()
              for b in range(10) if (bins == b).any())
    return {"accuracy": float(accuracy_score(y, pred)), "top3_accuracy": float((top3 == y[:, None]).any(1).mean()),
            "macro_f1": float(f1_score(y, pred, average="macro", labels=range(len(classes)), zero_division=0)),
            "log_loss": float(log_loss(y, P, labels=range(len(classes)))), "calibration_error": float(ece)}


def prepare_splits():
    """The one time-ordered split that every classifier shares."""
    df = pd.read_parquet(PROCESSED / "current.parquet").dropna(subset=["cell"])
    classes = sorted(df.group.unique())
    df = add_features(df, classes)
    districts = sorted(df.district.dropna().unique())
    df["district_code"] = pd.Categorical(df.district, categories=districts).codes
    df["y"] = pd.Categorical(df.group, categories=classes).codes
    cols = FEATURES + [f"mix_{c}" for c in classes] + ["volume"]

    end = df.time.max().normalize()
    test_from, valid_from = end - pd.DateOffset(months=12), end - pd.DateOffset(months=18)
    train_from = df.time.min() + pd.DateOffset(months=12)  # the first year has no history
    train = df[(df.time >= train_from) & (df.time < valid_from)]
    valid = df[(df.time >= valid_from) & (df.time < test_from)]
    test = df[df.time >= test_from]

    return df, classes, districts, cols, train, valid, test, test_from, end


def main() -> None:
    import lightgbm as lgb  # imported here: it must not share a process with PyTorch
    load()
    df, classes, districts, cols, train, valid, test, test_from, end = prepare_splits()
    params = dict(objective="multiclass", num_class=len(classes), learning_rate=0.03, num_leaves=31,
                  min_data_in_leaf=500, feature_fraction=0.8, lambda_l2=5.0, verbosity=-1, seed=0)
    dtrain = lgb.Dataset(train[cols], train.y)
    model = lgb.train(params, dtrain, 1500, valid_sets=[dtrain.create_valid(valid[cols], valid.y)],
                      callbacks=[lgb.early_stopping(50, verbose=False)])
    y = test.y.to_numpy()
    prior = np.bincount(train.y, minlength=len(classes)) / len(train)
    result = {
        "classes": classes, "train_rows": len(train), "test_rows": len(test),
        "test_from": str(test_from.date()), "test_to": str(end.date()), "trees": model.best_iteration,
        "scores": {"Always guess the common classes": metrics(y, np.tile(prior, (len(y), 1)), classes),
                   "LightGBM (where and when only)": metrics(y, model.predict(test[cols]), classes)},
    }
    gain = pd.Series(model.feature_importance("gain"), index=cols)
    result["importance"] = (gain / gain.sum()).sort_values(ascending=False).round(4).to_dict()

    REPORTS.mkdir(exist_ok=True)
    (REPORTS / "classify.json").write_text(json.dumps(result, indent=2))
    model.save_model(PROCESSED / "classifier.txt", num_iteration=model.best_iteration)
    # Latest crime mix per cell, for the app's what-if page.
    latest = df.sort_values("time").groupby("cell").tail(1)
    latest[["cell", "district_code", "lat", "lon", "volume"] + [f"mix_{c}" for c in classes]
           ].to_parquet(PROCESSED / "cell_profile.parquet", index=False)
    (PROCESSED / "classifier_meta.json").write_text(json.dumps(
        {"classes": classes, "columns": cols, "districts": districts}))
    print(pd.DataFrame(result["scores"]).T.to_string())
    print(pd.Series(result["importance"]).head(8))


if __name__ == "__main__":
    main()
