"""Turn the raw download into one clean table: one row per incident and crime group."""
import h3
import numpy as np
import pandas as pd

from .config import PROCESSED, RAW, load


def group_of(category: pd.Series, cfg: dict) -> pd.Series:
    """Map raw categories to forecast groups. Dropped (non-crime) categories become NaN."""
    cat = category.fillna("").str.strip().str.upper()
    lookup = {c: g for g, cats in cfg["groups"].items() for c in cats}
    out = cat.map(lookup).fillna("Other")
    return out.mask(cat.isin(cfg["drop"]))


def clean(raw: pd.DataFrame, columns: dict, cfg: dict) -> pd.DataFrame:
    c = columns
    text = raw[c["datetime"]] if c["datetime"] else raw[c["date"]].str[:10] + " " + raw[c["time"]]
    df = pd.DataFrame({
        "time": pd.to_datetime(text, format="mixed", errors="coerce"),
        "group": group_of(raw[c["category"]], cfg),
        "incident_id": raw[c["incident_id"]],
        "district": raw[c["district"]].str.strip().str.title(),
        "lat": pd.to_numeric(raw[c["lat"]], errors="coerce"),
        "lon": pd.to_numeric(raw[c["lon"]], errors="coerce"),
    }).dropna(subset=["time", "group"])
    # One incident has one row per offence code; count it once per group.
    df = df.sort_values(["time", "incident_id", "group"]).drop_duplicates(["incident_id", "group"])
    (lat0, lat1), (lon0, lon1) = cfg["bbox"]["lat"], cfg["bbox"]["lon"]
    inside = df.lat.between(lat0, lat1) & df.lon.between(lon0, lon1)
    df["cell"] = None
    res = cfg["h3_resolution"]
    df.loc[inside, "cell"] = [h3.latlng_to_cell(a, o, res) for a, o in zip(df.lat[inside], df.lon[inside])]
    df.loc[~inside, ["lat", "lon"]] = np.nan
    return df.reset_index(drop=True)


def main() -> None:
    cfg = load()
    PROCESSED.mkdir(parents=True, exist_ok=True)
    for src in cfg["sources"]:
        raw = pd.read_parquet(RAW / f"{src['name']}.parquet")
        df = clean(raw, src["columns"], cfg)
        df.to_parquet(PROCESSED / f"{src['name']}.parquet", index=False)
        print(f"{src['name']}: {len(raw):,} rows -> {len(df):,} incidents, "
              f"{df.cell.isna().mean():.1%} without a usable location")


if __name__ == "__main__":
    main()
