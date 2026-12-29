"""Download the configured datasets from the city's open-data API."""
import io

import pandas as pd
import requests

from .config import RAW, load

PAGE = 200_000


def fetch(base: str, dataset: str, columns: list[str]) -> pd.DataFrame:
    pages, offset = [], 0
    while True:
        r = requests.get(f"{base}/{dataset}.csv", timeout=600, params={
            "$select": ",".join(columns), "$order": ":id", "$limit": PAGE, "$offset": offset})
        r.raise_for_status()
        page = pd.read_csv(io.BytesIO(r.content), dtype=str)
        pages.append(page)
        offset += len(page)
        print(f"  {dataset}: {offset:,} rows", flush=True)
        if len(page) < PAGE:
            return pd.concat(pages, ignore_index=True)


def main() -> None:
    cfg = load()
    RAW.mkdir(parents=True, exist_ok=True)
    for src in cfg["sources"]:
        cols = [c for c in src["columns"].values() if c]
        total = int(requests.get(f"{cfg['base_url']}/{src['dataset']}.json",
                                 params={"$select": "count(*)"}, timeout=60).json()[0]["count"])
        df = fetch(cfg["base_url"], src["dataset"], cols)
        if len(df) != total:
            raise RuntimeError(f"{src['name']}: got {len(df):,} rows, server reports {total:,}")
        df.to_parquet(RAW / f"{src['name']}.parquet", index=False)


if __name__ == "__main__":
    main()
