"""Run Chronos-2 in its own process.

PyTorch and LightGBM each bring an OpenMP runtime, and loading both in one process can hang
on macOS, so this module must not import LightGBM.

Usage: python -m crimecast.chronos_stage <counts.npy> <out.npy> <first_week>
Writes one forecast per week from first_week to one week past the end of the data.
"""
import sys

import numpy as np
import torch
from chronos import BaseChronosPipeline

CONTEXT = 156
LEVELS = [i / 20 for i in range(1, 20)]


def main(counts_file: str, out_file: str, first: str) -> None:
    counts = np.load(counts_file)
    pipe = BaseChronosPipeline.from_pretrained("amazon/chronos-2", device_map="cpu")
    out = []
    for t in range(int(first), len(counts) + 1):
        history = [torch.tensor(c, dtype=torch.float32) for c in counts[max(0, t - CONTEXT):t].T]
        q, _ = pipe.predict_quantiles(history, prediction_length=1, quantile_levels=LEVELS)
        out.append(np.stack([x.reshape(-1).numpy() for x in q]).clip(min=0))  # (series, levels)
        print(f"  Chronos-2 {t - int(first) + 1}/{len(counts) - int(first) + 1}", flush=True)
    np.save(out_file, np.array(out))


if __name__ == "__main__":
    main(*sys.argv[1:])
