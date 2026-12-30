"""Weekly plain-English briefing, built from the results, with a check that every number is real."""
import re

from . import tools


def build() -> dict:
    """Return {"text", "facts"}. Each number in the text is formatted from `facts`; nothing is free-written."""
    s, hot = tools.forecast_summary(), tools.hotspots(top=3)
    rng = tools.citywide_interval(0.8)
    total = rng["next_week_forecast"]
    gain = 100 * (s["baseline_mae"] - s["model_mae"]) / s["baseline_mae"]
    lines = [
        f"Forecast for the week {s['forecast_week'].replace('/', ' to ')}: about {total:,.0f} reported incidents "
        f"across {s['cells']} map cells (80% range {rng['range'][0]:,.0f} to {rng['range'][1]:,.0f}).",
        "Busiest cells: " + "; ".join(
            f"({h['lat']:.4f}, {h['lon']:.4f}) expects {h['expected']:.1f} against a usual {h['usual']:.1f}"
            for h in hot) + ".",
        f"Model {s['served_model']} has mean absolute error {s['model_mae']:.3f} per cell and group on the test year, "
        f"{gain:.1f}% better than the {s['best_baseline'].lower()} ({s['baseline_mae']:.3f}); small gains like this "
        "are often within chance, so treat hotspots as a guide, not a certainty.",
        "These are reported incidents, not all crime, and say nothing about who offends.",
    ]
    facts = {"total": total, "lo": rng["range"][0], "hi": rng["range"][1], "cells": s["cells"],
             "mae": s["model_mae"], "base_mae": s["baseline_mae"], "gain": gain, "week": s["forecast_week"]}
    for h in hot:
        facts.update({f"lat{h['cell']}": h["lat"], f"lon{h['cell']}": h["lon"],
                      f"e{h['cell']}": h["expected"], f"u{h['cell']}": h["usual"]})
    return {"text": "\n".join(lines), "facts": facts}


_NUM = re.compile(r"\d[\d,]*\.?\d*")


def _forms(v) -> set[str]:
    if isinstance(v, str):
        return set(_NUM.findall(v))
    out = set()
    for fmt in ("{:,.0f}", "{:.0f}", "{:.1f}", "{:.2f}", "{:.3f}", "{:.4f}"):
        out.add(fmt.format(abs(v)))
    return out


def verify(text: str, facts: dict) -> dict:
    """Every number in the text must be a formatted form of a known fact. Returns the strays."""
    allowed = set().union(*(_forms(v) for v in facts.values()))
    allowed |= {"80"}  # the stated interval level
    strays = [n.rstrip(".,") for n in _NUM.findall(text) if n.rstrip(".,") not in allowed]
    return {"ok": not strays, "unsupported_numbers": strays}
