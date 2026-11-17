#!/usr/bin/env python
"""Stage 20 - post-hoc temperature scaling of the Experiment A neural networks (calibration only).

    python scripts/20_temperature_scaling.py                    # all seasons
    python scripts/20_temperature_scaling.py --seasons cool

* One temperature T per run, fitted on the VALIDATION split by minimising the NLL of softmax(z / T)
  (Guo et al. 2017). Dividing all logits by the same T > 0 keeps their order, so predicted classes,
  OA, macro-F1, confusion matrices and maps are unchanged; only the probabilities change.
* T is applied unchanged to the TEST split, which is read only for reporting (nothing is selected on it).
* best.pt is the checkpoint used everywhere (best validation macro-F1). last.pt (the stopping epoch) is
  also scored on validation, raw and with its own T, to show how much of the rise in validation loss
  between the two epochs is over-confidence that a single temperature removes.
* Random Forest has no logits and is not scaled.
* Metrics: NLL (= validation loss), ECE (15 equal-width confidence bins), Brier score, OA, Corn NLL.
  Written to outputs/diagnostics/calibration/{temperature_scaling.csv,temperatures.json,report.md}.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np
import pandas as pd

from src.common.config import ensure_dir, load_config, resolve
from src.common.logging_utils import get_logger
from src.features.store import ProcessedStore

OUT = "outputs/diagnostics/calibration"


def _log_softmax(z: np.ndarray) -> np.ndarray:
    z = z - z.max(1, keepdims=True)
    return z - np.log(np.exp(z).sum(1, keepdims=True))


def nll(z: np.ndarray, y: np.ndarray, T: float = 1.0) -> float:
    return float(-_log_softmax(z / T)[np.arange(len(y)), y].mean())


def fit_temperature(z: np.ndarray, y: np.ndarray) -> float:
    from scipy.optimize import minimize_scalar

    r = minimize_scalar(lambda lt: nll(z, y, float(np.exp(lt))), bounds=(np.log(0.05), np.log(20.0)), method="bounded",
                        options={"xatol": 1e-4})
    return float(np.exp(r.x))


def scores(z: np.ndarray, y: np.ndarray, T: float, corn: int | None, bins: int = 15) -> dict:
    lp = _log_softmax(z / T)
    p = np.exp(lp)
    conf, pred = p.max(1), p.argmax(1)
    hit = pred == y
    edges = np.linspace(0, 1, bins + 1)
    k = np.clip(np.digitize(conf, edges[1:-1]), 0, bins - 1)
    ece = sum(abs(hit[k == b].mean() - conf[k == b].mean()) * (k == b).mean() for b in range(bins) if (k == b).any())
    onehot = np.eye(z.shape[1])[y]
    nll_i = -lp[np.arange(len(y)), y]
    return {"nll": float(nll_i.mean()), "ece": float(ece), "brier": float(((p - onehot) ** 2).sum(1).mean()),
            "oa": float(hit.mean()), "mean_conf": float(conf.mean()),
            "nll_corn": float(nll_i[y == corn].mean()) if corn is not None and (y == corn).any() else np.nan}


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--seasons", nargs="+", default=["cool", "hot", "wet"])
    args = ap.parse_args()

    import torch

    from src.evaluation.loader import load_predictor

    cfg = load_config()
    log = get_logger("20_temperature_scaling", per_host=True)
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    res = pd.concat([pd.read_csv(f) for f in sorted(resolve("outputs/results").glob("runs*.csv"))], ignore_index=True)
    res = res[(res.experiment == "A") & res.season.isin(args.seasons) & (res.model != "random_forest")]
    res = res[[(resolve(d) / "best.pt").exists() for d in res.run_dir]].drop_duplicates("run_id", keep="last")
    out = ensure_dir(OUT)
    rows, temps = [], {}
    for (season, T_use), grp in res.groupby(["season", "T_use"]):
        store = ProcessedStore(season, cfg["preprocessing"]["smoothing"], log=log.info)
        store.ensure(int(T_use), splits=("train", "val", "test"))
        corn = store.class_names.index("Corn")
        data = {}
        for sp in ("val", "test"):
            X, D = store.processed(int(T_use), sp)
            data[sp] = (np.asarray(X), D, store.labels(sp))
        log.info(f"{season} T={T_use}: {len(grp)} models, val {len(data['val'][2]):,} test {len(data['test'][2]):,}")
        for _, row in grp.iterrows():
            r0 = {"run_id": row["run_id"], "model": row["model"], "season": season,
                  "model_variant": row.get("model_variant") if row.get("model_variant") == row.get("model_variant") else ""}
            fits = {}
            for ck in ("best.pt", "last.pt"):
                if not (resolve(row["run_dir"]) / ck).exists():
                    continue
                predict, spec = load_predictor(row, cfg, len(store.class_names), dev, checkpoint=ck, logits=True)
                splits = ("val", "test") if ck == "best.pt" else ("val",)
                z = {sp: predict(data[sp][0], data[sp][1]) for sp in splits}
                Tfit = fit_temperature(z["val"], data["val"][2])
                fits[ck] = Tfit
                for sp in splits:
                    raw, cal = scores(z[sp], data[sp][2], 1.0, corn), scores(z[sp], data[sp][2], Tfit, corn)
                    assert abs(raw["oa"] - cal["oa"]) < 1e-9          # temperature never changes a prediction
                    rows.append({**r0, "checkpoint": ck, "epoch": spec.get("checkpoint_epoch"), "split": sp, "T": Tfit,
                                 **{f"{k}_raw": v for k, v in raw.items()},
                                 **{f"{k}_cal": v for k, v in cal.items() if k != "oa"}})
                    log.info(f"{row['run_id']} {ck} {sp}: T={Tfit:.3f} NLL {raw['nll']:.4f} -> {cal['nll']:.4f} "
                             f"ECE {raw['ece']:.4f} -> {cal['ece']:.4f}")
            temps[row["run_id"]] = {"T_best": fits.get("best.pt"), "T_last": fits.get("last.pt")}
            torch.cuda.empty_cache()
        del data
    tab = pd.DataFrame(rows)
    tab.to_csv(out / "temperature_scaling.csv", index=False)
    (out / "temperatures.json").write_text(json.dumps(temps, indent=1))
    write_report(tab, out)
    log.info(f"-> {out}")


def write_report(tab: pd.DataFrame, out: Path) -> None:
    b = tab[tab.checkpoint == "best.pt"]
    lines = ["# Temperature scaling - Experiment A neural networks", "",
             "T fitted on VALIDATION (best.pt); test scored once with that T. Predictions unchanged (OA identical).", ""]
    for sp in ("val", "test"):
        t = b[b.split == sp][["model", "model_variant", "season", "T", "nll_raw", "nll_cal", "ece_raw", "ece_cal",
                              "brier_raw", "brier_cal", "nll_corn_raw", "nll_corn_cal", "oa_raw"]]
        lines += [f"## {sp} (best.pt){' - in-sample for T' if sp == 'val' else ''}", "",
                  "```", t.sort_values(["season", "model"]).round(4).to_string(index=False), "```", ""]
    v = tab[tab.split == "val"].pivot_table(index=["run_id"], columns="checkpoint", values=["nll_raw", "nll_cal"])
    if ("nll_raw", "last.pt") in v:
        v["rise_raw"] = v[("nll_raw", "last.pt")] - v[("nll_raw", "best.pt")]
        v["rise_cal"] = v[("nll_cal", "last.pt")] - v[("nll_cal", "best.pt")]
        lines += ["## Validation loss rise best.pt -> last.pt, raw vs each checkpoint with its own T", "",
                  "```", v[["rise_raw", "rise_cal"]].droplevel(1, axis=1).round(4).to_string(), "```", ""]
    (out / "report.md").write_text("\n".join(lines))


if __name__ == "__main__":
    main()
