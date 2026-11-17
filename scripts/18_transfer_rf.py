#!/usr/bin/env python
"""Stage 18 - transfer learning: frozen 3D CNN encoders + a Random Forest trained on few independent samples.

    python scripts/18_transfer_rf.py                         # all seasons
    python scripts/18_transfer_rf.py --seasons hot --sizes 25 100 --draws 2

Question: do the Experiment A 3D CNN and 3D CNN + DoY encoders extract features that are useful beyond the network
they were trained in? Each encoder is frozen (no fine-tuning) and cut before its classification layer:
  cnn3d          3D CNN backbone embedding (64)
  cnn3d_doy      3D CNN + DoY: image embedding (64) + DoY branch (16) = everything the head sees (80)
  cnn3d_doy_img  3D CNN + DoY, image embedding only (64) - how much of it is the DoY branch
A Random Forest is trained on n labelled samples per class drawn from the VALIDATION blocks (spatially independent
of the encoders' training blocks; the encoders saw them only for epoch selection) and evaluated once on the TEST
blocks (all samples, as in stage 11). Controls on exactly the same draws:
  raw            anchor-pixel time series, 6 x T values (the RF baseline input)
  raw_doy        raw + the 6 DoY features
  random_cnn3d   untrained, randomly initialised 3D CNN backbone (64): what the architecture gives without learning
Reference: the end-to-end test scores of the same Experiment A networks (outputs/results/test_metrics.csv).

n per class: --sizes (default 25 ... 5000); classes with fewer validation samples use all of them. Each size is
drawn --draws times (default 5; seeds fixed) -> mean +- SD. RF: fixed settings (500 trees, max_features sqrt,
class_weight balanced_subsample) - no tuning, which would consume another independent set.

Outputs: outputs/transfer_rf/results.csv (one row per season x features x n x draw; resumable),
summary.csv, report.md, figures/learning_curve_<metric>.png; features cached in outputs/transfer_rf/features/.
"""
from __future__ import annotations

import argparse
import glob
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np
import pandas as pd

from src.common.config import ensure_dir, load_config, resolve
from src.common.logging_utils import get_logger
from src.evaluation.metrics import classification_metrics

OUT = "outputs/transfer_rf"
SIZES = [25, 50, 100, 250, 500, 1000, 2500, 5000]
# 7-class project (user decision 2026-10-28): the 3D CNN + DoY is the only frozen encoder (+ raw / random controls)
FEATURES = ["raw", "raw_doy", "random_cnn3d", "cnn3d_doy_img", "cnn3d_doy"]
LABEL = {"raw": "Raw time series", "raw_doy": "Raw + DoY", "random_cnn3d": "Random 3D CNN (untrained)",
         "cnn3d": "Frozen 3D CNN", "cnn3d_doy_img": "Frozen 3D CNN + DoY (image part)",
         "cnn3d_doy": "Frozen 3D CNN + DoY"}
ENCODER_RUN = {"cnn3d_doy": "A_cnn3d_doy_{s}_T{T}_NESNVVVH{cw}_s42"}         # 7-class Experiment A run (base variant)


def run_row(run_id: str) -> pd.Series:
    df = pd.concat([pd.read_csv(f) for f in glob.glob(str(resolve("outputs/results/runs*.csv")))], ignore_index=True)
    r = df[df.run_id == run_id]
    if r.empty:
        raise SystemExit(f"run {run_id} not found")
    return r.iloc[-1]


def encoders(season: str, T: int, cfg: dict, n_classes: int, dev):
    """{name: fn(x_batch, doy_batch) -> features} for the frozen and the random encoders."""
    import torch

    from src.evaluation.loader import run_spec
    from src.features.store import doy_vector, layout
    from src.models.networks import apply_variant, build_model

    out = {}
    cw = "_cw" if cfg["experiments"]["training"].get("class_weighting") else ""
    for name in ENCODER_RUN:
        spec = run_spec(run_row(ENCODER_RUN[name].format(s=season, T=T, cw=cw)))
        mcfg, _ = apply_variant(cfg["models"], cfg["experiments"]["training"], spec["variant"])
        m = build_model(name, len(spec["bands"]), T, n_classes, mcfg).to(dev)
        m.load_state_dict(torch.load(spec["model_dir"] / "best.pt", map_location=dev, weights_only=False)["model"])
        m.eval()
        out[name] = (m, spec)
    torch.manual_seed(0)
    mcfg, _ = apply_variant(cfg["models"], cfg["experiments"]["training"], out["cnn3d_doy"][1]["variant"])
    rnd = build_model("cnn3d", 6, T, n_classes, mcfg).to(dev).eval()     # same backbone, random weights
    bands = torch.as_tensor(out["cnn3d_doy"][1]["bands"], device=dev)
    keep = out["cnn3d_doy"][1]["doy_keep"]

    def feats(xb_np, d_np):
        with torch.no_grad():
            xb = layout(torch.from_numpy(np.ascontiguousarray(xb_np)).to(dev), "patch3d", bands)
            d = torch.from_numpy(doy_vector(np.asarray(d_np), keep)).to(dev)
            md = out["cnn3d_doy"][0]
            img = md.backbone(xb)
            return {"cnn3d_doy_img": img,
                    "cnn3d_doy": torch.cat([img, md.doy(d)], 1), "random_cnn3d": rnd.backbone(xb)}
    return feats


def features(season: str, T: int, split: str, store, cfg, n_classes, dev, fdir: Path, log) -> dict:
    names = FEATURES
    files = {n: fdir / f"{season}_{split}_{n}.npy" for n in names}
    if all(f.exists() for f in files.values()):
        return {n: np.load(f, mmap_mode="r") for n, f in files.items()}
    t0 = time.time()
    X, D = store.processed(T, split)
    raw = np.asarray(X[:, :, :, 4, 4], np.float32).transpose(0, 2, 1).reshape(len(X), -1)     # (N, 6T)
    res = {"raw": raw, "raw_doy": np.concatenate([raw, np.asarray(D, np.float32)], 1)}
    fn = encoders(season, T, cfg, n_classes, dev)
    parts = {k: [] for k in ("cnn3d_doy_img", "cnn3d_doy", "random_cnn3d")}
    for a in range(0, len(X), 4096):
        f = fn(X[a:a + 4096], D[a:a + 4096])
        for k in parts:
            parts[k].append(f[k].float().cpu().numpy())
    res.update({k: np.concatenate(v) for k, v in parts.items()})
    for n in names:
        np.save(files[n], res[n].astype(np.float32))
    log.info(f"{season} {split}: features {', '.join(f'{n} {res[n].shape[1]}' for n in names)} "
             f"for {len(X):,} samples in {time.time() - t0:.0f}s")
    return res


def draw(y: np.ndarray, n: int, seed: int) -> np.ndarray:
    rng = np.random.default_rng(seed)
    idx = [rng.choice(np.flatnonzero(y == c), min(n, int((y == c).sum())), replace=False) for c in np.unique(y)]
    return np.sort(np.concatenate(idx))


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--seasons", nargs="+", default=["cool", "hot", "wet"])
    ap.add_argument("--sizes", nargs="+", type=int, default=SIZES)
    ap.add_argument("--draws", type=int, default=5)
    ap.add_argument("--trees", type=int, default=500)
    ap.add_argument("--n-jobs", type=int, default=16)
    ap.add_argument("--out", default=OUT, help="output folder (a test run should not share the real results)")
    args = ap.parse_args()

    import torch
    from sklearn.ensemble import RandomForestClassifier

    from src.features.store import ProcessedStore

    cfg = load_config()
    log = get_logger("18_transfer_rf", per_host=True)
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    out = ensure_dir(args.out)
    fdir, gdir = ensure_dir(f"{args.out}/features"), ensure_dir(f"{args.out}/figures")
    res_f = out / "results.csv"
    done = pd.read_csv(res_f) if res_f.exists() else pd.DataFrame(columns=["key"])
    T_full = cfg["preprocessing"]["temporal"]["timesteps"]
    smoothing = cfg["preprocessing"]["smoothing"]

    for season in args.seasons:
        T = T_full[season]
        store = ProcessedStore(season, smoothing, log=log.info)
        store.ensure(T, splits=("train", "val", "test"))
        names = store.class_names
        yv, yt = store.labels("val"), store.labels("test")
        Fv = features(season, T, "val", store, cfg, len(names), dev, fdir, log)
        Ft = features(season, T, "test", store, cfg, len(names), dev, fdir, log)
        for n in args.sizes:
            for r in range(args.draws):
                idx = draw(yv, n, seed=1000 * r + n)
                for feat in FEATURES:
                    key = f"{season}|{feat}|{n}|{r}"
                    if key in set(done.key):
                        continue
                    t0 = time.time()
                    rf = RandomForestClassifier(n_estimators=args.trees, max_features="sqrt",
                                                class_weight="balanced_subsample", n_jobs=args.n_jobs, random_state=r)
                    rf.fit(np.asarray(Fv[feat])[idx], yv[idx])
                    pred = rf.predict(np.asarray(Ft[feat]))
                    m = classification_metrics(yt, pred, names)
                    row = {"key": key, "season": season, "features": feat, "n_dim": Fv[feat].shape[1],
                           "n_per_class": n, "draw": r, "n_train": len(idx), "n_test": len(yt),
                           "overall_accuracy": m["overall_accuracy"], "macro_f1": m["macro_f1"],
                           **{f"f1_{k.replace(' ', '_')}": v["f1"] for k, v in m["per_class"].items()},
                           "seconds": time.time() - t0}
                    done = pd.concat([done, pd.DataFrame([row])], ignore_index=True)
                    done.to_csv(res_f, index=False)
                log.info(f"{season} n={n} draw {r}: " + ", ".join(
                    f"{f} {done[(done.key == f'{season}|{f}|{n}|{r}')].overall_accuracy.iloc[0]:.3f}" for f in FEATURES))
    summarise(done, out, gdir)


def summarise(df: pd.DataFrame, out: Path, gdir: Path) -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    df = df.dropna(subset=["overall_accuracy"])
    g = df.groupby(["season", "features", "n_per_class"])
    s = g[["overall_accuracy", "macro_f1", "f1_Corn"]].agg(["mean", "std"]).reset_index()
    s.columns = ["_".join(c).strip("_") for c in s.columns]
    s["draws"] = g.size().values
    s.round(4).to_csv(out / "summary.csv", index=False)

    tm = pd.read_csv(resolve("outputs/results/test_metrics.csv"))
    ref = {(r.season, r.model): r for r in tm[tm.run_id.str.match(r"A_cnn3d_doy_\w+_T\d+_NESNVVVH(_cw)?_s42$")].itertuples()}
    seasons = [x for x in ("cool", "hot", "wet") if x in set(s.season)]
    colors = {"raw": "#7f7f7f", "raw_doy": "#bcbd22", "random_cnn3d": "#d62728", "cnn3d": "#1f77b4",
              "cnn3d_doy_img": "#9467bd", "cnn3d_doy": "#2ca02c"}
    for metric, lab in (("overall_accuracy", "Test OA"), ("macro_f1", "Test macro-F1")):
        fig, axes = plt.subplots(1, len(seasons), figsize=(5 * len(seasons), 4.2), squeeze=False, sharey=True)
        for ax, season in zip(axes[0], seasons):
            for f in FEATURES:
                d = s[(s.season == season) & (s.features == f)].sort_values("n_per_class")
                if d.empty:
                    continue
                ax.errorbar(d.n_per_class, 100 * d[f"{metric}_mean"], yerr=100 * d[f"{metric}_std"].fillna(0),
                            marker="o", ms=3.5, lw=1.4, capsize=2, color=colors[f], label=LABEL[f])
            for model, ls in (("cnn3d_doy", ":"),):
                r = ref.get((season, model))
                if r is not None:
                    ax.axhline(100 * getattr(r, metric), color="#333", ls=ls, lw=1,
                               label=f"End-to-end {'3D CNN + DoY' if model == 'cnn3d_doy' else '3D CNN'} (full training set)")
            ax.set_xscale("log")
            ax.set_title(f"{season} season", fontsize=10, fontweight="bold")
            ax.set_xlabel("training samples per class (validation blocks)")
            ax.grid(alpha=0.3)
        axes[0, 0].set_ylabel(f"{lab} (%)")
        h, l = axes[0, 0].get_legend_handles_labels()
        fig.legend(h, l, loc="lower center", ncol=4, fontsize=8, frameon=False)
        fig.suptitle(f"Frozen encoders + Random Forest: {lab} vs number of training samples (mean ± SD over draws)",
                     fontsize=11)
        fig.tight_layout(rect=(0, 0.1, 1, 0.95))
        fig.savefig(gdir / f"learning_curve_{metric}.png", dpi=160)
        plt.close(fig)

    L = ["# Transfer learning: frozen 3D CNN + DoY encoder + Random Forest (7-class)", "",
         "Encoder: Experiment A 3D CNN + DoY (7 classes, stride-8 training patches, class-weighted, full season, "
         "all 6 bands), frozen. "
         "RF (500 trees, max_features sqrt, balanced_subsample, no tuning) trained on n samples per class from the "
         "VALIDATION blocks, evaluated on all TEST-block samples. Mean ± SD over draws. Test OA (%).", ""]
    for season in seasons:
        d = s[s.season == season]
        L += [f"## {season}", "", "| n per class | " + " | ".join(LABEL[f] for f in FEATURES) + " |",
              "|---|" + "---|" * len(FEATURES)]
        for n in sorted(d.n_per_class.unique()):
            cells = []
            for f in FEATURES:
                r = d[(d.features == f) & (d.n_per_class == n)]
                cells.append(f"{100 * r.overall_accuracy_mean.iloc[0]:.1f} ± {100 * (r.overall_accuracy_std.fillna(0).iloc[0]):.1f}"
                             if len(r) else "")
            L.append(f"| {n} | " + " | ".join(cells) + " |")
        e2e = [f"{'3D CNN + DoY' if m == 'cnn3d_doy' else '3D CNN'} {100 * ref[(season, m)].overall_accuracy:.1f}"
               for m in ("cnn3d_doy",) if (season, m) in ref]
        L += ["", "End-to-end reference (full training set, test OA %): " + ", ".join(e2e), ""]
    (out / "report.md").write_text("\n".join(L) + "\n")
    print("\n".join(L))


if __name__ == "__main__":
    main()
