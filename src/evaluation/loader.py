"""Load a trained run (a row of outputs/results/runs@*.csv) as a prediction function.

One code path for test evaluation (scripts/11_evaluate.py) and map inference
(scripts/12_predict_regions.py):

    predict = load_predictor(row, cfg, n_classes, device)
    probs = predict(x, doy)      # x (n, T, 6, 8, 8) standardised (fp16/fp32), doy (n, 6) DoY v3 features

The function selects the run's bands and DoY stages, applies its model variant, and returns
softmax probabilities (n, K) in class-index order (``logits=True``: the raw logits, neural networks only).
"""
from __future__ import annotations

from pathlib import Path

import numpy as np

from ..common.config import resolve
from ..features.patches import BANDS
from ..features.phenology import STAGES
from ..features.store import doy_vector, layout
from ..models.networks import INPUT_KIND, apply_variant, build_model


def _parse_list(v) -> list[str]:
    if v is None or (isinstance(v, float) and v != v):
        return []
    return [s for s in str(v).strip("()[]").replace("'", "").replace(" ", "").split(",") if s]


def run_spec(row) -> dict:
    mv = row.get("model_variant")
    mv = "" if mv is None or mv != mv or mv == "base" else str(mv)
    d = row["run_dir"]
    return {"model": row["model"], "T": int(row["T_use"]), "bands": [BANDS.index(b) for b in _parse_list(row["bands"])],
            "doy_keep": [s in _parse_list(row.get("doy_stages")) for s in STAGES], "variant": mv,
            "model_dir": Path(d) if Path(str(d)).is_absolute() else resolve(d), "run_id": row["run_id"],
            "experiment": row.get("experiment", "A")}


def load_predictor(row, cfg: dict, n_classes: int, device, batch_size: int = 8192, checkpoint: str = "best.pt",
                   logits: bool = False):
    spec = run_spec(row)
    want_logits = logits                    # True: raw logits instead of softmax (NN only; calibration)
    bands, model_name = spec["bands"], spec["model"]
    if model_name == "random_forest":
        import joblib

        rf = joblib.load(spec["model_dir"] / "model.joblib")

        def predict(x, doy=None):
            xf = np.asarray(x[:, :, :, 4, 4][:, :, bands], np.float32).transpose(0, 2, 1).reshape(len(x), -1)
            return rf.predict_proba(xf)
        return predict, spec

    import torch

    mcfg, _ = apply_variant(cfg["models"], cfg["experiments"]["training"], spec["variant"])
    m = build_model(model_name, len(bands), spec["T"], n_classes, mcfg).to(device)
    ck = torch.load(spec["model_dir"] / checkpoint, map_location=device, weights_only=False)
    m.load_state_dict(ck["model"])
    spec["checkpoint_epoch"] = ck.get("epoch")
    m.eval()
    kind = INPUT_KIND[model_name]
    bands_t = torch.as_tensor(bands, device=device)

    def predict(x, doy=None):
        out = []
        with torch.no_grad():
            for a in range(0, len(x), batch_size):
                tx = torch.from_numpy(np.ascontiguousarray(x[a:a + batch_size])).to(device)
                if kind in ("pixel", "flat"):
                    tx = tx[:, :, :, 4, 4]
                xb = layout(tx, kind, bands_t)
                if model_name == "cnn3d_doy":
                    d = torch.from_numpy(doy_vector(np.asarray(doy[a:a + batch_size]), spec["doy_keep"])).to(device)
                    z = m(xb, d)
                else:
                    z = m(xb)
                out.append((z.float() if want_logits else torch.softmax(z.float(), 1)).cpu().numpy())
        return np.concatenate(out)
    return predict, spec
