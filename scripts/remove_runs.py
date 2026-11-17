#!/usr/bin/env python
"""Remove trained runs and every artefact they left (results rows, test metrics, model folder,
MLflow run, TensorBoard logs). Use with care - this deletes training results.

    python scripts/remove_runs.py --experiments A --models cnn3d_doy            # dry listing
    python scripts/remove_runs.py --experiments A --models cnn3d_doy --yes      # delete
    python scripts/remove_runs.py --experiments E --yes
    python scripts/remove_runs.py --experiments A --models cnn3d cnn3d_doy --variants base pool --yes
"""
import argparse
import glob
import os
import re
import shutil
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import pandas as pd

from src.common.config import resolve


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--experiments", nargs="+", required=True)
    ap.add_argument("--models", nargs="+")
    ap.add_argument("--seasons", nargs="+")
    ap.add_argument("--variants", nargs="+", help="model variants to remove: base (no _v<name> suffix), pool, reg ...")
    ap.add_argument("--yes", action="store_true", help="actually delete (default: list only)")
    a = ap.parse_args()

    base_pat = re.compile(rf"^({'|'.join(a.experiments)})_({'|'.join(a.models) if a.models else '[a-z0-9_]+?'})_"
                          rf"({'|'.join(a.seasons) if a.seasons else 'cool|hot|wet'})_T\d\d_")

    def variant_of(name: str) -> str:
        m = re.search(r"_v([a-z0-9]+)_s\d+", name)
        return m.group(1) if m else "base"

    class _Pat:                                      # regex + variant filter, same .match() interface
        def match(self, name):
            return bool(base_pat.match(name)) and (not a.variants or variant_of(name) in a.variants)

    pat = _Pat()
    root = resolve(".")
    from src.training.layout import paths

    lays = [paths(e) for e in a.experiments]
    dirs = sorted({p for L in lays for p in glob.glob(str(root / L["models"] / "*")) if pat.match(Path(p).name)})
    tb = sorted({p for L in lays for p in glob.glob(str(root / L["tensorboard"] / "*")) if pat.match(Path(p).name)})
    print(f"model folders: {len(dirs)}  tensorboard: {len(tb)}")
    for p in dirs:
        print("  ", Path(p).name)

    import mlflow

    os.environ["MLFLOW_ALLOW_FILE_STORE"] = "true"
    store = resolve("data/mlruns")
    mlflow.set_tracking_uri(f"file://{store}")
    c = mlflow.tracking.MlflowClient()
    ml = []
    for e in a.experiments:
        ex = mlflow.get_experiment_by_name(f"scc_{paths(e)['mlflow_stage']}")
        if ex:
            ml += [(ex.experiment_id, r.info.run_id) for r in c.search_runs([ex.experiment_id], max_results=10000)
                   if pat.match(r.data.tags.get("mlflow.runName", ""))]
    print(f"MLflow runs: {len(ml)}")
    rows = 0
    files = sorted({f for L in lays for f in glob.glob(str(root / L["results"] / "runs*.csv"))
                    + [str(root / L["results"] / "test_metrics.csv")]})
    for f in files:
        if os.path.exists(f):
            rows += int(pd.read_csv(f)["run_id"].astype(str).map(lambda s: bool(pat.match(s))).sum())
    print(f"result / test-metric rows: {rows}")
    if not a.yes:
        print("(listing only - add --yes to delete)")
        return
    for f in files:
        if os.path.exists(f):
            d = pd.read_csv(f)
            k = d[~d["run_id"].astype(str).map(lambda s: bool(pat.match(s)))]
            k.to_csv(f + ".tmp", index=False)
            os.replace(f + ".tmp", f)
    for p in [q for L in lays for q in glob.glob(str(root / L["results"] / "test/*.json"))
              + glob.glob(str(root / L["figures"] / "test/*.png"))]:
        if pat.match(Path(p).name):
            os.remove(p)
    for eid, rid in ml:
        c.delete_run(rid)
        shutil.rmtree(store / ".trash" / rid, ignore_errors=True)
        shutil.rmtree(store / eid / rid, ignore_errors=True)
    for p in dirs + tb:
        shutil.rmtree(p, ignore_errors=True)
    print("deleted")


if __name__ == "__main__":
    main()
