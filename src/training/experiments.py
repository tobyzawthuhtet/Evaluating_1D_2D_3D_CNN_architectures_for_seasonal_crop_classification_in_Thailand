"""Run registry for Experiments A-E (brief Parts 15-19).

A run spec = experiment, model, season, T_use (first T' weeks), bands, DoY
stages, seed. Each season model is trained on that season's instances of all
crop years (``pool_years``; default true - same spatial split, two years of
training data) and evaluated on the same held-out test blocks.

Run counts grow fast (Exp D is a T x bands grid), so B and D accept a timestep
stride and their own seed lists (proposal from the Phase-1 report: B every 2nd
week with 3 seeds, D every 2nd week with 1 seed).
"""
from __future__ import annotations

from dataclasses import asdict, dataclass, field

CNN_MODELS = ["cnn1d", "cnn1d_lstm", "cnn2d", "cnn3d", "cnn3d_doy"]
ALL_MODELS = CNN_MODELS + ["random_forest"]
SEASONS = ["cool", "hot", "wet"]
NESTED = [["NDVI"], ["NDVI", "EVI"], ["NDVI", "EVI", "SAVI"], ["NDVI", "EVI", "SAVI", "NDWI"],
          ["NDVI", "EVI", "SAVI", "NDWI", "VV"], ["NDVI", "EVI", "SAVI", "NDWI", "VV", "VH"]]
ABLATIONS = {   # additional experiments, not in the manuscript
    "optical_only": ["NDVI", "EVI", "SAVI", "NDWI"], "sar_only": ["VV", "VH"],
    "optical_sar": ["NDVI", "EVI", "SAVI", "NDWI", "VV", "VH"], "optical_no_ndvi": ["EVI", "SAVI", "NDWI"],
    "optical_vv": ["NDVI", "EVI", "SAVI", "NDWI", "VV"], "optical_vh": ["NDVI", "EVI", "SAVI", "NDWI", "VH"]}
DOY_VARIANTS = {"none": [], "greenup": ["greenup"], "peak": ["peak"], "senescence": ["senescence"],
                "all": ["greenup", "peak", "senescence"]}


@dataclass(frozen=True)
class RunSpec:
    experiment: str
    model: str
    season: str
    T_use: int
    bands: tuple
    seed: int
    doy_stages: tuple = field(default=("greenup", "peak", "senescence"))
    variant: str = ""
    class_weighting: bool = False
    model_variant: str = ""            # configs/models.yaml variants: (e.g. "pool", "reg")
    train_fraction: float = 1.0        # < 1: stratified training subset (src/training/subsample.py); run id _f<pct>
    train_spacing: int = 0             # > 0: training anchors >= this many px apart (no overlap at 8); run id _d<px>

    @property
    def run_id(self) -> str:
        b = "".join(x[0] if x not in ("VV", "VH") else x for x in self.bands)
        v = f"_{self.variant}" if self.variant else ""
        cw = "_cw" if self.class_weighting else ""
        mv = f"_v{self.model_variant}" if self.model_variant else ""
        fr = f"_f{round(100 * self.train_fraction):02d}" if self.train_fraction < 1 else ""
        sp = f"_d{self.train_spacing}" if self.train_spacing else ""
        return f"{self.experiment}_{self.model}_{self.season}_T{self.T_use:02d}_{b}{v}{cw}{mv}{fr}{sp}_s{self.seed}"

    def as_dict(self) -> dict:
        return {**asdict(self), "run_id": self.run_id}


def _doy(model):
    return ("greenup", "peak", "senescence") if model == "cnn3d_doy" else ()


def inc_weeks(T: int, stride: int = 1) -> list[int]:
    """Week counts of the incremental analysis: 1, every ``stride``-th week, and the full season."""
    return sorted({1, T} | set(range(stride, T + 1, stride)))


def experiment_runs(name: str, timesteps: dict, seeds: list[int], b_stride: int = 2, d_stride: int = 2,
                    b_seeds: list[int] | None = None, d_seeds: list[int] | None = None,
                    inc_stride: int = 1, inc_fraction: float = 1.0, e_fraction: float = 1.0) -> list[RunSpec]:
    full = tuple(NESTED[-1])
    runs: list[RunSpec] = []
    if name == "A":
        runs = [RunSpec("A", m, s, timesteps[s], full, sd, _doy(m)) for m in ALL_MODELS for s in SEASONS for sd in seeds]
    elif name == "B":
        for m in ALL_MODELS:
            for s in SEASONS:
                Ts = sorted(set(list(range(b_stride, timesteps[s] + 1, b_stride)) + [1, timesteps[s]]))
                runs += [RunSpec("B", m, s, t, full, sd, _doy(m)) for t in Ts for sd in (b_seeds or seeds)]
    elif name == "C":
        for m in ALL_MODELS:
            for s in SEASONS:
                runs += [RunSpec("C", m, s, timesteps[s], tuple(f), sd, _doy(m), f"nested{len(f)}")
                         for f in NESTED for sd in seeds]
                runs += [RunSpec("C", m, s, timesteps[s], tuple(f), sd, _doy(m), k)
                         for k, f in ABLATIONS.items() if k != "optical_sar" for sd in seeds]
    elif name == "D":
        for m in CNN_MODELS:
            for s in SEASONS:
                Ts = sorted(set(list(range(d_stride, timesteps[s] + 1, d_stride)) + [1, timesteps[s]]))
                runs += [RunSpec("D", m, s, t, tuple(f), sd, _doy(m), f"nested{len(f)}")
                         for t in Ts for f in NESTED for sd in (d_seeds or seeds)]
    elif name == "INC":
        # Incremental analysis (response surface): cumulative band sets x weeks (1, every inc_stride-th, full), all models,
        # 3D CNNs as the kept "reg" variant. Artefacts live apart from A-E (src/training/layout.py).
        for m in ALL_MODELS:
            for s in SEASONS:
                runs += [RunSpec("INC", m, s, t, tuple(f), sd, _doy(m), f"b{len(f)}",
                                 model_variant="reg" if m.startswith("cnn3d") else "", train_fraction=inc_fraction)
                         for t in inc_weeks(timesteps[s], inc_stride) for f in NESTED for sd in seeds]
    elif name == "S":
        # Patch-overlap test (7-class project, 2026-10-24): cool season, training anchors thinned to >= 8 px apart
        # (8x8 patches share no pixel); validation / test complete. Compared with the Experiment A runs.
        runs = [RunSpec("S", m, "cool", timesteps["cool"], full, sd, _doy(m),
                        model_variant="reg" if m.startswith("cnn3d") else "", train_spacing=8)
                for m in ("cnn2d", "cnn3d", "cnn3d_doy") for sd in seeds]
    elif name == "E":
        if e_fraction < 1:
            # 7-class project (2026-10-29): E on the incremental-analysis settings (training subset, "reg" 3D CNN,
            # <= incremental_max_epochs). The "none" and "all" variants are then the INC full-season, 6-band
            # 3D CNN / 3D CNN + DoY runs (same subset draw, seed 42), so only the single-stage variants are trained.
            runs = [RunSpec("E", "cnn3d_doy", s, timesteps[s], full, sd, tuple(v), f"doy_{k}", model_variant="reg",
                            train_fraction=e_fraction)
                    for k, v in DOY_VARIANTS.items() if k not in ("none", "all") for s in SEASONS for sd in seeds]
        else:
            runs = [RunSpec("E", "cnn3d" if k == "none" else "cnn3d_doy", s, timesteps[s], full, sd, tuple(v),
                            f"doy_{k}") for k, v in DOY_VARIANTS.items() for s in SEASONS for sd in seeds]
    else:
        raise ValueError(name)
    return runs


def coarse_to_fine(T: int, full: int) -> int:
    """Queue level of a week count: 0 = {1, full}, 1 = multiples of 4, 2 = even, 3 = the rest.
    Running level by level gives a usable (coarse) response surface early."""
    if T in (1, full):
        return 0
    return 1 if T % 4 == 0 else 2 if T % 2 == 0 else 3


def dedupe(runs: list[RunSpec]) -> tuple[list[RunSpec], int]:
    """Identical configurations across experiments are trained once (e.g. C nested6 == A)."""
    seen, out = set(), []
    for r in runs:
        key = (r.model, r.season, r.T_use, r.bands, r.seed, r.doy_stages, r.class_weighting, r.model_variant,
               r.train_fraction, r.train_spacing)
        if key not in seen:
            seen.add(key)
            out.append(r)
    return out, len(runs) - len(out)
