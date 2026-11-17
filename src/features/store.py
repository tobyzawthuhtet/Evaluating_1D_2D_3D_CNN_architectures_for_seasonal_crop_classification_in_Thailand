"""Processed-sample cache for full training runs.

For a season and a truncation length T', every split is processed ONCE:
    raw int16 (N, T, 6, 8, 8) -> first T' weeks -> physical units -> linear gap fill +
    zero-phase Butterworth (per pixel, per band) -> standardise with TRAINING mean/std
    (per band) -> float16 (N, T', 6, 8, 8);  never-observed values -> 0 (= train mean).
Gap filling / smoothing / standardisation act per band, so a feature subset is just a
slice of this array - identical to processing the subset alone.
Phenology (DoY) features of the anchor pixel are cached alongside: (N, 6) = 3 values + 3 masks.

Files: <local_scratch>/samples/cache/<season>_T<TT>_<split>.npy (+ _doy_v<k>.npy, _stats.json).
Phenology features: version 3 (src/features/phenology_v3.py) - six features per sample
[Sin_DOY_Green, Sin_DOY_Peak, Sin_DOY_Sen, Bool_Green, Bool_Peak, Bool_Sen] (+ provenance file); when only the
DoY version is outdated, just the DoY files are recomputed (NDVI band only, ~1-2 min per split).
The raw samples are read from the local mirror (fetched from the NAS with a SHA-256 check
when missing). Caches are shared through the NAS (data/processed/samples/cache/): a machine
missing a cache fetches it from there (checksum-verified) instead of rebuilding, and a newly
built cache is published there (checksummed; the stats JSON is written last and marks it complete).

``GPUData`` holds a split on the GPU (fp16) and yields model-ready batches
(pixel / patch2d / patch3d layouts, any band subset) without host copies.
"""
from __future__ import annotations

import json
import time
from pathlib import Path

import numpy as np
import pandas as pd

from ..common.config import ensure_dir, resolve
from .patches import fill_and_smooth, to_physical
from .phenology import week_positions
from .phenology_v3 import detect_all, patch_series

DOY_VERSION = 3
DOY = f"_doy_v{DOY_VERSION}"          # versioned: an outdated DoY file is never read by mistake
PROV = f"_doyprov_v{DOY_VERSION}"     # detection provenance (not a model input)

CHUNK = 8000
ANCHOR = 4


_VERIFIED: set = set()          # NAS files whose SHA-256 was checked in this process


def _verified(path: Path) -> Path:
    """Check a NAS file against its .sha256 once per process before using it."""
    from ..common.safe_io import sha256

    key = str(path)
    if key not in _VERIFIED:
        ref = Path(key + ".sha256")
        if ref.exists() and sha256(path) != ref.read_text().strip():
            raise IOError(f"checksum mismatch for {path} - the NAS copy is damaged")
        _VERIFIED.add(key)
    return path


class ProcessedStore:
    """Data access for one season.

    mode (env SCC_DATA_MODE, default "local"):
      local - samples and caches are copied to local disk (SCC_LOCAL_SCRATCH) and read there;
      nas   - samples and caches are read directly from the NAS (data/processed/samples[/cache]),
              checksum-verified once per process; a missing cache is built in the local scratch,
              published to the NAS and the local copy deleted. No permanent local copy.
    """

    def __init__(self, season: str, smoothing: dict, samples_dir: str | None = None, log=print,
                 mode: str | None = None):
        import os

        self.season = season
        self.nas_cache = None
        self.mode = "explicit" if samples_dir is not None else (mode or os.environ.get("SCC_DATA_MODE", "local"))
        if self.mode == "nas":
            from ..common.safe_io import local_scratch

            self.dir = resolve("data/processed/samples")
            self.nas_cache = ensure_dir(self.dir / "cache")
            self.build_dir = ensure_dir(local_scratch() / "samples" / "cache_build")
        elif samples_dir is None:                       # local mirror of data/processed/samples
            from ..common.safe_io import fetch, local_scratch

            self.dir = local_scratch() / "samples"
            self.nas_cache = resolve("data/processed/samples/cache")
            nas = resolve("data/processed/samples")
            for sp in ("train", "val", "test"):
                for name in (f"{season}_{sp}_raw.npy", f"{season}_{sp}_index.parquet"):
                    if not (self.dir / name).exists():
                        fetch(nas / name, self.dir / name)
            if not (self.dir / f"{season}_meta.json").exists():
                fetch(nas / f"{season}_meta.json", self.dir / f"{season}_meta.json")
        else:
            self.dir = resolve(samples_dir)
        self.cache = self.build_dir if self.mode == "nas" else ensure_dir(self.dir / "cache")
        self.meta = json.loads((self.dir / f"{season}_meta.json").read_text())
        self.smoothing = smoothing
        self.class_codes, self.class_names = self.meta["class_codes"], self.meta["class_names"]
        self.log = log

    def raw(self, split):
        p = self.dir / f"{self.season}_{split}_raw.npy"
        return np.load(_verified(p) if self.mode == "nas" else p, mmap_mode="r")

    def index(self, split) -> pd.DataFrame:
        return pd.read_parquet(self.dir / f"{self.season}_{split}_index.parquet")

    def labels(self, split) -> np.ndarray:
        lut = {c: i for i, c in enumerate(self.class_codes)}
        return self.index(split)["code"].map(lut).to_numpy(np.int64)

    def _p(self, T, split, suffix=""):
        return self.cache / f"{self.season}_T{T:02d}_{split}{suffix}.npy"

    def _nas_complete(self, T: int, splits) -> bool:
        stats = self.nas_cache / f"{self.season}_T{T:02d}_stats.json"
        return stats.exists() and all((self.nas_cache / f"{n}.sha256").exists() for n in self._files(T, splits))

    def ensure(self, T: int, splits=("train", "val")) -> dict:
        """Build (if needed) the processed arrays for T' = T; returns the train statistics.

        A lock file makes concurrent callers (pre-builder + trainer; in NAS mode: other machines)
        wait instead of writing the same arrays twice.
        """
        import os

        if self.mode == "nas" and self._nas_complete(T, splits):
            return json.loads((self.nas_cache / f"{self.season}_T{T:02d}_stats.json").read_text())
        lock = (self.nas_cache if self.mode == "nas" else self.cache) / f"{self.season}_T{T:02d}.lock"
        while True:
            try:
                fd = os.open(lock, os.O_CREAT | os.O_EXCL | os.O_WRONLY)
                os.close(fd)
                break
            except FileExistsError:
                if time.time() - lock.stat().st_mtime > 6 * 3600:      # abandoned
                    lock.unlink(missing_ok=True)
                    continue
                time.sleep(15)
        try:
            if self.mode == "nas":
                if self._nas_complete(T, splits):           # another machine finished it meanwhile
                    return json.loads((self.nas_cache / f"{self.season}_T{T:02d}_stats.json").read_text())
                main = [f"{self.season}_T{T:02d}_{sp}.npy" for sp in ("train",) + tuple(x for x in splits if x != "train")]
                stats_nas = self.nas_cache / f"{self.season}_T{T:02d}_stats.json"
                if stats_nas.exists() and all((self.nas_cache / f"{n}.sha256").exists() for n in main):
                    return self._nas_doy_only(T, splits, json.loads(stats_nas.read_text()))
                stats = self._ensure(T, splits)              # built in the local scratch + published
                if self._nas_complete(T, splits):            # published OK -> drop the local copy
                    for n in self._files(T, splits) + [f"{self.season}_T{T:02d}_stats.json"]:
                        (self.cache / n).unlink(missing_ok=True)
                return stats
            return self._ensure(T, splits)
        finally:
            lock.unlink(missing_ok=True)

    def _files(self, T: int, splits) -> list[str]:
        out = []
        for sp in ("train",) + tuple(x for x in splits if x != "train"):
            out += [f"{self.season}_T{T:02d}_{sp}.npy", f"{self.season}_T{T:02d}_{sp}{DOY}.npy",
                    f"{self.season}_T{T:02d}_{sp}{PROV}.npy"]
        return out

    def fetch_from_nas(self, T: int, splits=("train", "val")) -> bool:
        """Copy a published cache from the NAS to local disk (SHA-256 verified). True if done."""
        from ..common.safe_io import fetch

        if self.nas_cache is None or self.mode == "nas":
            return False
        stats = f"{self.season}_T{T:02d}_stats.json"
        names = self._files(T, splits)
        if not (self.nas_cache / stats).exists() or not all((self.nas_cache / f"{n}.sha256").exists() for n in names):
            return False
        t0 = time.time()
        for n in names:
            fetch(self.nas_cache / n, self.cache / n)
        fetch(self.nas_cache / stats, self.cache / stats)
        self.log(f"[cache] {self.season} T={T}: fetched from the NAS in {time.time() - t0:.0f}s")
        return True

    def publish_to_nas(self, T: int, splits=("train", "val")) -> None:
        """Publish a local cache to the NAS (checksummed); stats JSON last = complete marker."""
        from ..common.safe_io import publish, sha256

        if self.nas_cache is None:
            return
        self.nas_cache.mkdir(parents=True, exist_ok=True)
        t0 = time.time()
        for n in self._files(T, splits) + [f"{self.season}_T{T:02d}_stats.json"]:
            src, dst = self.cache / n, self.nas_cache / n
            if not src.exists():
                continue
            ref = Path(str(dst) + ".sha256")
            if dst.exists() and ref.exists() and ref.read_text().strip() == sha256(src):
                continue                                    # already published, identical
            publish(src, dst)
        self.log(f"[cache] {self.season} T={T}: published to the NAS in {time.time() - t0:.0f}s")

    def _doy_only(self, T: int, split: str, dest: Path | None = None) -> np.ndarray:
        """DoY v3 features of one split (first T weeks of the season + the full previous season).

        Writes <dest>/<season>_T<TT>_<split>_doyprov_v3.npy (provenance) and returns the (N, 6) features.
        """
        from ..common.config import load_config

        pcfg = load_config()["preprocessing"]["phenology"]
        t0 = time.time()
        ph = np.load(_verified(resolve("data/processed/samples") / f"{self.season}_{split}_pheno.npz"))
        raw = self.raw(split)
        n = raw.shape[0]
        meta_prev = json.loads((resolve("data/processed/samples") / f"{_prev_season(self.season)}_meta.json").read_text())
        feats = np.zeros((n, 6), np.float32)
        prov = np.zeros((n, 3), np.int8)
        for a in range(0, n, 50000):
            sl = slice(a, a + 50000)
            cd, cv = patch_series(np.asarray(raw[sl, :T, 0]), ph["cur_obsday"][sl, :T],
                                  self.meta["week_offset_days"], ph["cur_start"][sl])
            if pcfg.get("use_previous_season", True):
                has_prev = ph["prev_start"][sl] >= 0
                pd_, pv = patch_series(ph["prev_ndvi"][sl], ph["prev_obsday"][sl], meta_prev["week_offset_days"],
                                       np.where(has_prev, ph["prev_start"][sl], 0))
                pv[~has_prev] = np.nan
                dates, vals = np.concatenate([pd_, cd], 1), np.concatenate([pv, cv], 1)
            else:
                dates, vals = cd, cv
            s0 = ph["cur_start"][sl].astype(np.float64)
            s1 = s0 + min(7 * T, self.meta["season_days"])
            f, pr, _, _ = detect_all(dates, vals, s0, s1, pcfg)
            feats[sl], prov[sl] = f, pr
        np.save((dest or self.cache) / f"{self.season}_T{T:02d}_{split}{PROV}.npy", prov)
        self.log(f"[cache] {self.season} T={T} {split}: DoY v{DOY_VERSION} computed in {time.time() - t0:.0f}s "
                 f"(detected: green {feats[:, 3].mean():.0%}, peak {feats[:, 4].mean():.0%}, sen {feats[:, 5].mean():.0%})")
        return feats

    def _nas_doy_only(self, T: int, splits, stats: dict) -> dict:
        """NAS mode: main arrays published, DoY outdated -> compute + publish only the DoY files."""
        from ..common.safe_io import publish

        for sp in ("train",) + tuple(x for x in splits if x != "train"):
            name = f"{self.season}_T{T:02d}_{sp}{DOY}.npy"
            pname = f"{self.season}_T{T:02d}_{sp}{PROV}.npy"
            if not (self.nas_cache / f"{name}.sha256").exists():
                np.save(self.cache / name, self._doy_only(T, sp))
                for nm in (name, pname):
                    publish(self.cache / nm, self.nas_cache / nm)
                    (self.cache / nm).unlink(missing_ok=True)
        stats["doy_version"] = DOY_VERSION
        sp_ = self.cache / f"{self.season}_T{T:02d}_stats.json"
        sp_.write_text(json.dumps(stats, indent=1))
        publish(sp_, self.nas_cache / sp_.name)
        sp_.unlink(missing_ok=True)
        return stats

    def _ensure(self, T: int, splits) -> dict:
        stats_p = self.cache / f"{self.season}_T{T:02d}_stats.json"
        local_ok = stats_p.exists() and all((self.cache / n).exists() for n in self._files(T, splits))
        if not local_ok and self.fetch_from_nas(T, splits):
            return json.loads(stats_p.read_text())
        need = [s for s in ("train",) + tuple(x for x in splits if x != "train") if not self._p(T, s).exists()]
        doy_need = [s for s in ("train",) + tuple(x for x in splits if x != "train")
                    if s not in need and not self._p(T, s, DOY).exists()]
        if not need and stats_p.exists():
            if doy_need:                                   # main arrays fine, DoY outdated -> DoY only
                for sp in doy_need:
                    np.save(self._p(T, sp, DOY), self._doy_only(T, sp))
                st = json.loads(stats_p.read_text())
                st["doy_version"] = DOY_VERSION
                stats_p.write_text(json.dumps(st, indent=1))
                try:
                    self.publish_to_nas(T, splits)
                except Exception as e:
                    self.log(f"[cache] publish to NAS failed: {e!r}")
            return json.loads(stats_p.read_text())
        pos = week_positions(self.meta["week_offset_days"], self.meta["season_days"], T)
        stats = json.loads(stats_p.read_text()) if stats_p.exists() else None
        order = ["train"] + [s for s in need if s != "train"] if stats is None else need
        for split in order:
            t0 = time.time()
            raw = self.raw(split)
            n = raw.shape[0]
            tmp = self._p(T, split, ".part")
            X = np.lib.format.open_memmap(str(tmp), mode="w+", dtype=np.float16, shape=(n, T, 6, 8, 8))
            s1 = np.zeros(6); s2 = np.zeros(6); cnt = np.zeros(6)
            for a in range(0, n, CHUNK):
                x = fill_and_smooth(to_physical(np.asarray(raw[a:a + CHUNK, :T]), list(range(6))), self.smoothing)
                if split == "train" and stats is None:
                    f = np.isfinite(x)
                    s1 += np.where(f, x, 0).sum((0, 1, 3, 4)); s2 += np.where(f, x * x, 0).sum((0, 1, 3, 4))
                    cnt += f.sum((0, 1, 3, 4))
                X[a:a + len(x)] = x.astype(np.float16)            # physical for now
            if split == "train" and stats is None:
                mean = s1 / cnt
                stats = {"mean": mean.tolist(), "std": np.sqrt(np.maximum(s2 / cnt - mean ** 2, 1e-12)).tolist(),
                         "count": cnt.tolist(), "T": T, "season": self.season, "doy_version": DOY_VERSION}
            m = np.array(stats["mean"], np.float32)[None, None, :, None, None]
            sd = np.array(stats["std"], np.float32)[None, None, :, None, None]
            n_nan = 0
            for a in range(0, n, CHUNK):                           # standardise in place
                x = X[a:a + CHUNK].astype(np.float32)
                n_nan += int(np.isnan(x).sum())
                X[a:a + CHUNK] = np.nan_to_num((x - m) / sd, nan=0.0).astype(np.float16)
            X.flush()
            del X
            tmp.rename(self._p(T, split))
            np.save(self._p(T, split, DOY), self._doy_only(T, split))
            stats.setdefault("never_observed_values", {})[split] = n_nan
            self.log(f"[cache] {self.season} T={T} {split}: {n:,} samples processed in {time.time() - t0:.0f}s "
                     f"({n_nan:,} never-observed values set to the train mean)")
        stats_p.write_text(json.dumps(stats, indent=1))
        try:
            self.publish_to_nas(T, splits)                  # share with the other machines
        except Exception as e:                              # sharing must never stop training
            self.log(f"[cache] publish to NAS failed: {e!r}")
        return stats

    def processed(self, T: int, split: str):
        if self.mode == "nas":
            x = self.nas_cache / f"{self.season}_T{T:02d}_{split}.npy"
            d = self.nas_cache / f"{self.season}_T{T:02d}_{split}{DOY}.npy"
            return np.load(_verified(x), mmap_mode="r"), np.load(_verified(d))
        return np.load(self._p(T, split), mmap_mode="r"), np.load(self._p(T, split, DOY))


def layout(x, kind: str, bands):
    """(B, T, 6[, 8, 8]) fp16 tensor -> model input layout for a band subset (``bands`` index tensor)."""
    x = x.index_select(2, bands).float()
    if kind == "pixel":
        return x.transpose(1, 2).contiguous()                             # (B, nb, T)
    if kind == "flat":
        return x.transpose(1, 2).reshape(len(x), -1)
    if kind == "patch2d":
        return x.transpose(1, 2).reshape(len(x), -1, 8, 8)               # (B, nb*T, 8, 8)
    return x.transpose(1, 2).contiguous()                                 # (B, nb, T, 8, 8)


def _prev_season(season: str) -> str:
    return {"cool": "wet", "hot": "cool", "wet": "hot"}[season]


def doy_vector(doy: np.ndarray, keep) -> np.ndarray:
    """(N, 6) [Sin_DOY_Green, _Peak, _Sen, Bool_Green, _Peak, _Sen] -> stages not in ``keep`` (Exp E
    ablations) set to Sin 0 / Bool 0, i.e. exactly like an unavailable stage (DoY v3 convention)."""
    k = np.asarray(keep, np.float32)
    return np.concatenate([doy[:, :3] * k, doy[:, 3:] * k], 1).astype(np.float32)


def dihedral_augment(x, gen):
    """Random rot90 x flip (8 variants) of the last two (spatial) dims, independently per sample.

    The footprint is 8 x 8 with the anchor at (4, 4) (rows r-4..r+3), so a transform moves the
    anchor by at most one pixel; patch purity >= 0.6 keeps the label valid.
    """
    import torch

    ids = torch.randint(0, 8, (len(x),), generator=gen).to(x.device)
    out = x.clone()
    for k in range(8):
        m = ids == k
        if not m.any() or k == 0:
            continue
        v = x[m]
        if k >= 4:
            v = torch.flip(v, dims=(-1,))
        out[m] = torch.rot90(v, k % 4, dims=(-2, -1))
    return out


class GPUData:
    """One split on the device; iterates (x[, doy], y) batches in the model's layout."""

    def __init__(self, X: np.ndarray, y: np.ndarray, doy: np.ndarray | None, kind: str, bands: list[int],
                 doy_keep: list[bool] | None, device, batch_size: int, shuffle: bool, seed: int,
                 augment: bool = False):
        import torch

        self.torch = torch
        self.kind, self.bands = kind, torch.as_tensor(bands, device=device)
        if kind in ("pixel", "flat"):
            X = np.ascontiguousarray(X[:, :, :, ANCHOR, ANCHOR])        # (N, T, 6) - only the anchor pixel
        self.X = torch.from_numpy(np.array(X, copy=True)).to(device)   # fp16 (copy: memmaps are read-only)
        self.y = torch.from_numpy(y).to(device)
        self.doy = torch.from_numpy(doy_vector(doy, doy_keep)).to(device) if doy is not None else None
        self.bs, self.shuffle, self.gen = batch_size, shuffle, torch.Generator(device="cpu").manual_seed(seed)
        self.augment = augment and kind in ("patch2d", "patch3d")
        self.n = len(y)

    def __len__(self):
        return (self.n + self.bs - 1) // self.bs

    def layout(self, xb):
        return layout(xb, self.kind, self.bands)

    def __iter__(self):
        torch = self.torch
        order = torch.randperm(self.n, generator=self.gen).to(self.X.device) if self.shuffle else \
            torch.arange(self.n, device=self.X.device)
        for a in range(0, self.n, self.bs):
            i = order[a:a + self.bs]
            xb = self.layout(self.X[i])
            out = [dihedral_augment(xb, self.gen) if self.augment else xb]
            if self.doy is not None:
                out.append(self.doy[i])
            out.append(self.y[i])
            yield out
