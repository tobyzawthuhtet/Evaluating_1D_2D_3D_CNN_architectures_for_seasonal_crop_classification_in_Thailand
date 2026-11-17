"""Software tests (synthetic data only) for patch conventions, models, phenology, inference."""
import numpy as np
import pytest
import torch
from scipy import ndimage

from src.common.config import load_config
from src.evaluation.inference import crop_constrained
from src.evaluation.metrics import classification_metrics
from src.features.patches import SampleBuilder
from src.features.phenology import phenology_features, week_positions
from src.models.networks import INPUT_KIND, build_model, n_params
from src.training.experiments import dedupe, experiment_runs


def test_size8_filter_footprint_is_minus4_plus3():
    a = np.zeros((20, 20), np.uint8)
    a[10, 10] = 1
    m = ndimage.maximum_filter(a, size=8, mode="constant", cval=0)
    rows = np.flatnonzero(m[:, 10])
    # anchors whose footprint (r-4..r+3) contains row 10 are r = 7..14
    assert rows.min() == 7 and rows.max() == 14


@pytest.mark.parametrize("name", ["cnn1d", "cnn1d_lstm", "cnn2d", "cnn3d", "cnn3d_doy"])
@pytest.mark.parametrize("T", [1, 2, 5, 22])
def test_models_forward_backward(name, T):
    cfg = load_config()["models"]
    B, K = 6, 8
    m = build_model(name, 6, T, K, cfg)
    kind = INPUT_KIND[name]
    x = {"pixel": torch.randn(B, 6, T), "patch2d": torch.randn(B, 6 * T, 8, 8),
         "patch3d": torch.randn(B, 6, T, 8, 8)}[kind]
    inputs = (x, torch.randn(B, 6)) if name == "cnn3d_doy" else (x,)
    out = m(*inputs)
    assert out.shape == (B, K)                                  # one logit per class
    loss = torch.nn.functional.cross_entropy(out, torch.randint(0, K, (B,)))
    loss.backward()
    assert all(p.grad is not None for p in m.parameters() if p.requires_grad)
    assert n_params(m) > 0


def test_sample_builder_shapes_and_truncation():
    rng = np.random.default_rng(0)
    raw = rng.integers(-3000, 9000, (5, 10, 6, 8, 8)).astype(np.int16)
    raw[:, 3, :4] = -32768                                      # a cloudy week
    sb = SampleBuilder(T_use=6, bands=["NDVI", "VV"], smoothing=None).fit(raw)
    x, info = sb.transform(raw)
    assert x.shape == (5, 6, 2, 8, 8) and np.isfinite(x).all()
    assert SampleBuilder.shape_for(x, "pixel").shape == (5, 2, 6)
    assert SampleBuilder.shape_for(x, "patch2d").shape == (5, 12, 8, 8)
    assert SampleBuilder.shape_for(x, "patch3d").shape == (5, 2, 6, 8, 8)
    assert SampleBuilder.shape_for(x, "flat").shape == (5, 12)
    # truncation happens before filling: weeks >= 6 cannot influence the result
    raw2 = raw.copy()
    raw2[:, 6:] = 0
    x2, _ = sb.transform(raw2)
    assert np.allclose(x, x2)


def test_phenology_v2_stages_detected_independently():
    t = np.arange(10)
    pos = week_positions([7 * i for i in range(10)], 70, 10)
    bell = 0.2 + 0.6 * np.exp(-((t - 4) ** 2) / 4)             # full cycle
    rising = np.linspace(0.2, 0.8, 10)                          # still greening at the end
    harvest = np.r_[np.full(4, 0.8), np.linspace(0.8, 0.2, 6)]  # planted earlier, harvested now
    flat = np.full(10, 0.35)                                    # built-up / water / evergreen
    v, ok = phenology_features(np.stack([bell, rising, harvest, flat]).astype(np.float32), pos)
    assert ok[0].all() and v[0, 0] < v[0, 1] < v[0, 2]          # bell: all three, in order
    assert ok[1].tolist() == [1, 0, 0]                          # rising: green-up only, peak undefined
    assert ok[2].tolist() == [0, 1, 1] and v[2, 2] > v[2, 1]    # harvest: peak at start + senescence (v1 lost it)
    assert not ok[3].any() and (v[3] == -1).all()               # flat: nothing


def test_crop_constrained_replaces_only_unknown():
    codes = [1, 2, 3, 4, 5, 6, 11, 12]
    p = np.array([[.1, .05, .05, .05, 0, 0, 0, .75],     # unknown wins -> best crop = cassava
                  [.1, .6, .1, .1, 0, 0, 0, .1],         # corn stays
                  [0, 0, 0, 0, .1, 0, .2, .7]])          # unknown wins, crops all 0 -> first crop by argmax
    o, c = crop_constrained(p, codes)
    assert list(o) == [12, 2, 12] and c[0] == 1 and c[1] == 2 and c[2] in (1, 2, 3, 4)


def test_metrics_absent_class_is_nan_not_zero():
    m = classification_metrics(np.array([0, 0, 1]), np.array([0, 1, 1]), ["a", "b", "c"])
    assert np.isnan(m["per_class"]["c"]["f1"]) and m["overall_accuracy"] == pytest.approx(2 / 3)


def test_experiment_counts():
    ts = {"cool": 18, "hot": 13, "wet": 22}
    assert len(experiment_runs("A", ts, [42, 123, 2026])) == 6 * 3 * 3
    assert len(experiment_runs("E", ts, [42, 123, 2026])) == 5 * 3 * 3
    c = experiment_runs("C", ts, [42])
    allr, dup = dedupe(experiment_runs("A", ts, [42]) + c)
    assert dup >= 6 * 3                                         # C nested6 == A


def test_dihedral_augment_is_a_rotation_or_flip_per_sample():
    from src.features.store import dihedral_augment

    g = torch.Generator().manual_seed(0)
    x = torch.randn(64, 3, 5, 8, 8)
    y = dihedral_augment(x, g)
    for i in range(len(x)):
        cands = [torch.rot90(v, k, dims=(-2, -1)) for v in (x[i], torch.flip(x[i], dims=(-1,))) for k in range(4)]
        assert any(torch.equal(y[i], c) for c in cands)
    assert not torch.equal(x, y)                                 # something was transformed


def test_class_weights_inverse_frequency_mean_one():
    from src.training.full_runner import class_weights

    y = np.array([0] * 90 + [1] * 10)
    w = class_weights(y, 3, cap=20.0)
    assert w[2] == 0 and np.isclose(w[:2].mean(), 1.0) and w[1] > w[0]


def test_class_weighting_changes_run_identity():
    from dataclasses import replace

    from src.training.experiments import RunSpec
    from src.training.full_runner import config_key

    r = RunSpec("A", "cnn2d", "cool", 18, ("NDVI",), 42)
    rc = replace(r, class_weighting=True)
    assert rc.run_id.endswith("_cw_s42") and config_key(r) != config_key(rc)
