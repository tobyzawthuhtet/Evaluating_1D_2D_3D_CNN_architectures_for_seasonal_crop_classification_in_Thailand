"""PyTorch architectures following manuscript Table 2.6 as transcribed in the brief.

All models output one logit per class (no softmax; CrossEntropyLoss applies it).
Documented adjustments (the brief allows padding / adaptive pooling):
* 1D CNN / CNN-LSTM: convolutions use padding=1 ("same") so short early-season
  sequences (T' >= 2) stay valid; MaxPool1d uses ceil_mode so T'=1..3 work.
  BatchNorm1d + ReLU after each convolution, dropout before the dense layers.
* 1D CNN-LSTM: (B, C, T) -> (B, T, C) before the LSTM; the last hidden state
  feeds the dense layers.
* 2D CNN: same-padded 3x3 convs on (B, 6*T, 8, 8), BatchNorm2d, ReLU, one
  MaxPool2d(2,2) -> 4x4, dropout 0.1, Dense 64.
* 3D CNN: same-padded 3x3x3 convs on (B, 6, T, 8, 8), BatchNorm3d, ReLU,
  MaxPool3d(1,2,2) (time preserved), dropout 0.1, Dense 64.
* 3D CNN + DoY: 3D CNN embedding (64) concatenated with DoY values and their
  defined-masks -> small dense layer (16) -> head.
"""
from __future__ import annotations

import torch
from torch import nn


class CNN1D(nn.Module):
    def __init__(self, n_bands: int, T: int, n_classes: int, conv=(16, 32), k=3, dense=(64, 32), dropout=0.1):
        super().__init__()
        self.features = nn.Sequential(
            nn.Conv1d(n_bands, conv[0], k, padding=k // 2), nn.BatchNorm1d(conv[0]), nn.ReLU(),
            nn.Conv1d(conv[0], conv[1], k, padding=k // 2), nn.BatchNorm1d(conv[1]), nn.ReLU(),
            nn.MaxPool1d(2, ceil_mode=True))
        t_out = (T + 1) // 2
        self.head = nn.Sequential(nn.Flatten(), nn.Dropout(dropout), nn.Linear(conv[1] * t_out, dense[0]), nn.ReLU(),
                                  nn.Linear(dense[0], dense[1]), nn.ReLU(), nn.Linear(dense[1], n_classes))

    def forward(self, x):                      # x (B, C, T)
        return self.head(self.features(x))


class CNN1DLSTM(nn.Module):
    def __init__(self, n_bands: int, T: int, n_classes: int, conv=(16, 32), k=3, hidden=128, dense=(64, 32),
                 dropout=0.1):
        super().__init__()
        self.features = nn.Sequential(
            nn.Conv1d(n_bands, conv[0], k, padding=k // 2), nn.BatchNorm1d(conv[0]), nn.ReLU(),
            nn.Conv1d(conv[0], conv[1], k, padding=k // 2), nn.BatchNorm1d(conv[1]), nn.ReLU(),
            nn.MaxPool1d(2, ceil_mode=True))
        self.lstm = nn.LSTM(conv[1], hidden, batch_first=True)
        self.head = nn.Sequential(nn.Dropout(dropout), nn.Linear(hidden, dense[0]), nn.ReLU(),
                                  nn.Linear(dense[0], dense[1]), nn.ReLU(), nn.Linear(dense[1], n_classes))

    def forward(self, x):                      # x (B, C, T)
        f = self.features(x).transpose(1, 2)   # (B, T', 32)
        _, (h, _) = self.lstm(f)
        return self.head(h[-1])


class CNN2D(nn.Module):
    def __init__(self, in_ch: int, n_classes: int, conv=(32, 32, 64), dense=64, dropout=0.1):
        super().__init__()
        layers, c = [], in_ch
        for o in conv:
            layers += [nn.Conv2d(c, o, 3, padding=1), nn.BatchNorm2d(o), nn.ReLU()]
            c = o
        self.features = nn.Sequential(*layers, nn.MaxPool2d(2, 2), nn.Dropout(dropout))
        self.head = nn.Sequential(nn.Flatten(), nn.Linear(c * 4 * 4, dense), nn.ReLU(), nn.Linear(dense, n_classes))

    def forward(self, x):                      # x (B, 6T, 8, 8)
        return self.head(self.features(x))


class _SpatialMean(nn.Module):
    """(B, C, T, H, W) -> (B, C, T): average over space, time kept."""

    def forward(self, x):
        return x.mean(dim=(-2, -1))


class CNN3DBackbone(nn.Module):
    """``head="flatten"`` (Table 2.6): flatten (C x T x 4 x 4) -> Dense. ``head="spatial_pool"``
    (variant, 2026-10-13): average the 4 x 4 positions first -> (C x T) -> Dense; time is preserved
    and the dense layer is 16x smaller (the flattened head held 94 % of the weights and overfitted)."""

    def __init__(self, n_bands: int, T: int, conv=(32, 32, 64), dense=64, dropout=0.1, head: str = "flatten"):
        super().__init__()
        layers, c = [], n_bands
        for o in conv:
            layers += [nn.Conv3d(c, o, 3, padding=1), nn.BatchNorm3d(o), nn.ReLU()]
            c = o
        self.features = nn.Sequential(*layers, nn.MaxPool3d((1, 2, 2)), nn.Dropout(dropout))
        if head == "spatial_pool":
            self.embed = nn.Sequential(_SpatialMean(), nn.Flatten(), nn.Linear(c * T, dense), nn.ReLU())
        elif head == "flatten":
            self.embed = nn.Sequential(nn.Flatten(), nn.Linear(c * T * 4 * 4, dense), nn.ReLU())
        else:
            raise ValueError(head)

    def forward(self, x):                      # x (B, 6, T, 8, 8)
        return self.embed(self.features(x))


class CNN3D(nn.Module):
    def __init__(self, n_bands: int, T: int, n_classes: int, conv=(32, 32, 64), dense=64, dropout=0.1,
                 head: str = "flatten"):
        super().__init__()
        self.backbone = CNN3DBackbone(n_bands, T, conv, dense, dropout, head)
        self.head = nn.Linear(dense, n_classes)

    def forward(self, x):
        return self.head(self.backbone(x))


class CNN3DDoY(nn.Module):
    """3D CNN + phenological DoY vector: input (x, doy) with doy = [values (k), masks (k)]."""

    def __init__(self, n_bands: int, T: int, n_classes: int, n_doy: int = 3, conv=(32, 32, 64), dense=64,
                 doy_dense=16, dropout=0.1, head: str = "flatten"):
        super().__init__()
        self.backbone = CNN3DBackbone(n_bands, T, conv, dense, dropout, head)
        self.doy = nn.Sequential(nn.Linear(2 * n_doy, doy_dense), nn.ReLU())
        self.head = nn.Sequential(nn.Linear(dense + doy_dense, dense), nn.ReLU(), nn.Linear(dense, n_classes))

    def forward(self, x, doy):
        return self.head(torch.cat([self.backbone(x), self.doy(doy)], dim=1))


INPUT_KIND = {"cnn1d": "pixel", "cnn1d_lstm": "pixel", "cnn2d": "patch2d", "cnn3d": "patch3d",
              "cnn3d_doy": "patch3d", "random_forest": "flat"}


def build_model(name: str, n_bands: int, T: int, n_classes: int, cfg: dict, n_doy: int = 3) -> nn.Module:
    m = cfg.get(name, {})
    if name == "cnn1d":
        return CNN1D(n_bands, T, n_classes, tuple(m["conv_channels"]), m["kernel_size"], tuple(m["dense"]), m["dropout"])
    if name == "cnn1d_lstm":
        return CNN1DLSTM(n_bands, T, n_classes, tuple(m["conv_channels"]), m["kernel_size"], m["lstm_hidden"],
                         tuple(m["dense"]), m["dropout"])
    if name == "cnn2d":
        return CNN2D(n_bands * T, n_classes, tuple(m["conv_channels"]), m["dense"], m["dropout"])
    if name == "cnn3d":
        return CNN3D(n_bands, T, n_classes, tuple(m["conv_channels"]), m["dense"], m["dropout"], m.get("head", "flatten"))
    if name == "cnn3d_doy":
        b = cfg["cnn3d"]
        return CNN3DDoY(n_bands, T, n_classes, n_doy, tuple(b["conv_channels"]), b["dense"], m["doy_dense"],
                        b["dropout"], b.get("head", "flatten"))
    raise ValueError(name)


def apply_variant(models_cfg: dict, train_cfg: dict, variant: str) -> tuple[dict, dict]:
    """Model / training config with a named variant from configs/models.yaml ``variants:`` applied."""
    import copy

    if not variant:
        return models_cfg, train_cfg
    v = models_cfg["variants"][variant]
    mc, tc = copy.deepcopy(models_cfg), dict(train_cfg)
    for model, over in v.get("models", {}).items():
        mc[model].update(over)
    tc.update(v.get("training", {}))
    return mc, tc


def trace_shapes(model: nn.Module, *inputs) -> list[tuple[str, tuple]]:
    """Tensor shape after every leaf module (forward hooks) - architecture validation."""
    rows, hooks = [], []
    for name, mod in model.named_modules():
        if len(list(mod.children())) == 0:
            hooks.append(mod.register_forward_hook(
                lambda m, i, o, n=name: rows.append((f"{n} ({m.__class__.__name__})",
                                                     tuple(o[0].shape) if isinstance(o, tuple) else tuple(o.shape)))))
    model.eval()
    with torch.no_grad():
        model(*inputs)
    for h in hooks:
        h.remove()
    return rows


def n_params(model: nn.Module) -> int:
    return sum(p.numel() for p in model.parameters() if p.requires_grad)
