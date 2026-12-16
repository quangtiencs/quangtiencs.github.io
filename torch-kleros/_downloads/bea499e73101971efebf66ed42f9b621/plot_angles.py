r"""
Angles across the cut: normal against von Mises
===============================================

An angle has no ends: 179 degrees is next to -179 degrees. The data are hourly readings
of a weather station from 2009 to 2016, 70,000 hours (Max Planck Institute for
Biogeochemistry, Jena; CC BY 4.0). The task is the wind direction one hour ahead, from
the direction, speed, pressure, temperature and humidity now and the time of day and
year. Written as an angle in :math:`(-\pi, \pi]`, the most frequent directions, from
the south-west, lie right at the cut.

A normal head on the raw angle treats the two sides of the cut as far apart: near it, it
predicts a mean in the middle of the circle, the opposite direction.
:class:`kleros.layers.IndependentVonMises` wraps around and learns a concentration that
follows the wind speed. :mod:`kleros.metrics` then shows what is left: the von Mises
head is far better, and the shape of its distribution is still not quite that of the
data.
"""

# %%
# Download the hourly readings
# ----------------------------
# The archive is cached in ``~/.cache/kleros`` and checked against its SHA-256. Rows at
# every full hour are kept; the few readings with a wind speed of -9999, and the few
# hours whose neighbours are not exactly one and three hours away, are dropped below.
import csv
import datetime
import hashlib
import io
import math
import urllib.request
import zipfile
from pathlib import Path

import matplotlib.pyplot as plt
import torch
import torch.nn as nn

import kleros


def fetch(url: str, name: str, sha256: str) -> Path:
    path = Path.home() / ".cache" / "kleros" / name
    if not path.exists():
        path.parent.mkdir(parents=True, exist_ok=True)
        with urllib.request.urlopen(url, timeout=120) as response:
            path.write_bytes(response.read())
    digest = hashlib.sha256(path.read_bytes()).hexdigest()
    if digest != sha256:
        raise RuntimeError(f"{path} has SHA-256 {digest}, expected {sha256}: delete it and rerun")
    return path


path = fetch(
    "https://storage.googleapis.com/tensorflow/tf-keras-datasets/jena_climate_2009_2016.csv.zip",
    "jena_climate_2009_2016.csv.zip",
    "63d757501e92284a7de7cdbef0337f03b24e13ead7ac2b5b8c86a18d8e38ba5b",
)
with zipfile.ZipFile(path) as archive:
    text = io.TextIOWrapper(archive.open("jena_climate_2009_2016.csv"), encoding="utf-8")
    reader = csv.reader(text)
    column = {name: i for i, name in enumerate(next(reader))}
    rows = [r for r in reader if r[0][14:16] == "00"]  # "dd.mm.yyyy hh:00:00"


def values(name: str) -> torch.Tensor:
    return torch.tensor([float(r[column[name]]) for r in rows])


stamp = [datetime.datetime.strptime(r[0], "%d.%m.%Y %H:%M:%S") for r in rows]
hours = torch.tensor([(s - stamp[0]).total_seconds() / 3600 for s in stamp])
year = torch.tensor([int(r[0][6:10]) for r in rows])
hour = torch.tensor([float(r[0][11:13]) for r in rows])
day = torch.tensor([float(r[0][0:2]) + 31 * (float(r[0][3:5]) - 1) for r in rows])
speed, pressure = values("wv (m/s)"), values("p (mbar)")
angle = torch.remainder(values("wd (deg)") * math.pi / 180 + math.pi, 2 * math.pi) - math.pi


# %%
# Inputs now, target one hour ahead
# ---------------------------------
# Training uses 2009 to 2014, testing 2015 and 2016.
def cyclic(v: torch.Tensor, period: float) -> list[torch.Tensor]:
    return [torch.sin(2 * math.pi * v / period), torch.cos(2 * math.pi * v / period)]


now = torch.stack(
    [
        torch.sin(angle),
        torch.cos(angle),
        speed.clamp(min=0).log1p(),
        pressure,
        pressure - torch.roll(pressure, 3),  # the change over three hours
        values("T (degC)"),
        values("rh (%)"),
        *cyclic(hour, 24),
        *cyclic(day, 372),
    ],
    -1,
)
x, y = now[3:-1], angle[4:, None]
valid = (
    (speed[3:-1] >= 0)
    & (speed[4:] >= 0)
    & (hours[4:] - hours[3:-1] == 1)  # the target is exactly one hour ahead
    & (hours[3:-1] - hours[:-4] == 3)  # the pressure change spans exactly three hours
)
x, y, target_year = x[valid], y[valid], year[4:][valid]
current = angle[3:-1][valid]  # the direction now, known when predicting
train, test = target_year <= 2014, target_year >= 2015
x = (x - x[train].mean(0)) / x[train].std(0)
print(f"{int(train.sum())} training hours, {int(test.sum())} test hours")


# %%
# Fit both heads
# --------------
def fit(head: kleros.layers.DistributionHead) -> nn.Module:
    torch.manual_seed(0)
    model = nn.Sequential(
        nn.Linear(x.shape[1], 64),
        nn.SiLU(),
        nn.Linear(64, 64),
        nn.SiLU(),
        nn.Linear(64, head.input_size),
        head,
    )
    loss_fn = kleros.losses.NLLLoss(head)
    optimizer = torch.optim.Adam(model.parameters(), lr=3e-3)
    x_train, y_train = x[train], y[train]
    for _ in range(3000):
        batch = torch.randint(len(y_train), (1024,))
        optimizer.zero_grad()
        loss_fn(model(x_train[batch]), y_train[batch]).backward()
        optimizer.step()
    return model.eval()


heads = {
    "Normal on the angle": kleros.layers.IndependentNormal(event_shape=1),
    "Von Mises": kleros.layers.IndependentVonMises(event_shape=1),
}
models = {name: fit(head) for name, head in heads.items()}


# %%
# Errors on the circle, calibration and scores
# --------------------------------------------
# The angular error is the shortest arc between the predicted mean direction and the
# observed one, over all hours and over the hours whose direction now lies within 0.5
# rad of the cut. Coverage and the PIT come from each head's own cdf and quantiles.
def arc(a: torch.Tensor, b: torch.Tensor) -> torch.Tensor:
    return (torch.remainder(a - b + math.pi, 2 * math.pi) - math.pi).abs()


y_test = y[test]
now_test = current[test]
near_cut = arc(now_test, torch.full_like(now_test, math.pi)) < 0.5  # blowing from the cut now
errors, scores, pits = {}, {}, {}
print(f"{'head':20} {'NLL':>6} {'error':>6} {'near cut':>9} {'50% cov.':>9} {'90% cov.':>9}")
with torch.no_grad():
    for name, model in models.items():
        head, params = heads[name], model(x[test])
        nll = head.nll(params, y_test).mean()
        errors[name] = arc(head.mean(params), y_test)[:, 0]
        scores[name] = -head.log_prob(params, y_test)[:, 0]
        cover = kleros.metrics.coverage(head, params, y_test, levels=(0.5, 0.9))
        g = torch.Generator().manual_seed(1)
        pits[name] = kleros.metrics.pit(head, params, y_test, generator=g)[:, 0]
        c50, c90 = cover.float().mean((0, 1)).tolist()
        err, err_cut = errors[name].mean(), errors[name][near_cut].mean()
        print(f"{name:20} {nll:6.3f} {err:6.3f} {err_cut:9.3f} {c50:9.3f} {c90:9.3f}")

# %%
# Where the normal head fails, and what the von Mises head misses
# ---------------------------------------------------------------
# Left: the log score (NLL, lower is better) grouped by the direction *now*. Grouping by
# the observed direction instead would favour whichever head puts its mass where the
# targets fell, the "forecaster's dilemma" (Lerch et al., 2017); the direction now is
# known when predicting, so the comparison stays fair. Away from the cut the two heads
# are close; around it the von Mises head is far better, where the normal head jumps
# across the circle. Right: the PIT of held-out hours. The von Mises PIT has a hump in the middle:
# the next hour's direction lies close to the predicted one more often than a von Mises
# distribution allows, so its 50 % arcs cover more than half of the hours, while its
# 90 % arcs hold their level. The normal PIT is skewed, the mark of a biased mean. The
# scores say which head to use; the PIT says how far to trust its intervals.
fig, (ax_score, ax_pit) = plt.subplots(1, 2, figsize=(11, 3.8))
edges = torch.linspace(-math.pi, math.pi, 13)
centres = (edges[1:] + edges[:-1]) / 2
bin_of = torch.bucketize(now_test, edges[1:-1])
for name, score in scores.items():
    by_bin = [score[bin_of == b].mean() for b in range(len(centres))]
    ax_score.plot(centres * 180 / math.pi, by_bin, marker="o", markersize=3, label=name)
    ax_pit.hist(pits[name].numpy(), bins=20, range=(0, 1), density=True, histtype="step")
ax_score.set_xlabel("direction now (degrees; the cut is at -180 and 180)")
ax_score.set_ylabel("NLL one hour ahead")
ax_score.legend(fontsize=8)
ax_pit.axhline(1.0, color="black", linestyle="--", linewidth=1)
ax_pit.set_xlabel("PIT of held-out hours (dashed: calibrated)")
ax_pit.set_ylabel("density")
fig.tight_layout()
plt.show()
