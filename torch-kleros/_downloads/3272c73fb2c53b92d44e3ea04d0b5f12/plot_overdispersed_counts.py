"""
Overdispersed counts: Poisson against negative binomial, checked with the PIT
=============================================================================

The data are the hourly rentals of a bike-sharing system over two years, 17,379 hours,
with the hour, the day, the season and the weather (Fanaee-T and Gama, 2013; UCI Machine
Learning Repository, CC BY 4.0). Counts vary far more than a Poisson model allows: the
variance is 174 times the mean, and the hour and the weather explain only part of it.

A Poisson head fits the mean but its intervals are much too narrow. A negative binomial
head learns the extra variance through its ``concentration``. The loss says one is
better; :mod:`kleros.metrics` says *how* the other is wrong: the probability integral
transform (PIT) of held-out hours is U-shaped for the Poisson head, its targets landing
in the tails, and flat for the negative binomial head. For counts the PIT is drawn
between ``P(Y < y)`` and ``P(Y <= y)``, otherwise it would not be flat even for the
true model.
"""

# %%
# Download the hourly counts
# --------------------------
# The file is cached in ``~/.cache/kleros`` and checked against its SHA-256.
import csv
import hashlib
import math
import urllib.request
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
    "https://archive.ics.uci.edu/static/public/275/data.csv",
    "bike_sharing_hourly.csv",
    "e03de4ee4ef4dc376ac6e04bf829673c6269e8eba5c60fa121640fa2f829504f",
)
rows = list(csv.DictReader(path.open()))


def features(r: dict[str, str]) -> list[float]:
    hour, month, weekday = int(r["hr"]), int(r["mnth"]), int(r["weekday"])
    cyclic = [
        f(2 * math.pi * k * v / period)
        for v, period, ks in ((hour, 24, (1, 2, 3)), (month, 12, (1,)), (weekday, 7, (1,)))
        for k in ks
        for f in (math.sin, math.cos)
    ]
    other = ("yr", "holiday", "workingday", "weathersit", "temp", "atemp", "hum", "windspeed")
    return cyclic + [float(r[c]) for c in other]


x = torch.tensor([features(r) for r in rows])
y = torch.tensor([[float(r["cnt"])] for r in rows])
print(f"{len(y)} hours, mean {y.mean():.1f}, variance {y.var():.0f}")

torch.manual_seed(0)
order = torch.randperm(len(y))
train, test = order[: int(0.8 * len(y))], order[int(0.8 * len(y)) :]
x = (x - x[train].mean(0)) / x[train].std(0)


# %%
# Fit both heads with the same network
# ------------------------------------
# Both heads are scale-only on ``rate``: ``estimate_target_stats_`` divides by the mean
# count, while ``y`` stays an integer.
def fit(head: kleros.layers.DistributionHead) -> nn.Module:
    torch.manual_seed(1)
    head.estimate_target_stats_(y[train])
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
    for _ in range(2000):
        batch = train[torch.randint(len(train), (1024,))]
        optimizer.zero_grad()
        loss_fn(model(x[batch]), y[batch]).backward()
        optimizer.step()
    return model.eval()


heads = {
    "Poisson": kleros.layers.IndependentPoisson(event_shape=1),
    "Negative binomial": kleros.layers.IndependentNegativeBinomial(event_shape=1),
}
models = {name: fit(head) for name, head in heads.items()}

# %%
# Calibration and scores on held-out hours
# ----------------------------------------
# The coverage of the central 50 % and 90 % intervals should match their levels; the
# interval score charges the width of the 90 % interval and every count outside it.
print(f"{'head':18} {'NLL':>6} {'50% cov.':>9} {'90% cov.':>9} {'90% score':>10}")
pits = {}
with torch.no_grad():
    for name, model in models.items():
        head, params, target = heads[name], model(x[test]), y[test]
        nll = head.nll(params, target).mean()
        cover = kleros.metrics.coverage(head, params, target, levels=(0.5, 0.9))
        score = kleros.metrics.interval_score(head, params, target, level=0.9).mean()
        g = torch.Generator().manual_seed(2)
        pits[name] = kleros.metrics.pit(head, params, target, generator=g)[:, 0]
        c50, c90 = cover.float().mean((0, 1)).tolist()
        print(f"{name:18} {nll:6.2f} {c50:9.3f} {c90:9.3f} {score:10.1f}")

# %%
# PIT histograms
# --------------
# A calibrated head gives a flat histogram at density 1, with a tenth of the hours below
# 0.1 and a tenth above 0.9. The Poisson head puts far more there: its intervals are too
# narrow.
for name, u in pits.items():
    low, high = (u < 0.1).float().mean(), (u > 0.9).float().mean()
    print(f"{name:18} below 0.1: {low:.2f}, above 0.9: {high:.2f}")
fig, axes = plt.subplots(1, 2, figsize=(10, 3.6), sharey=True)
for ax, (name, u) in zip(axes, pits.items(), strict=True):
    ax.hist(u.numpy(), bins=20, range=(0, 1), density=True, color="C0", alpha=0.8)
    ax.axhline(1.0, color="black", linestyle="--", linewidth=1, label="calibrated")
    ax.set_title(name)
    ax.set_xlabel("PIT of held-out hours")
axes[0].set_ylabel("density")
axes[0].legend(fontsize=8)
fig.tight_layout()
plt.show()
