"""
Right-censored times: the censored likelihood against two naive fits
====================================================================

The data are 7,871 residents of a county aged 50 or more, followed from a blood test
for up to 14 years (Dispenzieri et al., 2012; the ``flchain`` data of the R package
``survival``). For each we know the age, sex, the year of the test, two serum
free light chain values, creatinine, and either the time until death or the time
until follow-up ended alive. 72 % were still alive at the end: their time of death is
only known to exceed the follow-up time. That target is right-censored.

Three ways to fit a Weibull head to it:

* :class:`kleros.layers.IndependentRightCensoredWeibull` uses the right-censored
  likelihood: an observed death contributes its log density, a censored time the log
  probability of surviving past it.
* :class:`kleros.layers.IndependentWeibull` on every row treats a censored time as a
  death at that time.
* :class:`kleros.layers.IndependentWeibull` on deaths only drops the censored rows.

Both naive fits predict deaths far too early. The check needs no model: the
Kaplan-Meier estimate of the survival curve of held-out residents uses the censored
times correctly, and a calibrated head's mean predicted survival curve should follow it.
"""

# %%
# Download the data
# -----------------
# The file is cached in ``~/.cache/kleros`` and checked against its SHA-256. The
# ``chapter`` column, the cause of death, is known only after the outcome and is not
# used. Creatinine is missing for 17 % of the residents: it enters as 0 with an
# indicator. Three residents with a follow-up time of 0 are dropped.
import csv
import hashlib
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
    "https://vincentarelbundock.github.io/Rdatasets/csv/survival/flchain.csv",
    "flchain.csv",
    "a96bcc58addb4c127e5012c5974aec8c7daf66123ddb104f309a78f158daa563",
)
rows = list(csv.DictReader(path.open()))


def column(name: str) -> torch.Tensor:
    return torch.tensor(
        [float(r[name]) if r[name] not in ("", "NA") else float("nan") for r in rows]
    )


creatinine = column("creatinine")
x = torch.stack(
    [
        column("age"),
        torch.tensor([float(r["sex"] == "M") for r in rows]),
        column("sample.yr"),
        column("kappa").log(),
        column("lambda").log(),
        torch.nan_to_num(creatinine.log(), nan=0.0),
        creatinine.isnan().float(),
        column("mgus"),
    ],
    -1,
)
t = column("futime") / 365.25  # years
death = column("death")  # 1 = death observed, 0 = alive at the end of follow-up
keep = t > 0
x, t, death = x[keep], t[keep], death[keep]
print(f"{len(t)} residents, {death.mean():.0%} deaths observed")

torch.manual_seed(0)
order = torch.randperm(len(t))
train, test = order[: int(0.7 * len(t))], order[int(0.7 * len(t)) :]
x = (x - x[train].mean(0)) / x[train].std(0)


# %%
# Three fits
# ----------
# The censored head takes the indicator ``uncensored`` with the network output; the
# indicator matters only for the loss. ``proj`` maps the features to the head's raw
# inputs.
def fit(head: kleros.layers.DistributionHead, rows: torch.Tensor, censored: bool) -> nn.Module:
    torch.manual_seed(1)
    head.estimate_target_stats_(t[rows])
    proj = nn.Sequential(
        nn.Linear(x.shape[1], 32),
        nn.SiLU(),
        nn.Linear(32, 32),
        nn.SiLU(),
        nn.Linear(32, head.input_size),
    )
    loss_fn = kleros.losses.NLLLoss(head)
    optimizer = torch.optim.Adam(proj.parameters(), lr=3e-3)
    for _ in range(2000):
        batch = rows[torch.randint(len(rows), (512,))]
        optimizer.zero_grad()
        if censored:
            params = head(proj(x[batch]), uncensored=death[batch])
        else:
            params = head(proj(x[batch]))
        loss_fn(params, t[batch]).backward()
        optimizer.step()
    return proj.eval()


censored_head = kleros.layers.IndependentRightCensoredWeibull()
as_deaths_head = kleros.layers.IndependentWeibull()
deaths_only_head = kleros.layers.IndependentWeibull()
fits = {
    "Censored likelihood": (censored_head, fit(censored_head, train, censored=True)),
    "Censoring times as deaths": (as_deaths_head, fit(as_deaths_head, train, censored=False)),
    "Deaths only": (deaths_only_head, fit(deaths_only_head, train[death[train] == 1], False)),
}


# %%
# Kaplan-Meier: the survival curve of held-out residents
# ------------------------------------------------------
# At each death time the estimate multiplies by ``1 - deaths / at risk``; a censored
# resident leaves the risk set without a factor. Deaths are ordered before censored
# times on ties.
def kaplan_meier(time: torch.Tensor, event: torch.Tensor, grid: torch.Tensor) -> torch.Tensor:
    by_event = torch.sort(-event, stable=True).indices
    order = by_event[torch.sort(time[by_event], stable=True).indices]
    at_risk = len(time) - torch.arange(len(time))
    curve = torch.cumprod(1 - event[order] / at_risk, 0)
    passed = torch.searchsorted(time[order].contiguous(), grid, right=True)
    return torch.where(passed > 0, curve[(passed - 1).clamp(min=0)], torch.ones_like(grid))


grid = torch.linspace(0, 13, 131)
km = kaplan_meier(t[test], death[test], grid)

# %%
# Scores on held-out residents
# ----------------------------
# Every fit is scored with the censored log score: the right-censored NLL of the test
# targets under its Weibull distribution. A fit trained on deaths only puts almost no
# mass on long times, so a resident still alive after them gets a survival probability
# near 0 and an enormous NLL. The predicted survival curves are averaged over the test residents and
# compared with Kaplan-Meier between 0.5 and 12 years. The last column is the median
# over the residents of each one's predicted median lifetime from the test.
within = (grid >= 0.5) & (grid <= 12)
curves = {}
print(f"{'fit':26} {'censored NLL':>13} {'max |S - KM|':>13} {'median':>12}")
with torch.no_grad():
    for name, (head, proj) in fits.items():
        params = head(proj(x[test]))
        # The same Weibull distribution, read by the censored head with the test indicator.
        scored = {
            "scale": params["scale"],
            "concentration": params["concentration"],
            "uncensored": death[test],
        }
        nll = censored_head.nll(scored, t[test]).mean()
        wide = {k: v[None].expand(len(grid), -1) for k, v in scored.items()}
        curves[name] = 1 - censored_head.cdf(wide, grid[:, None].expand_as(wide["scale"])).mean(1)
        gap = (curves[name] - km)[within].abs().max()
        median = censored_head.quantile(scored, 0.5).median()
        print(f"{name:26} {nll:13.4g} {gap:13.3f} {median:10.1f} y")

# %%
# Mean predicted survival against Kaplan-Meier
# --------------------------------------------
# The censored likelihood follows the Kaplan-Meier curve. Both naive fits predict that
# most residents die within 13 years, where Kaplan-Meier keeps 70 % of them alive: each
# treats the end of follow-up as if it were the end of life.
fig, ax = plt.subplots(figsize=(7, 4))
ax.step(grid, km, where="post", color="black", linewidth=2, label="Kaplan-Meier (test)")
for name, curve in curves.items():
    ax.plot(grid, curve, label=name)
ax.set_xlabel("years since the blood test")
ax.set_ylabel("probability of being alive")
ax.set_ylim(0, 1.02)
ax.legend(fontsize=8)
fig.tight_layout()
plt.show()
