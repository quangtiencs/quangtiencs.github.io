"""
Doctor visits: zero-inflated Poisson against the published count models
========================================================================

The data are 4,406 people aged 66 or more, covered by Medicare, from the US National
Medical Expenditure Survey of 1987-88 (Deb and Trivedi [2]_; the ``NMES1988`` data of
the R package ``AER``). The target is the number of visits to a physician's office. Its
mean is 5.8, but 683 people (15.5 %) never went: more zeros than a Poisson count of that
mean allows.

Zeileis, Kleiber and Jackman [1]_ fitted a Poisson, a negative binomial, a hurdle and a
zero-inflated negative binomial regression to these data with the R packages ``MASS``
and ``pscl``, and published the log-likelihood and the expected number of zeros of each
(their Table 2). A head with a linear projection is the same regression: its raw
output is the linear predictor, and ``"positive_exp"`` is the log link. This example
fits the same models by maximum likelihood with
:class:`kleros.layers.IndependentPoisson`,
:class:`kleros.layers.IndependentNegativeBinomial` and
:class:`kleros.layers.IndependentZeroInflatedNegativeBinomial`, sets their results next
to the published ones, and adds the model that the paper does not fit:
:class:`kleros.layers.IndependentZeroInflatedPoisson`, a gate for structural zeros on
top of a Poisson count.

References
----------
.. [1] Zeileis, A., Kleiber, C. and Jackman, S. (2008). Regression models for count
   data in R. Journal of Statistical Software, 27(8), 1-25.
   :doi:`10.18637/jss.v027.i08`
.. [2] Deb, P. and Trivedi, P. K. (1997). Demand for medical care by the elderly: a
   finite mixture approach. Journal of Applied Econometrics, 12(3), 313-336.
   :doi:`10.1002/(SICI)1099-1255(199705)12:3%3C313::AID-JAE440%3E3.0.CO;2-G`
.. [3] Kleiber, C. and Zeileis, A. (2016). Visualizing count data regressions using
   rootograms. The American Statistician, 70(3), 296-303. :arxiv:`1605.01311`
"""

# %%
# Download the data
# -----------------
# The file is cached in ``~/.cache/kleros`` and checked against its SHA-256. The
# regressors are those of [1]_: the number of hospital stays, self-perceived health
# (poor or excellent, against average), the number of chronic conditions, gender, years
# of education and private insurance. They enter unscaled, so that the coefficients
# compare with the published ones.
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
    "https://vincentarelbundock.github.io/Rdatasets/csv/AER/NMES1988.csv",
    "NMES1988.csv",
    "cbaf6eb0ae09f36ef6ff64efe6e31c1e2e18e2c0b95d5813a9ebb63ded19fd3f",
)
rows = list(csv.DictReader(path.open()))
names = ["hosp", "healthpoor", "healthexcellent", "numchron", "gendermale", "school"]
names.append("privinsyes")
x = torch.tensor(
    [
        [
            float(r["hospital"]),
            float(r["health"] == "poor"),
            float(r["health"] == "excellent"),
            float(r["chronic"]),
            float(r["gender"] == "male"),
            float(r["school"]),
            float(r["insurance"] == "yes"),
        ]
        for r in rows
    ],
    dtype=torch.float64,
)
y = torch.tensor([float(r["visits"]) for r in rows], dtype=torch.float64)
print(f"{len(y)} people, mean {y.mean():.2f} visits, {int((y == 0).sum())} with none")

# %%
# A head with a linear projection is a regression
# -----------------------------------------------
# Each distribution parameter gets its own linear map of the regressors it uses, in the
# order of the head's raw layout (:meth:`~kleros.layers.DistributionHead.param_specs`).
# As in [1]_, the mean count uses all seven regressors, the gate of the zero-inflated
# heads five of them (hospital stays, chronic conditions, private insurance, education,
# gender), and the concentration of the negative binomial is one number for everyone.
# Every model is fitted on all the data in float64 by L-BFGS, as a regression package
# would.
ZERO_PART = [0, 3, 6, 5, 4]  # hosp, numchron, privinsyes, school, gendermale


class Linear(nn.Module):
    """``bias + x[:, columns] @ weight``, zero at the start; a constant without columns."""

    def __init__(self, columns: list[int]):
        super().__init__()
        self.columns = columns
        self.bias = nn.Parameter(torch.zeros(1))
        self.weight = nn.Parameter(torch.zeros(len(columns)))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.bias + x[:, self.columns] @ self.weight


class Regression(nn.Module):
    """One linear map per distribution parameter, assembled in the raw layout."""

    def __init__(self, head: kleros.layers.DistributionHead, columns: dict[str, list[int]]):
        super().__init__()
        self.maps = nn.ModuleDict({name: Linear(columns[name]) for name in head.param_specs()})

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return torch.stack([m(x) for m in self.maps.values()], -1)


ALL = list(range(7))
models = {
    "Poisson": (kleros.layers.IndependentPoisson(), {"rate": ALL}),
    "Negative binomial": (
        kleros.layers.IndependentNegativeBinomial(),
        {"rate": ALL, "concentration": []},
    ),
    "Zero-inflated Poisson": (
        kleros.layers.IndependentZeroInflatedPoisson(),
        {"gate_logits": ZERO_PART, "rate": ALL},
    ),
    "Zero-inflated NB": (
        kleros.layers.IndependentZeroInflatedNegativeBinomial(),
        {"gate_logits": ZERO_PART, "rate": ALL, "concentration": []},
    ),
}


def fit(head: kleros.layers.DistributionHead, proj: nn.Module) -> None:
    """Maximise the log-likelihood of all the data with L-BFGS."""
    optimizer = torch.optim.LBFGS(
        proj.parameters(), max_iter=2000, tolerance_grad=1e-10, line_search_fn="strong_wolfe"
    )

    def closure() -> torch.Tensor:
        optimizer.zero_grad()
        loss = head.nll(head(proj(x)), y).sum()
        loss.backward()
        return loss

    for _ in range(3):
        optimizer.step(closure)


fits = {}
for name, (head, columns) in models.items():
    head = head.double()
    proj = Regression(head, columns).double()
    with torch.no_grad():
        proj.maps["rate"].bias.fill_(y.mean().log())
    fit(head, proj)
    fits[name] = (head, proj)

# %%
# Log-likelihood and expected zeros, next to the published fits
# --------------------------------------------------------------
# The expected number of zeros is the sum over people of the predicted probability of
# no visit, ``exp(log_prob(params, 0))``. The published values are those of Table 2 of
# [1]_; the paper fits no zero-inflated Poisson model.
#
# The three published models come out with the same log-likelihood to the printed
# digit and the same expected zeros. The zero-inflated Poisson head expects 682 zeros
# for the 683 observed, which the Poisson model (47) misses entirely, and its
# log-likelihood lies between those of the Poisson and the negative binomial models: the
# gate accounts for the people who never go, but the visits of the others still spread
# more than a Poisson count does.
published = {
    "Poisson": (-17971.6, 47),
    "Negative binomial": (-12170.6, 608),
    "Zero-inflated Poisson": (None, None),
    "Zero-inflated NB": (-12090.7, 709),
}
print(f"observed zeros: {int((y == 0).sum())}")
print(f"{'model':22} {'log L':>10} {'published':>10} {'zeros':>6} {'published':>10}")
expected_counts = {}
support = torch.arange(0, 31, dtype=torch.float64)
with torch.no_grad():
    for name, (head, proj) in fits.items():
        params = head(proj(x))
        log_lik = float(head.log_prob(params, y).sum())
        mass = head.log_prob(
            {k: v[:, None].expand(-1, len(support)) for k, v in params.items()},
            support.expand(len(y), -1),
        ).exp()
        expected_counts[name] = mass.sum(0)
        zeros = float(expected_counts[name][0])
        ref_ll, ref_zeros = published[name]
        ref_ll_text = "-" if ref_ll is None else f"{ref_ll:.1f}"
        ref_zeros_text = "-" if ref_zeros is None else str(ref_zeros)
        print(f"{name:22} {log_lik:10.1f} {ref_ll_text:>10} {zeros:6.0f} {ref_zeros_text:>10}")

# %%
# The coefficients of the zero-inflated negative binomial
# --------------------------------------------------------
# The mean count of the base and the logit of the probability of a structural zero, as
# Table 2 of [1]_ lists them (rounded to three digits there). The gate of the head is
# the zero-inflation model of ``pscl``: ``gate_logits`` is the logit of the probability
# of a structural zero, and ``concentration`` is the ``theta`` of its negative binomial.
head, proj = fits["Zero-inflated NB"]
published_count = [1.194, 0.201, 0.285, -0.319, 0.129, -0.080, 0.021, 0.126]
published_zero = [-0.047, -0.800, -1.248, -1.176, -0.084, 0.648]
count = torch.cat([proj.maps["rate"].bias, proj.maps["rate"].weight]).tolist()
zero = torch.cat([proj.maps["gate_logits"].bias, proj.maps["gate_logits"].weight]).tolist()
print(f"{'count part':16} {'fitted':>8} {'published':>10}")
for label, fitted, ref in zip(["(Intercept)", *names], count, published_count, strict=True):
    print(f"{label:16} {fitted:8.3f} {ref:10.3f}")
print(f"{'zero part':16} {'fitted':>8} {'published':>10}")
zero_names = ["(Intercept)", *[names[i] for i in ZERO_PART]]
for label, fitted, ref in zip(zero_names, zero, published_zero, strict=True):
    print(f"{label:16} {fitted:8.3f} {ref:10.3f}")
with torch.no_grad():
    theta = float(head(proj(x[:1]))["concentration"][0])
print(f"concentration (theta of pscl): {theta:.3f}")

# %%
# Observed and expected frequencies
# ---------------------------------
# A hanging rootogram [3]_: each bar is the square root of an observed frequency, hung
# from the curve of the square root of the expected frequency, summed over people. A bar
# that ends above zero is a count that the model expects too often, one that ends below
# it a count that it expects too rarely.
#
# The Poisson model expects almost no zeros and too many visits around its mean. The
# zero-inflated Poisson model gets the zeros right but still expects too few people with
# one to three visits and too many with five to ten: a Poisson count of the same mean is
# too narrow for the people who do see a doctor. Both negative binomial models follow
# the whole distribution; the zero-inflated one adds the last few zeros. To fit the
# same heads to a network instead of a regression, replace ``Regression`` with any
# module whose output has ``head.input_size`` columns: the heads, their losses and
# their summaries do not change.
observed = torch.stack([(y == k).sum() for k in support]).double()
fig, axes = plt.subplots(2, 2, figsize=(9, 6), sharex=True, sharey=True)
for ax, (name, expected) in zip(axes.flat, expected_counts.items(), strict=True):
    root = expected.sqrt()
    ax.bar(support, observed.sqrt(), bottom=root - observed.sqrt(), color="#9ecae1", width=0.8)
    ax.plot(support, root, color="#d62728", marker="o", markersize=3)
    ax.axhline(0, color="black", linewidth=0.8)
    ax.set_title(name, fontsize=10)
for ax in axes[1]:
    ax.set_xlabel("number of office visits")
for ax in axes[:, 0]:
    ax.set_ylabel("sqrt(frequency)")
fig.tight_layout()
plt.show()
