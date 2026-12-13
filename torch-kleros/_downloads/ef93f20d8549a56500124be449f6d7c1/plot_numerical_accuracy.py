r"""
How accurate are the densities, the cdfs and the quantiles?
===========================================================

A served graph can only use a few operations (ONNX has no ``lgamma``, no incomplete gamma
or beta function and no inverse normal cdf), so Kleros computes these special functions
itself, from series, continued fractions and rational approximations that export as plain
arithmetic. This example measures how far they and the distributions built on them are
from SciPy, in float64 and in float32, the precision of a served graph.

The arguments are rounded to the dtype first and SciPy evaluates at the rounded values in
float64, so each error is the function's own, not the rounding of its input. Parameters
stay where SciPy itself is accurate: far in a tail SciPy can be the less accurate of the
two (its truncated normal at a bound 10 000 standard deviations away, for example).

The example needs ``scipy``, which the ``[docs]`` extra installs.
"""

# %%
# The special functions
# ---------------------
# ``kleros._math`` is private; its functions are listed in ``CATALOG.md`` ("Special
# functions") with their methods and documented accuracy. Probabilities (``ndtr``, the
# incomplete gamma and beta functions) are compared in absolute error, the others in
# relative error.
import math

import matplotlib.pyplot as plt
import numpy as np
import torch
from scipy import special, stats

import kleros
from kleros import _math

DTYPES = {"float32": torch.float32, "float64": torch.float64}
LEVELS = np.concatenate([np.geomspace(1e-6, 0.5, 40), 1 - np.geomspace(1e-6, 0.5, 40)[::-1]])


def rounded(dtype: torch.dtype, *arrays: np.ndarray) -> list[np.ndarray]:
    return [torch.as_tensor(a, dtype=dtype).double().numpy() for a in arrays]


def gamma_args() -> tuple[np.ndarray, np.ndarray]:
    a = np.repeat(np.geomspace(0.1, 200, 25), LEVELS.size)
    return a, special.gammaincinv(a, np.tile(LEVELS, 25))


def beta_args() -> tuple[np.ndarray, ...]:
    grid = np.geomspace(0.2, 200, 8)
    a, b = (g.ravel() for g in np.meshgrid(grid, grid, indexing="ij"))
    a, b = np.repeat(a, LEVELS.size), np.repeat(b, LEVELS.size)
    x = special.betaincinv(a, b, np.tile(LEVELS, grid.size**2))
    return a, b, x


def special_errors(dtype: torch.dtype) -> dict[str, float]:
    t = lambda v: torch.as_tensor(v, dtype=dtype)  # noqa: E731
    out = {}
    (x,) = rounded(dtype, np.geomspace(1e-4, 1e5, 2000))
    out["lgamma (rel.)"] = np.abs(_math.lgamma(t(x)).double().numpy() / special.gammaln(x) - 1)[
        np.abs(special.gammaln(x)) > 0.1
    ].max()
    (z,) = rounded(dtype, np.linspace(-30, 8, 2000))
    out["ndtr (abs.)"] = np.abs(_math.ndtr(t(z)).double().numpy() - special.ndtr(z)).max()
    (z,) = rounded(dtype, np.linspace(-300, 5, 2000))
    lp = special.log_ndtr(z)
    out["log_ndtr (rel.)"] = np.abs(_math.log_ndtr_safe(t(z)).double().numpy() / lp - 1).max()
    (p,) = rounded(dtype, np.geomspace(1e-30, 0.5, 2000))
    ref = special.ndtri(p)
    got = _math.ndtri(t(p), t(1 - p)).double().numpy()
    keep = np.abs(ref) > 1e-3  # ndtri(0.5) = 0 has no relative error
    out["ndtri (rel.)"] = np.abs(got[keep] / ref[keep] - 1).max()
    a, x = rounded(dtype, *gamma_args())
    got = _math.gammainc(t(a), t(x)).double().numpy()
    out["gammainc (abs.)"] = np.abs(got - special.gammainc(a, x)).max()
    a, b, x = rounded(dtype, *beta_args())
    got = _math.betainc(t(a), t(b), t(x), t(1 - x)).double().numpy()
    out["betainc (abs.)"] = np.abs(got - special.betainc(a, b, x)).max()
    (k,) = rounded(dtype, np.geomspace(1e-3, 1e4, 1000))
    worst = 0.0
    for nu in (0.0, 0.5, 4.5, 50.0):
        ref = np.log(special.ive(nu, k)) - nu * np.log(k)
        got = _math.log_bessel_iv_scaled(nu, t(k)).double().numpy()
        worst = max(worst, (np.abs(got - ref) / np.maximum(np.abs(ref), 1)).max())
    out["log Bessel I (rel.)"] = worst
    (x,) = rounded(
        dtype, np.concatenate([-np.geomspace(1e-8, 30, 500), np.geomspace(1e-8, 30, 500)])
    )
    out["expm1 (rel.)"] = np.abs(_math.expm1(t(x)).double().numpy() / np.expm1(x) - 1).max()
    return out


with torch.no_grad():
    special_table = {name: special_errors(dtype) for name, dtype in DTYPES.items()}

print(f"{'function':22} {'float32':>9} {'float64':>9}")
for fn in special_table["float32"]:
    row = [special_table[d][fn] for d in DTYPES]
    print(f"{fn:22} {row[0]:9.1e} {row[1]:9.1e}")

# %%
# In float32 the errors lie between :math:`2 \cdot 10^{-7}` and :math:`7 \cdot 10^{-6}`,
# a few to a hundred roundings of float32 (about :math:`6 \cdot 10^{-8}`): ``lgamma``
# (Lanczos), ``ndtri`` and the incomplete gamma and beta functions, whose sums of hundreds
# of terms keep about :math:`10^{-5}` in absolute terms, are the least accurate. That is
# the "special" tier of ``CATALOG.md``, enough for quantiles to :math:`10^{-4}` in level.
# In float64 most functions reach :math:`10^{-13}` or better here. The grid stays at
# levels from :math:`10^{-6}` and shapes up to 200; far in the upper tail the fixed
# length of the series of the incomplete gamma function costs float64 up to
# :math:`10^{-7}` (``CATALOG.md``), a length chosen to keep exported graphs small.
#
# The distributions
# -----------------
# For every head with a SciPy counterpart, at a few typical and some extreme distribution
# parameters, three errors, on targets that span the support up to probabilities of
# :math:`10^{-8}` in each tail:
#
# * ``log_prob`` against ``logpdf`` or ``logpmf``, absolute: the relative error of the
#   density. Targets that the dtype rounds onto a bound of the support are left out:
#   Kleros treats the support as open there, SciPy as closed.
# * ``cdf`` against ``cdf``, absolute.
# * The quantiles at levels :math:`10^{-4}` to :math:`1 - 10^{-4}`, as the error in
#   level: how far :math:`q` would have to move for the quantile to be right. A
#   continuous quantile within one representable number of SciPy's counts as exact (the
#   dtype cannot do better); otherwise the error is :math:`|F(Q(q)) - q|`. A count
#   quantile :math:`k` that differs from SciPy's :math:`k^*` has error
#   :math:`q - F(k)` below it and :math:`F(k - 1) - q` above it: the distance from
#   :math:`q` to the jump of the cdf that it was put on the wrong side of.
#
# Each head: the head, SciPy's distribution as a function of the distribution parameters,
# and a few distribution parameters to test.
L = kleros.layers
CASES = {
    "IndependentNormal": (
        L.IndependentNormal(),
        lambda p: stats.norm(p["loc"], p["scale"]),
        [{"loc": 0, "scale": 1}, {"loc": 250, "scale": 0.01}, {"loc": -3, "scale": 40}],
    ),
    "IndependentStudentT(df=3)": (
        L.IndependentStudentT(df=3.0),
        lambda p: stats.t(3.0, p["loc"], p["scale"]),
        [{"loc": 0, "scale": 1}, {"loc": 5, "scale": 0.1}],
    ),
    "IndependentLaplace": (
        L.IndependentLaplace(),
        lambda p: stats.laplace(p["loc"], p["scale"]),
        [{"loc": 0, "scale": 1}, {"loc": 10, "scale": 0.05}],
    ),
    "IndependentLogistic": (
        L.IndependentLogistic(),
        lambda p: stats.logistic(p["loc"], p["scale"]),
        [{"loc": 0, "scale": 1}, {"loc": 10, "scale": 0.05}],
    ),
    "IndependentCauchy": (
        L.IndependentCauchy(),
        lambda p: stats.cauchy(p["loc"], p["scale"]),
        [{"loc": 0, "scale": 1}, {"loc": 10, "scale": 0.05}],
    ),
    "IndependentGumbel": (
        L.IndependentGumbel(),
        lambda p: stats.gumbel_r(p["loc"], p["scale"]),
        [{"loc": 0, "scale": 1}, {"loc": 10, "scale": 0.05}],
    ),
    "IndependentLogNormal": (
        L.IndependentLogNormal(),
        lambda p: stats.lognorm(p["scale"], scale=math.exp(p["loc"])),
        [{"loc": 0, "scale": 1}, {"loc": 3, "scale": 0.05}, {"loc": -2, "scale": 2}],
    ),
    "IndependentGamma": (
        L.IndependentGamma(),
        lambda p: stats.gamma(p["concentration"], scale=p["scale"]),
        [{"concentration": k, "scale": s} for k, s in ((0.3, 1), (2, 1), (40, 0.1), (250, 2))],
    ),
    "IndependentWeibull": (
        L.IndependentWeibull(),
        lambda p: stats.weibull_min(p["concentration"], scale=p["scale"]),
        [{"scale": s, "concentration": k} for s, k in ((1, 0.5), (2, 1.5), (5, 12))],
    ),
    "IndependentBeta": (
        L.IndependentBeta(),
        lambda p: stats.beta(
            p["proportion"] * p["concentration"], (1 - p["proportion"]) * p["concentration"]
        ),
        [
            {"proportion": m, "concentration": c}
            for m, c in ((0.5, 2), (0.1, 30), (0.9, 300), (0.3, 0.8))
        ],
    ),
    "IndependentTruncatedNormal(low=0)": (
        L.IndependentTruncatedNormal(low=0.0),
        lambda p: stats.truncnorm(-p["loc"] / p["scale"], np.inf, p["loc"], p["scale"]),
        [{"loc": m, "scale": s} for m, s in ((1, 1), (-2, 1), (-5, 0.5))],
    ),
    "IndependentJohnsonSU": (
        L.IndependentJohnsonSU(),
        lambda p: stats.johnsonsu(p["skewness"], p["tailweight"], p["loc"], p["scale"]),
        [
            {"loc": m, "scale": s, "skewness": g, "tailweight": d}
            for m, s, g, d in ((0, 1, 0, 1), (1, 2, -1, 0.7), (0, 0.5, 2, 3))
        ],
    ),
    "IndependentAsymmetricLaplace": (
        L.IndependentAsymmetricLaplace(),
        lambda p: stats.laplace_asymmetric(p["asymmetry"], p["loc"], p["scale"]),
        [
            {"loc": m, "scale": s, "asymmetry": k}
            for m, s, k in ((0, 1, 1), (2, 0.5, 3), (-1, 2, 0.4))
        ],
    ),
}
DISCRETE = {
    "IndependentPoisson": (
        L.IndependentPoisson(),
        lambda p: stats.poisson(p["rate"]),
        [{"rate": r} for r in (0.1, 3, 40, 2000)],
    ),
    "IndependentNegativeBinomial": (
        L.IndependentNegativeBinomial(),
        lambda p: stats.nbinom(
            p["concentration"], p["concentration"] / (p["concentration"] + p["rate"])
        ),
        [{"rate": m, "concentration": r} for m, r in ((3, 0.5), (40, 5), (500, 50))],
    ),
    "IndependentBinomial": (
        L.IndependentBinomial(total_count=50),
        lambda p: stats.binom(p["total_count"], special.expit(p["logits"])),
        [{"logits": e, "total_count": 50} for e in (-3.0, 0.0, 2.0)],
    ),
}
Q_LEVELS = (1e-4, 1e-3, 0.01, 0.1, 0.3, 0.5, 0.7, 0.9, 0.99, 0.999, 1 - 1e-4)


def level_error(dist, q: np.ndarray, got: np.ndarray, dtype: torch.dtype, discrete: bool):
    exact = dist.ppf(q)
    if discrete:
        below = q - dist.cdf(got)  # got < exact: F(got) < q
        above = dist.cdf(got - 1) - q  # got > exact: F(got - 1) >= q
        return np.where(got < exact, below, np.where(got > exact, above, 0.0))
    t = torch.as_tensor(exact, dtype=dtype)
    lo = torch.nextafter(t, torch.full_like(t, -math.inf)).double().numpy()
    hi = torch.nextafter(t, torch.full_like(t, math.inf)).double().numpy()
    near = (got >= lo) & (got <= hi)
    return np.where(near, 0.0, np.abs(dist.cdf(got) - q))


def head_errors(head, scipy_dist, cases, dtype: torch.dtype, discrete: bool) -> dict[str, float]:
    worst = {"log_prob": 0.0, "cdf": 0.0, "quantile": 0.0}
    tails = np.concatenate([np.geomspace(1e-8, 0.5, 200), 1 - np.geomspace(1e-8, 0.5, 200)])
    for params in cases:
        p = {k: torch.tensor([float(v)], dtype=dtype) for k, v in params.items()}
        # SciPy's distribution at the rounded distribution parameters.
        dist = scipy_dist({k: v.double().item() for k, v in p.items()})
        y = np.unique(dist.ppf(tails))
        (y,) = rounded(dtype, y)
        low, high = dist.support()
        y = y[(y > low) & (y < high)] if not discrete else y
        ref_lp = dist.logpmf(y) if discrete else dist.logpdf(y)
        yt = torch.as_tensor(y, dtype=dtype)
        pb = {k: v.expand(len(y)) for k, v in p.items()}
        lp = head.log_prob(pb, yt).double().numpy()
        ok = np.isfinite(ref_lp)
        worst["log_prob"] = max(worst["log_prob"], np.abs(lp - ref_lp)[ok].max())
        cdf = head.cdf(pb, yt).double().numpy()
        worst["cdf"] = max(worst["cdf"], np.abs(cdf - dist.cdf(y)).max())
        got = head.quantiles(p, Q_LEVELS)[0].double().numpy()
        err = level_error(dist, np.array(Q_LEVELS), got, dtype, discrete)
        worst["quantile"] = max(worst["quantile"], err.max())
    return worst


with torch.no_grad():
    rows = {}
    for group, discrete in ((CASES, False), (DISCRETE, True)):
        for name, (head, scipy_dist, cases) in group.items():
            rows[name] = {
                d: head_errors(head, scipy_dist, cases, dt, discrete) for d, dt in DTYPES.items()
            }

print(f"{'head':36} {'dtype':8} {'log_prob':>9} {'cdf':>9} {'quantile':>9}")
for name, by_dtype in rows.items():
    for d, e in by_dtype.items():
        print(f"{name:36} {d:8} {e['log_prob']:9.1e} {e['cdf']:9.1e} {e['quantile']:9.1e}")

# %%
# The figure
# ----------
# One row per function or head; the dashed lines mark the rounding of each dtype (its
# machine epsilon). Errors of exactly 0 are drawn at :math:`10^{-17}`.
FLOOR = 1e-17
EPS = {d: torch.finfo(dt).eps for d, dt in DTYPES.items()}
COLORS = {"float32": "C0", "float64": "C1"}
fig, axes = plt.subplots(
    1, 3, figsize=(12, 6), gridspec_kw={"width_ratios": [2, 3, 3]}, layout="constrained"
)
left = axes[0]
names = list(special_table["float32"])
ypos = np.arange(len(names))
for offset, d in zip((-0.2, 0.2), DTYPES, strict=True):
    vals = [max(special_table[d][n], FLOOR) for n in names]
    left.barh(ypos + offset, vals, height=0.4, color=COLORS[d], label=d)
    left.axvline(EPS[d], color=COLORS[d], ls="--", lw=0.8)
left.set_yticks(ypos, names, fontsize=8)
left.invert_yaxis()
left.set_title("special functions", fontsize=10)
left.legend(fontsize=8, loc="lower right")

heads = list(rows)
ypos = np.arange(len(heads))
markers = {"log_prob": "o", "cdf": "s", "quantile": "^"}
for ax, d in zip(axes[1:], DTYPES, strict=True):
    for metric, marker in markers.items():
        vals = [max(rows[h][d][metric], FLOOR) for h in heads]
        ax.scatter(vals, ypos, marker=marker, s=28, label=metric, alpha=0.8)
    ax.axvline(EPS[d], color=COLORS[d], ls="--", lw=0.8)
    ax.set_yticks(ypos, heads if d == "float32" else [], fontsize=8)
    ax.invert_yaxis()
    ax.set_title(f"distributions, {d}", fontsize=10)
axes[2].legend(fontsize=8, loc="upper right")
for ax in axes:
    ax.set_xscale("log")
    ax.set_xlim(FLOOR / 3, 1e-3)
    ax.set_xlabel("largest error against SciPy", fontsize=9)
    ax.grid(axis="x", alpha=0.3)
plt.show()

# %%
# What the comparison shows
# -------------------------
# * In float64 the heads with closed forms agree with SciPy to :math:`10^{-14}` or
#   better. Those built on the incomplete gamma and beta functions (gamma, beta, Poisson,
#   negative binomial, binomial) agree to about :math:`10^{-12}`: their series are summed
#   in log space, and from a shape of 300 the incomplete gamma function switches to
#   Temme's uniform expansion. The logarithm of the Bessel function stops at
#   :math:`10^{-9}`, the accuracy of its Debye expansion, which is sized for float32.
# * In float32, the precision of a served graph, densities are within a few float32
#   roundings of the log, cdfs within :math:`10^{-5}`, and quantiles within
#   :math:`10^{-5}` in level, well inside the :math:`10^{-4}` of the "special" tier.
# * Quantiles of counts match SciPy here; where a level lies closer to a jump of the cdf
#   than the cdf's own error, one can be one off, by a level error of that size.
