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


def special_points(dtype: torch.dtype) -> dict[str, tuple[np.ndarray, np.ndarray, str]]:
    """Kleros and SciPy on each function's grid, and how the table measures the error.

    ``"abs"`` is ``|Kleros - SciPy|``, ``"rel"`` is ``|Kleros / SciPy - 1|``, and the
    logarithm of the Bessel function takes ``|Kleros - SciPy| / max(|SciPy|, 1)``.
    """
    t = lambda v: torch.as_tensor(v, dtype=dtype)  # noqa: E731
    out = {}
    (x,) = rounded(dtype, np.geomspace(1e-4, 1e5, 2000))
    keep = np.abs(special.gammaln(x)) > 0.1
    ref = special.gammaln(x)[keep]
    out["lgamma (rel.)"] = (_math.lgamma(t(x)).double().numpy()[keep], ref, "rel")
    (z,) = rounded(dtype, np.linspace(-30, 8, 2000))
    out["ndtr (abs.)"] = (_math.ndtr(t(z)).double().numpy(), special.ndtr(z), "abs")
    (z,) = rounded(dtype, np.linspace(-300, 5, 2000))
    ref = special.log_ndtr(z)
    out["log_ndtr (rel.)"] = (_math.log_ndtr_safe(t(z)).double().numpy(), ref, "rel")
    (p,) = rounded(dtype, np.geomspace(1e-30, 0.5, 2000))
    ref = special.ndtri(p)
    got = _math.ndtri(t(p), t(1 - p)).double().numpy()
    keep = np.abs(ref) > 1e-3  # ndtri(0.5) = 0 has no relative error
    out["ndtri (rel.)"] = (got[keep], ref[keep], "rel")
    a, x = rounded(dtype, *gamma_args())
    ref = special.gammainc(a, x)
    out["gammainc (abs.)"] = (_math.gammainc(t(a), t(x)).double().numpy(), ref, "abs")
    a, b, x = rounded(dtype, *beta_args())
    ref = special.betainc(a, b, x)
    got = _math.betainc(t(a), t(b), t(x), t(1 - x)).double().numpy()
    out["betainc (abs.)"] = (got, ref, "abs")
    (k,) = rounded(dtype, np.geomspace(1e-3, 1e4, 1000))
    got, ref = [], []
    for nu in (0.0, 0.5, 4.5, 50.0):
        ref.append(np.log(special.ive(nu, k)) - nu * np.log(k))
        got.append(_math.log_bessel_iv_scaled(nu, t(k)).double().numpy())
    out["log Bessel I (rel.)"] = (np.concatenate(got), np.concatenate(ref), "bessel")
    (x,) = rounded(
        dtype, np.concatenate([-np.geomspace(1e-8, 30, 500), np.geomspace(1e-8, 30, 500)])
    )
    ref = np.expm1(x)
    out["expm1 (rel.)"] = (_math.expm1(t(x)).double().numpy(), ref, "rel")
    return out


def table_error(got: np.ndarray, ref: np.ndarray, kind: str) -> float:
    if kind == "rel":
        return np.abs(got / ref - 1).max()
    if kind == "bessel":
        return (np.abs(got - ref) / np.maximum(np.abs(ref), 1)).max()
    return np.abs(got - ref).max()


def special_errors(points: dict[str, tuple[np.ndarray, np.ndarray, str]]) -> dict[str, float]:
    return {name: table_error(*point) for name, point in points.items()}


with torch.no_grad():
    special_grid = {name: special_points(dtype) for name, dtype in DTYPES.items()}
special_table = {name: special_errors(points) for name, points in special_grid.items()}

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

# %%
# The special functions, point by point
# -------------------------------------
# The table above keeps the worst point of each grid, and its grids keep the shapes at
# most 200. The next figure shows every point of one slice per method, one argument
# varying and the others fixed, over the whole domain that ``CATALOG.md`` states, and
# with a row for each branch the table leaves out: Temme's expansion of the incomplete
# gamma function from :math:`a = 300`, Paulson's approximation of the incomplete beta
# function from :math:`ab/(a + b) = 1000`, and a large order of the Bessel function.
# ``gammainc(30, x)`` runs far into the upper tail, where the catalog places the worst
# float32 error of the series; ``betainc(1600, 2700, x)`` lies just above the switch to
# Paulson's approximation, where the catalog places its worst float64 error.
#
# Kleros is in the first column and SciPy in the second, both on the same axes; the
# curves are drawn from float32, the precision of a served graph. The dotted vertical
# lines mark the switch points between two formulas along the slice. The third column
# shows the absolute differences :math:`|\text{Kleros} - \text{SciPy}|`, in the units of
# the function, as one box per dtype: the box spans the middle half of the points, the
# line in it is the median, and the whiskers reach 1.5 times the box beyond it. The
# dashed lines mark the machine epsilon of each dtype, as in the first figure.
# Differences of exactly 0 are drawn at :math:`10^{-17}`. Inside these ranges SciPy
# agrees with mpmath at 40 digits to better than :math:`10^{-12}` relative to the value
# (checked once, not here, since the example does not need mpmath).


def fixed(*values):
    """The inputs of a slice: ``values`` broadcast to its argument, then the argument."""
    return lambda x: (*(torch.full_like(x, v) for v in values), x)


def scipy_ndtri(p, q):
    return np.where(p < q, special.ndtri(p), -special.ndtri(q))


def scipy_log_bessel(nu):
    return lambda k: np.log(special.ive(nu, k)) - nu * np.log(k)


def two_sided(low, high, n=200):
    """``n`` points from ``-high`` to ``-low`` and ``n`` from ``low`` to ``high``."""
    return np.concatenate([-np.geomspace(high, low, n), np.geomspace(low, high, n)])


ACKLAM = math.log(0.02425 / (1 - 0.02425))  # log odds of the switch of ndtri
# name: grid, inputs from the argument, Kleros, SciPy, x scale, switch points
SLICES = {
    "lgamma(x)": (
        np.geomspace(1e-3, 1e5, 400),
        fixed(),
        _math.lgamma,
        special.gammaln,
        "log",
        (),
    ),
    "ndtr(z)": (np.linspace(-30, 8, 400), fixed(), _math.ndtr, special.ndtr, "linear", (-1.5,)),
    "log_ndtr(z)": (
        np.linspace(-300, 5, 400),
        fixed(),
        _math.log_ndtr_safe,
        special.log_ndtr,
        "linear",
        (-1.5,),
    ),
    "ndtri, log(p / (1 - p))": (
        np.linspace(-69, 69, 400),
        lambda x: (torch.sigmoid(x), torch.sigmoid(-x)),
        _math.ndtri,
        scipy_ndtri,
        "linear",
        (ACKLAM, -ACKLAM),
    ),
    "gammainc(30, x)": (
        np.linspace(0, 250, 400),
        fixed(30.0),
        _math.gammainc,
        special.gammainc,
        "linear",
        (),
    ),
    "gammainc(500, x)": (
        np.linspace(1, 1400, 400),
        fixed(500.0),
        _math.gammainc,
        special.gammainc,
        "linear",
        (),
    ),
    "betainc(2, 5, x)": (
        np.linspace(0, 1, 400),
        lambda x: (torch.full_like(x, 2.0), torch.full_like(x, 5.0), x, 1 - x),
        _math.betainc,
        lambda a, b, x, y: special.betainc(a, b, x),
        "linear",
        (0.5,),
    ),
    "betainc(1600, 2700, x)": (
        np.linspace(0.33, 0.42, 400),
        lambda x: (torch.full_like(x, 1600.0), torch.full_like(x, 2700.0), x, 1 - x),
        _math.betainc,
        lambda a, b, x, y: special.betainc(a, b, x),
        "linear",
        (),
    ),
    "log Bessel I, ν = 0.5": (
        np.geomspace(1e-3, 1e6, 400),
        fixed(),
        lambda k: _math.log_bessel_iv_scaled(0.5, k),
        scipy_log_bessel(0.5),
        "log",
        (math.sqrt(15**2 - 0.5**2),),
    ),
    "log Bessel I, ν = 50": (
        np.geomspace(1e-3, 1e6, 400),
        fixed(),
        lambda k: _math.log_bessel_iv_scaled(50.0, k),
        scipy_log_bessel(50.0),
        "log",
        (),
    ),
    "expm1(x)": (two_sided(1e-8, 15), fixed(), _math.expm1, np.expm1, "symlog", (-0.1, 0.1)),
}


def slice_values(grid, inputs, kleros_fn, scipy_fn, dtype):
    """The argument in ``dtype``, SciPy in float64 and Kleros in ``dtype``, same inputs."""
    x = torch.as_tensor(grid, dtype=dtype)
    args = inputs(x)
    with torch.no_grad():
        got = kleros_fn(*args).double().numpy()
    return x.double().numpy(), scipy_fn(*(v.double().numpy() for v in args)), got


slices = {
    name: {d: slice_values(*spec[:4], dt) for d, dt in DTYPES.items()}
    for name, spec in SLICES.items()
}
header = f"{'median f32':>10} {'max f32':>9} {'median f64':>10} {'max f64':>9}"
print(f"{'|Kleros - SciPy|':24} {header}")
for name, by_dtype in slices.items():
    diffs = {d: np.abs(got - ref) for d, (_, ref, got) in by_dtype.items()}
    print(
        f"{name:24} {np.median(diffs['float32']):10.1e} {diffs['float32'].max():9.1e}"
        f" {np.median(diffs['float64']):10.1e} {diffs['float64'].max():9.1e}"
    )

fig, axes = plt.subplots(
    len(SLICES),
    3,
    figsize=(11, 1.9 * len(SLICES)),
    gridspec_kw={"width_ratios": [1, 1, 1.2]},
    layout="constrained",
)
for row, (name, by_dtype) in zip(axes, slices.items(), strict=True):
    *_, xscale, switches = SLICES[name]
    x, ref, got = by_dtype["float32"]
    row[0].plot(x, got, color="C0", lw=1.8)
    row[1].plot(x, ref, color="0.3", lw=1.8)
    row[1].sharex(row[0])
    row[1].sharey(row[0])
    for ax in row[:2]:
        if xscale == "symlog":  # linear inside the Taylor series, logarithmic outside
            ax.set_xscale("symlog", linthresh=0.1)
            ax.set_yscale("symlog", linthresh=0.1)
            ax.set_xticks([-10, -0.1, 0, 0.1, 10], ["-10", "-0.1", "0", "0.1", "10"])
            ax.set_yticks([-1, 0, 1e2, 1e4, 1e6], ["-1", "0", "1e2", "1e4", "1e6"])
            ax.minorticks_off()
            ax.set_ylim(-1.3, None)
        else:
            ax.set_xscale(xscale)
        for switch in switches:
            ax.axvline(switch, color="0.5", ls=":", lw=1)
        ax.grid(alpha=0.3)
    row[0].set_ylabel(name, fontsize=8)
    diffs = [np.maximum(np.abs(g - r), FLOOR) for _, r, g in by_dtype.values()]
    box = row[2].boxplot(
        diffs,
        orientation="horizontal",
        widths=0.6,
        patch_artist=True,
        medianprops={"color": "black"},
        flierprops={"marker": ".", "markersize": 2},
    )
    for patch, d in zip(box["boxes"], DTYPES, strict=True):
        patch.set_facecolor(COLORS[d])
        patch.set_alpha(0.6)
    for d in DTYPES:
        row[2].axvline(EPS[d], color=COLORS[d], ls="--", lw=0.8)
    row[2].set_yticks([1, 2], list(DTYPES), fontsize=8)
    row[2].invert_yaxis()
    row[2].set_xscale("log")
    row[2].set_xlim(FLOOR / 3, 10)
    row[2].grid(axis="x", alpha=0.3)
axes[0, 0].set_title("Kleros, float32", fontsize=10)
axes[0, 1].set_title("SciPy, float64", fontsize=10)
axes[0, 2].set_title("|Kleros - SciPy|", fontsize=10)
plt.show()

# %%
# Kleros and SciPy draw the same curve in every row, on both sides of every switch
# point. Two float64 rows show the error of an approximation rather than of rounding.
# The logarithm of the Bessel function for :math:`\nu = 0.5` reaches 5.3e-10 just above
# its switch, where the Debye expansion, sized for float32, is at its coarsest. The
# incomplete beta function at :math:`a = 1600, b = 2700` is the only row where float64
# is no better than float32, its two boxes at the same place and a worst difference of
# 1.5e-06: Paulson's approximation, whose error does not depend on the dtype and shrinks
# as :math:`ab/(a + b)` grows. Both stay below the bound that ``CATALOG.md`` states for
# their branch, and so does every other row. Temme's expansion of the incomplete gamma
# function at :math:`a = 500` stays within a few float64 roundings. The float64
# differences of ``lgamma`` (1.2e-10) and ``log_ndtr`` (1.5e-11) look large only
# because their values are: they are as large as SciPy's own distance from mpmath there.
#
# In float32 the largest absolute differences belong to the same functions, whose values
# are large on their slices: ``lgamma`` (8.5e-02, where it exceeds a million), ``expm1``
# (1.3e-01, where it exceeds three million) and ``log_ndtr`` (4.3e-03, where it falls to
# :math:`-45\,000`), a few float32 roundings of the value each, which is why the table
# measures them in relative error. ``gammainc(30, x)`` reaches its float32 worst,
# 1.5e-05, far in the upper tail, more than twenty standard deviations above the mean,
# where the prefactor and the log of the sum cancel in the exponent; its median is tiny
# because most of the slice lies where the function is 0 or 1 to a float64 rounding.
