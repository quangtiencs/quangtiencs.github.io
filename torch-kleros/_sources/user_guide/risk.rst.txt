.. _heads-risk:

Entropy and tail risk
=====================

A quantile says where the tail of a distribution begins; it says nothing about how far the
tail reaches. Two predictions can share their 95 % quantile while one of them hides losses
ten times larger beyond it. The *conditional value at risk* measures that reach: the mean
of the outcomes in the tail. The *entropy* summarises the spread of the whole distribution
in one number, also for labels and other targets without a standard deviation.

When to use them
----------------

- :meth:`~kleros.layers.DistributionHead.upper_cvar` when ``Y`` is a loss, a cost or a
  demand: ``upper_cvar(p, 0.95)`` is the mean of the worst 5 % of outcomes, the expected
  shortfall of risk management.
- :meth:`~kleros.layers.DistributionHead.lower_cvar` when ``Y`` is a gain or a return:
  ``lower_cvar(p, 0.05)`` is the mean of the worst 5 %.
- :meth:`~kleros.layers.DistributionHead.expected_excess` for a fixed threshold ``k``:
  :math:`\mathbb{E}[(Y - k)^+]`, the expected cost above a deductible, the expected
  shortage of a stock ``k``, or the payoff of a call option with strike ``k``.
- :meth:`~kleros.layers.DistributionHead.entropy` to rank predictions by uncertainty, for
  example to choose which inputs to label next, or to compare the uncertainty of a head on
  labels with another on real targets.

Both tails have their own method, rather than one method with a ``tail=`` argument, so
that the tail is always written where it is used. In both, ``level`` is the level of the
quantile where the tail starts.

.. code-block:: python

    import torch
    import kleros

    head = kleros.layers.IndependentLogNormal(event_shape=1)
    params = head(torch.zeros(4, head.input_size))
    var95 = head.quantile(params, 0.95)       # where the worst 5 % begin
    cvar95 = head.upper_cvar(params, 0.95)    # their mean, at least var95
    excess = head.expected_excess(params, torch.full((4, 1), 2.0))
    h = head.entropy(params)                  # nats, in the units of y

The definitions
---------------

With :math:`Q` the quantile function of ``Y``,

.. math::

    \mathrm{CVaR}^+_\alpha = \frac{1}{1 - \alpha} \int_\alpha^1 Q(u) \, du
        = Q(\alpha) + \frac{\mathbb{E}[(Y - Q(\alpha))^+]}{1 - \alpha},
    \qquad
    \mathrm{CVaR}^-_\alpha = \frac{1}{\alpha} \int_0^\alpha Q(u) \, du
        = Q(\alpha) - \frac{\mathbb{E}[(Q(\alpha) - Y)^+]}{\alpha}

(Rockafellar and Uryasev [1]_). For a continuous distribution they are
:math:`\mathbb{E}[Y \mid Y \ge Q(\alpha)]` and :math:`\mathbb{E}[Y \mid Y \le Q(\alpha)]`;
the integral form also holds for counts and labels, where the tail at the quantile carries
an atom. The mean is the mixture of the two tails at one level,
:math:`\alpha \, \mathrm{CVaR}^-_\alpha + (1 - \alpha) \, \mathrm{CVaR}^+_\alpha`. When
the distribution has no mean, the expected excess and the upper tail mean are infinite, and
so is the lower one unless the support is bounded below: the Cauchy head has no
``has_cvar``, the Student's t head raises ``ValueError`` for all three when ``df <= 1``, and
the Lévy head (:ref:`heads-levy`) raises it for ``expected_excess`` and ``upper_cvar``
only, since its targets are positive and its ``lower_cvar`` is finite. Where the network
sets the tail, the head cannot raise without reading tensor values: the log-logistic and
Dagum heads (:ref:`heads-loglogistic`, :ref:`heads-dagum`) return ``inf`` for the
excess and the upper tail mean of the rows whose ``concentration`` is at most 1. Their
lower tail mean stays finite there and is served down to a ``concentration`` of one half
(for the Dagum head, up to a ``shape`` of 20), NaN below (design 0033).

The expected excess is the integral of the survival function,
:math:`\mathbb{E}[(Y - k)^+] = \int_k^\infty P(Y > x) \, dx`, so it decreases in ``k``
with slope :math:`-P(Y > k)`.

The entropy is :math:`-\mathbb{E}[\log p(Y)]` in nats. For a continuous head it is the
differential entropy in the units of ``y``: scaling ``y`` by :math:`c` adds
:math:`\log c`, so it may be negative, and only differences between predictions of one
target mean something. For a discrete head it is the Shannon entropy, between 0 and the
log of the number of outcomes.

How they are computed
---------------------

Every value is in closed form; ``SPEC.md`` §9.15 and §9.16 list the formulas, and each
head's Notes its own. A location-scale head serves ``loc + scale * c``, with the
constant ``c`` of the standard distribution computed once in Python, so the conditional
value at risk costs a multiply and an add per level, like a quantile. The multivariate
normal and Student's t heads serve the tails of each element's marginal the same way, and
the regression last layers those of their predictive distribution. The truncated and
censored normal heads split the interval at the median of the parent normal and write
each piece with the Mills ratio, so that an interval far in a tail keeps its relative
accuracy; the skew Student's t head adds positive terms of the Student's t on each side
of ``loc``. The beta, Dirichlet and zero-one-inflated beta heads take their lower
tail mean from the incomplete beta function at ``a + 1`` where the quantile lies below
one half, so that a tail far below its quantile keeps its digits. The Poisson head takes
its excess from the gamma function of the dual, the gamma deficit, and the discrete
Laplace head sums its geometric tails in a form whose large terms cancel by hand. The
beta-binomial head sums its excess and its entropy over the table of masses of its cdf,
positive terms only. The histogram and spline quantile heads add one uniform piece at a
time. A mixture sums
the excesses of its components and finds its quantile by bisection, whose error enters
the conditional value at risk only to second order; the hurdle heads add the atom of the
gate at 0, the right-censored heads serve the tails of their latent time, the
copulas those of their marginal head, and the average of an ensemble those of the
mixture of its members that also gives its quantiles. Without a mean, the lower tail
of the log-logistic and Dagum heads is an incomplete beta function whose second
parameter is at most 0, written as a positive series up to a split point and a binomial
series beyond it. The log-normal head
forms its tail means in log space, so that a small tail never underflows before the
division by its mass. Each tail is computed directly, never as the mean minus the other
tail, which would leave no correct digit in a small tail in float32.

``expected_excess`` writes :math:`\varphi(z) - z \, \bar\Phi(z)` of the normal and
log-normal heads through the Mills ratio, so that it keeps its relative accuracy far in
the tail, where both terms are almost equal. The Student's t head subtracts two terms
that agree to a factor of ``df`` at most. The gamma entropy cancels the terms of size
:math:`k \log k` by hand, with Stirling's series, and stays accurate in float32 at any
concentration; so do the beta and Dirichlet entropies, where the direct form of
``torch.distributions`` is off by a nat in float32 once the concentration reaches a few
million. The low-rank multivariate normal takes its log-determinant from Gram-Schmidt
on the stacked factor rather than from the capacitance matrix, whose Cholesky factor
fails in float32 when ``scale_diag`` is small next to ``cov_factor``.

The Weibull head needs no subtraction at all: its excess is
:math:`\lambda \Gamma(1 + 1/k) \, Q(1/k, (t/\lambda)^k)` with :math:`Q` the
regularised upper incomplete gamma function, and each tail mean is one such term at a
level fixed in Python. The gamma head writes its excess at or below the mean as two
positive terms, :math:`\theta (x f(x) + (k - x) Q(k, x))` with :math:`x = t / \theta`;
far above the mean, where :math:`x f(x)` and :math:`(x - k) Q(k, x)` would cancel, as
:math:`Q(k, x)` times a factor near 1 from the tail of Legendre's continued fraction.
Its tail means take the formula of Rockafellar and Uryasev at the quantile that root
finding returns, written so that the error of that quantile enters only to second order.

The cost is that of the formulas. The entropy and the served tail means cost about as
much as the mean (a few graph nodes for a location-scale head; about 120 per tail for the
log-normal and asymmetric Laplace heads). ``expected_excess`` of the Student's t head
evaluates the incomplete beta function from its Chebyshev form, about 4 times the
likelihood; that of the log-normal head evaluates every centred form, about 30 times:
fine for evaluation, costly as a training loss on large batches. The Weibull and gamma
tails evaluate the incomplete gamma function several times, tens of times the likelihood,
and a served gamma tail adds a few thousand nodes to the ONNX graph, since it refines the
quantile first (design 0027 records the measurements).

Heads with ``has_entropy`` list ``"entropy"`` among their summaries, and
:func:`kleros.serving.export_onnx` serves the tail means at levels you choose:

.. code-block:: python

    kleros.serving.export_onnx(
        model, x[:8], "model.onnx",
        summaries=("mean", "entropy"), upper_cvar=(0.95, 0.99), lower_cvar=(0.05,),
    )
    # outputs "mean", "entropy", "p50", "p90", "upper_cvar95", "upper_cvar99", "lower_cvar5"

Limits
------

The other heads raise ``NotImplementedError``, whose message gives the estimate from
samples. ``SPEC.md`` §9.17 lists them: some have a closed form that is not written yet
(the entropy of the binomial head, whose number of terms varies by row; the tail risk
of the binomial and negative binomial heads, which needs positive forms of the
incomplete beta function; the lower tail of the log-logistic and Dagum heads below a
``concentration`` of one half), others have none (the entropy of a
mixture, or of a distribution with an atom and a density). The Tweedie head has no tail
risk: its CVaR needs the quantiles that it does not have (:ref:`heads-tweedie`). Labels,
ordered classes, directions and matrices have no tails.

References
----------

.. [1] R. T. Rockafellar and S. Uryasev, "Conditional value-at-risk for general loss
   distributions", Journal of Banking & Finance 26(7), 1443-1471, 2002.
   :doi:`10.1016/S0378-4266(02)00271-6`
