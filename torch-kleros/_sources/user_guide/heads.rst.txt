.. _heads:

Distribution heads
==================

A point regression predicts one number per target. A **distribution head** predicts a whole
conditional distribution ``p(y | x)``: its location, its spread and, depending on the
family, its tails or modes. From that distribution you get intervals, quantiles, samples and
a likelihood to compare models with.

A head is the last layer of a network. The layer before it, ``proj``, produces the
:term:`raw` output; the head turns it into :term:`distribution parameters` in
:term:`original units`:

.. code-block:: python

    import torch.nn as nn
    import kleros

    head = kleros.layers.IndependentNormal(event_shape=1)
    head.estimate_target_stats_(y_train)
    proj = nn.Linear(64, head.input_size)
    model = nn.Sequential(nn.Linear(4, 64), nn.SiLU(), proj, head)

    params = model(x)                       # {"loc": [B, 1], "scale": [B, 1]}
    head.quantiles(params, (0.1, 0.5, 0.9))  # [B, 1, 3]

In statistical terms a head is a generalised linear model on top of the network: ``raw`` is
the linear predictor, each constraint is an inverse link function, and the head class is the
family.

Choosing a head
---------------

======================================  ==================================================================================================================================
Target                                  Head
======================================  ==================================================================================================================================
real, light tails                       :class:`~kleros.layers.IndependentNormal`, :class:`~kleros.layers.IndependentLogistic`
real, with outliers                     :class:`~kleros.layers.IndependentStudentT`, :class:`~kleros.layers.IndependentLaplace`, :class:`~kleros.layers.IndependentCauchy`
real, skewed power tails (sums)         :class:`~kleros.layers.IndependentStable`
positive, multiplicative errors         :class:`~kleros.layers.IndependentLogNormal`
several modes per element               :class:`~kleros.layers.IndependentMixtureNormal`, :class:`~kleros.layers.IndependentMixtureLaplace`
real, a shape that no family fits       :class:`~kleros.layers.IndependentSplineQuantile`, :class:`~kleros.layers.IndependentRationalQuadraticSpline`
real in a range, noisy or moving        :class:`~kleros.layers.IndependentHistogram`
real, skewed to the right (maxima)      :class:`~kleros.layers.IndependentGumbel`
real, skewed                            :class:`~kleros.layers.IndependentAsymmetricLaplace`, :class:`~kleros.layers.IndependentJohnsonSU`
binary, 0 or 1                          :class:`~kleros.layers.IndependentBernoulli`
positive, lifetimes and waiting times   :class:`~kleros.layers.IndependentWeibull`, :class:`~kleros.layers.IndependentGamma`
positive, power upper tail (incomes)    :class:`~kleros.layers.IndependentLogLogistic`, :class:`~kleros.layers.IndependentDagum`
positive, no mean (hitting times)       :class:`~kleros.layers.IndependentLevy`
proportions in (0, 1)                   :class:`~kleros.layers.IndependentBeta`, :class:`~kleros.layers.IndependentKumaraswamy`
counts                                  :class:`~kleros.layers.IndependentPoisson`, :class:`~kleros.layers.IndependentNegativeBinomial`
classes 0, ..., K - 1                   :class:`~kleros.layers.IndependentCategorical`
several labels that go together (tags)  :class:`~kleros.layers.AnyOrderCategorical`
ordered classes (ratings, grades)       :class:`~kleros.layers.IndependentOrdinalLogistic`
integers in a fixed range (scores)      :class:`~kleros.layers.IndependentMixtureDiscretizedLogistic`
successes out of known trials           :class:`~kleros.layers.IndependentBinomial`, :class:`~kleros.layers.IndependentBetaBinomial`
bounded, smooth near the bounds         :class:`~kleros.layers.IndependentTruncatedNormal`
readings clipped at a bound (censored)  :class:`~kleros.layers.IndependentCensoredNormal`
positive, several regimes               :class:`~kleros.layers.IndependentMixtureLogNormal`
positive with exact zeros (hurdle)      :class:`~kleros.layers.IndependentHurdleLogNormal`
totals with exact zeros (claims, rain)  :class:`~kleros.layers.IndependentTweedie`
counts with excess zeros                :class:`~kleros.layers.IndependentZeroInflatedPoisson`
correlated real vector                  :class:`~kleros.layers.MultivariateNormalTriL`, :class:`~kleros.layers.MultivariateNormalLowRank`
correlated vector with outliers         :class:`~kleros.layers.MultivariateStudentTTriL`, :class:`~kleros.layers.MultivariateStudentTLowRank`
correlated vector, any marginal         :class:`~kleros.layers.GaussianCopulaLowRank`
multimodal real vector                  :class:`~kleros.layers.MixtureMultivariateNormalDiag`
the prediction of an ensemble           :class:`~kleros.layers.EnsembleAverageDistribution` (:ref:`ensemble-average`)
composition (shares that sum to 1)      :class:`~kleros.layers.Dirichlet`
angle (direction)                       :class:`~kleros.layers.IndependentVonMises`
unit vector (direction on the sphere)   :class:`~kleros.layers.VonMisesFisher`, :class:`~kleros.layers.PowerSpherical`
======================================  ==================================================================================================================================

Every head treats the elements of a target vector as independent (the ``Independent``
prefix). Shapes are exact: ``y`` must have shape ``[B..., *event_shape]``, and nothing is
broadcast implicitly.

.. _heads-normal:

Normal
------

:class:`~kleros.layers.IndependentNormal` has ``loc`` and ``scale`` per element. Its NLL is
a squared error weighted by the learned noise level, plus ``log scale``. It is the right
first choice for real targets whose errors have light tails. Quantiles are closed form.

.. _heads-laplace:

Laplace
-------

:class:`~kleros.layers.IndependentLaplace` has exponential tails. Its NLL grows linearly in
the error, so ``loc`` estimates the conditional median, as an absolute-error regression
does. Quantiles are closed form and the cdf is exact in float32.


.. _heads-logistic:

Logistic
--------

:class:`~kleros.layers.IndependentLogistic` has exponential tails, slightly heavier than
the normal's, and a smooth peak. Everything is closed form: the cdf is the sigmoid of
``(y - loc) / scale``, the quantile is ``loc + scale * log(q / (1 - q))`` and the standard
deviation is ``scale * pi / sqrt(3)``.


.. _heads-gumbel:

Gumbel
------

:class:`~kleros.layers.IndependentGumbel` is right-skewed: its left tail is very light and
its right tail exponential. It is the limit law of maxima, so it suits targets that are the
largest of many values, such as daily peak loads. ``loc`` is the mode, the mean is
``loc + 0.5772 * scale``, and quantiles are closed form.

.. _heads-student-t:

Student's t
-----------

:class:`~kleros.layers.IndependentStudentT` has polynomial tails controlled by the fixed
degrees of freedom ``df``. Small ``df`` (3 to 5) makes the fit robust to gross outliers. The
mean exists only for ``df > 1`` and the standard deviation for ``df > 2``. ``df`` is a
hyper-parameter, not learned. Quantile constants are computed once in Python, so exported
graphs contain only arithmetic, and the cdf comes from an ONNX-safe incomplete beta function;
no extra is needed.

.. figure:: /auto_examples/images/sphx_glr_plot_heavy_tails_001.png
   :target: ../auto_examples/plot_heavy_tails.html
   :align: center

   With 5 % outliers in training, the normal head widens its interval everywhere; the
   Student's t head stays tight (:ref:`sphx_glr_auto_examples_plot_heavy_tails.py`).


.. _heads-student-t-learned-df:

Student's t with learned degrees of freedom
-------------------------------------------

:class:`~kleros.layers.IndependentStudentTLearnedDf` learns how heavy the tails are instead
of taking ``df`` as given. Its ``df`` is a weight of the head, one per element of the target,
shared by every row: the network predicts ``loc`` and ``scale`` of each row, and the head
fits one tail weight to all residuals. Use it when the tails are clearly not normal but you
do not know by how much; keep :class:`~kleros.layers.IndependentStudentT` when ``df`` is
known, when the tails are heavier than ``df = 2``, or when you need the CRPS.

.. code-block:: python

    head = kleros.layers.IndependentStudentTLearnedDf(event_shape=1)
    model = torch.nn.Sequential(backbone, torch.nn.Linear(64, head.input_size), head)
    optimizer = torch.optim.Adam(model.parameters(), lr=1e-3)  # df_raw is in there
    ...
    print(head.df)  # the learned degrees of freedom

``df`` stays in ``(2, 1000)``: a log link on ``df - 2`` bends smoothly to a ceiling of 1000,
so ``mean`` and ``stddev`` always exist and ``df`` cannot run away on normal data. It starts
at 5. The normalising constant :math:`\log\Gamma(\frac{\nu+1}{2}) - \log\Gamma(\frac{\nu}{2})`
comes from its asymptotic series from ``df = 20`` on: in float32 the difference of the two
log-gamma values loses 5 % of the gradient in ``df`` at ``df = 1000``, the series none.

Limits. The data say little about ``df`` once it is large: its Fisher information decays as
:math:`\nu^{-4}`. In design 0013, three seeds on data with ``df = 30`` learned 19, 21 and
47 with the same test likelihood, and on normal data 41 to 90. Read a learned ``df`` above
about 30 as "close to normal". Heavy tails are found quickly: with ``df = 2.5`` or 4 the
learned value settles within a few hundred to a thousand Adam steps. Quantiles are
``loc + scale * t_q`` with ``t_q`` from a float64 bisection in Python, one per level and
element of the target (about 0.3 ms each), on every call; the exporters freeze ``df``, so
exported graphs hold ``t_q`` as a constant. Quantiles have no gradient in ``df``. There is
no CRPS: train with :class:`~kleros.losses.NLLLoss`.


.. _heads-cauchy:

Cauchy
------

:class:`~kleros.layers.IndependentCauchy` is the Student's t distribution with ``df=1``.
Its tails are so heavy that the mean and the variance do not exist, so ``mean`` and
``stddev`` raise ``ValueError`` and only quantiles are served. ``loc`` is the median and
``scale`` the half interquartile range. Use it when wild errors are common and only robust
summaries matter.


.. _heads-stable:

Stable
------

:class:`~kleros.layers.IndependentStable` models real targets with power tails that may
be skewed and so heavy that the variance, or even the mean, does not exist: returns,
impulsive noise, aggregated shocks. Stable distributions are the only possible limits of
sums of many independent terms, which is why such data often follow one. Besides ``loc``
and ``scale`` from the network, the head learns two weights of its own, one of each per
element of the target and shared by every row, as
:class:`~kleros.layers.IndependentStudentTLearnedDf` learns ``df``: the tail index
``alpha`` in ``(1/4, 2)``, where the tails decay as ``|y| ** (-1 - alpha)``, and the
skewness ``beta`` in ``(-1, 1)``, positive for a heavier right tail. ``alpha = 2`` is
the normal distribution, ``alpha = 1, beta = 0`` the Cauchy, and ``alpha = 1/2,
beta = 1`` the Lévy, up to a shift of its location (:ref:`heads-levy`).

.. code-block:: python

    head = kleros.layers.IndependentStable(event_shape=1)
    head.estimate_target_stats_(y_train)  # median and half the interquartile range
    head.estimate_alpha_beta_(y_train)    # McCulloch's quantile estimates
    model = torch.nn.Sequential(backbone, torch.nn.Linear(64, head.input_size), head)
    optimizer = torch.optim.Adam(model.parameters(), lr=1e-3)  # alpha_raw, beta_raw too
    ...
    print(head.alpha, head.beta)

The head uses Nolan's S0 parameterisation [6]_, in which ``loc`` and ``scale`` are a
location and a scale for every ``alpha`` and ``beta``, and the density is continuous
through ``alpha = 1``. ``scipy.stats.levy_stable`` uses S1 by default, whose location
differs by ``beta * scale * tan(pi * alpha / 2)``.
:meth:`~kleros.layers.IndependentStable.estimate_alpha_beta_` reads ``alpha`` and
``beta`` from ratios of the 5, 25, 50, 75 and 95 % quantiles of the targets [7]_;
maximum likelihood then refines them with the network. Near ``alpha = 2`` the data say
almost nothing about ``beta``.

Costs and limits. The density has no closed form: ``log_prob`` and ``cdf`` integrate
numerically, with 160 nodes in float32 and 320 in float64 per element (about 30 and
90 µs on one CPU thread), and replace the integral by an expansion near the Cauchy
distribution. The backward pass keeps about 40 KB per element in float32: a batch of
50 000 elements needs 2 GB. The log density is accurate to :math:`3 \cdot 10^{-11}` in
float64 against mpmath, and to :math:`2 \cdot 10^{-7}` in float32 (median;
:math:`6 \cdot 10^{-5}` at worst, near ``alpha = 1``). ``mean`` and ``stddev`` are not served, as for the Cauchy
head: the default summaries are ``p50`` and ``p90``. Quantiles come from a float64
bisection in Python for the current ``alpha`` and ``beta``, cached (0.4 s for a new
pair, all new pairs in one batch), and have no gradient in them; the exporters freeze
both. ``sample`` and ``rsample`` use the Chambers–Mallows–Stuck method, with gradients
in all four distribution parameters. There is no entropy, tail risk, CRPS or KL
divergence: train with :class:`~kleros.losses.NLLLoss`.


.. _heads-asymmetric-laplace:

Asymmetric Laplace
------------------

:class:`~kleros.layers.IndependentAsymmetricLaplace` adds a learned ``asymmetry`` ``k`` to
the Laplace head: its left and right tails decay at rates ``1/k`` and ``k``. It fits skewed
residuals with every quantity in closed form. ``loc`` is the ``k**2 / (1 + k**2)``-quantile,
not the median. With ``k`` fixed, its NLL is the pinball loss of quantile regression, but the
head learns ``k``, so it serves a whole skewed distribution rather than one quantile.
``to_torch`` is not available: torch has no such family.


.. _heads-johnson-su:

Johnson SU
----------

:class:`~kleros.layers.IndependentJohnsonSU` pushes a normal variable through ``sinh``:
``y = loc + scale * sinh((z - skewness) / tailweight)``. It learns skewness and tail weight
separately, so one head covers symmetric, skewed, light-tailed and heavy-tailed residuals,
with closed-form quantiles and exact samples. Its moments grow quickly for small
``tailweight``: the standard deviation leaves the float32 range below about 0.106 at zero
skewness. Moments and quantiles overflow only when they themselves leave the float range.

.. figure:: /auto_examples/images/sphx_glr_plot_skewed_noise_001.png
   :target: ../auto_examples/plot_skewed_noise.html
   :align: center

   With right-skewed noise, the normal head misplaces both tails; the asymmetric Laplace
   and Johnson SU heads follow them (:ref:`sphx_glr_auto_examples_plot_skewed_noise.py`).

.. _heads-lognormal:

Log-normal
----------

:class:`~kleros.layers.IndependentLogNormal` is a normal distribution for ``log y``. It
suits positive, right-skewed targets such as prices or durations. Pass ``y`` itself: the
head applies the log, includes its Jacobian in the NLL, and computes its standardisation
statistics on ``log y``. Its mean, ``exp(loc + scale**2 / 2)``, is larger than its median
``exp(loc)``.



.. _heads-weibull:

Weibull
-------

:class:`~kleros.layers.IndependentWeibull` models lifetimes and waiting times. Its shape
``concentration`` below 1 means early failures, above 1 wear-out, and 1 the exponential
distribution. It is **scale-only** (see :ref:`standardisation`): ``estimate_target_stats_`` sets
``target_scale`` to the mean of ``y``, and ``y`` is never shifted, so it stays positive.
Quantiles are closed form; the mean and standard deviation use ``Gamma(1 + 1/k)`` and a
series that avoids cancellation for large ``k``.


.. _heads-loglogistic:

Log-logistic
------------

:class:`~kleros.layers.IndependentLogLogistic` models positive targets whose logarithm
has a logistic distribution: lifetimes in accelerated failure-time models (the third
standard family, next to the Weibull and the log-normal), incomes, file sizes and flows.
Its ``scale`` is the median and its ``concentration`` :math:`\beta` the tail index: the
upper tail decays as a power, :math:`P(Y > y) \sim (y / \mathrm{scale})^{-\beta}`, where
the log-normal's decays faster than any power. It is **scale-only**
(:ref:`standardisation`), with the geometric mean of ``y`` as its statistic: the mean of
``log y`` estimates the log of the median whatever the tail, where the mean of ``y`` may
not exist. Its cdf, quantiles and samples are closed form.

The tail index comes from the network, so the moments exist for some rows only: the
mean where :math:`\beta > 1` and the standard deviation where :math:`\beta > 2`.
Elsewhere they are ``inf``, row by row, as for :class:`torch.distributions.Pareto`, and
the head serves the quantiles ``p50`` and ``p90`` by default instead of the mean. The
same holds for the tail risk of :ref:`heads-risk`: ``expected_excess`` and
``upper_cvar`` are ``inf`` where the mean is, and ``lower_cvar``, which is finite there,
is not computed yet and is NaN.

.. code-block:: python

    head = kleros.layers.IndependentLogLogistic(event_shape=1)
    head.estimate_target_stats_(y_train)  # target_scale = geometric mean of y_train
    params = head(proj(features))
    head.quantiles(params, (0.5, 0.9, 0.99))
    head.upper_cvar(params, 0.99)  # inf where concentration <= 1


.. _heads-dagum:

Dagum
-----

:class:`~kleros.layers.IndependentDagum` adds a second shape to the log-logistic head:
its cdf is the log-logistic cdf to the power ``shape``, so the upper tail keeps its
power decay, set by ``concentration``, while the lower tail decays as
:math:`y^{\mathrm{concentration} \cdot \mathrm{shape}}`. It is the standard model of
personal incomes and wealth, whose two tails differ, and of other sizes. With
``shape = 1`` it is the log-logistic head; raw outputs of 0 give exactly that.

The cdf, quantiles and samples are closed form, so ``rsample`` exists. As for the
log-logistic head, the moments exist only where ``concentration`` allows (the mean above
1, the standard deviation above 2) and are ``inf`` elsewhere, so the head serves
``p50`` and ``p90`` by default, and its statistic is the geometric mean of ``y``. The
entropy is closed form, and so is the tail risk: the integrals of the quantile function
over each tail are incomplete beta functions for ``shape`` below 10, and from there,
except for levels far in the lower tail, an expansion in incomplete gamma functions,
since the beta series would need about ``shape`` terms. Both keep a small tail accurate; the Notes of the class give the
accuracy and the corners where it degrades (``concentration`` near 1, or both
``shape`` and ``1 / concentration`` small). There is no closed-form CRPS: train it with
the NLL.

.. code-block:: python

    head = kleros.layers.IndependentDagum(event_shape=1)
    head.estimate_target_stats_(y_train)  # target_scale = geometric mean of y_train
    params = head(proj(features))
    head.quantiles(params, (0.1, 0.5, 0.9))
    head.lower_cvar(params, 0.2)  # mean income of the poorest fifth


.. _heads-levy:

Lévy
----

:class:`~kleros.layers.IndependentLevy` models positive targets whose right tail is so
heavy that the mean does not exist: most values lie near the scale and a few are
thousands of times larger. It is the distribution of the first time a Brownian motion
without drift reaches a level (first-passage and hitting times), and of ``scale / Z**2``
for a standard normal ``Z``. Its one distribution parameter is ``scale``; the location is
fixed at 0, so the support never depends on the network.

The density decays as ``y ** -1.5``, so no moment of order 1/2 or more exists: ``mean`` and
``stddev`` raise ``ValueError``, and the head serves quantiles, ``p50`` and ``p90`` by
default, and the entropy. The quantiles are closed form, ``scale / a**2`` with
``a = -Phi^-1(q / 2)`` from Python. It is **scale-only** (:ref:`standardisation`), but its
statistic is the harmonic mean of ``y``, the maximum-likelihood scale: the mean of ``n``
draws has the distribution of ``n`` times one draw, so it grows with ``n`` instead of
settling.

.. code-block:: python

    head = kleros.layers.IndependentLevy(event_shape=1)
    head.estimate_target_stats_(y_train)  # target_scale = harmonic mean of y_train
    params = head(proj(features))
    head.quantiles(params, (0.5, 0.9, 0.99))
    head.lower_cvar(params, 0.1)  # mean of the fastest 10 %

Without a mean, the expected excess and the upper conditional value at risk are infinite
and raise ``ValueError``; the lower one is finite, since the targets are positive
(:ref:`heads-risk`). The CRPS is infinite too, because ``1 - F(y)`` decays as
``y ** -0.5``: train with :class:`~kleros.losses.NLLLoss`. The Lévy distribution is the
:math:`\alpha`-stable distribution with :math:`\alpha = 1/2` and skewness 1 [6]_.


.. _heads-gamma:

Gamma
-----

:class:`~kleros.layers.IndependentGamma` is the usual GLM family for positive, right-skewed
quantities whose spread grows with their level: amounts, durations, rainfall. It is
scale-only, like the Weibull head. Its cdf is the ONNX-safe incomplete gamma function, and
its quantiles solve that cdf by six steps of safeguarded Newton in ``log y`` between exact
brackets, so they meet the "special" accuracy tier ``|F(Q(q)) - q| <= 1e-4``. ``rsample`` uses torch's implicit
reparameterisation; the exported ``transform_noise`` is the inverse cdf of uniform noise,
equal in distribution.

.. figure:: /auto_examples/images/sphx_glr_plot_positive_targets_001.png
   :target: ../auto_examples/plot_positive_targets.html
   :align: center

   Log-normal, gamma and Weibull heads on gamma-distributed amounts in the thousands
   (:ref:`sphx_glr_auto_examples_plot_positive_targets.py`).


.. _heads-beta:

Beta
----

:class:`~kleros.layers.IndependentBeta` is beta regression for proportions in ``(0, 1)``:
rates, shares, fractions. It predicts the mean ``proportion`` and a ``concentration`` (the
precision: larger means tighter). The concentration uses a log link, which trains better
than softplus when it spans orders of magnitude. Proportions are not standardised.
``log_prob`` stays accurate for very concentrated targets, where differences of ``lgamma``
values would cancel. Targets equal to 0 or 1 have ``log_prob = -inf``: squeeze them first,
e.g. ``(y * (n - 1) + 0.5) / n``.

.. figure:: /auto_examples/images/sphx_glr_plot_beta_regression_001.png
   :target: ../auto_examples/plot_beta_regression.html
   :align: center

   The log link for ``concentration`` against a softplus link
   (:ref:`sphx_glr_auto_examples_plot_beta_regression.py`).


.. _heads-kumaraswamy:

Kumaraswamy
-----------

:class:`~kleros.layers.IndependentKumaraswamy` takes the shapes of the beta distribution
on ``(0, 1)``, U-shaped, J-shaped or with one mode, with a cdf, quantiles and samples in
closed form: :math:`F(y) = 1 - (1 - y^a)^b`, with :math:`a` = ``concentration1`` and
:math:`b` = ``concentration0``, the names of :class:`torch.distributions.Kumaraswamy`.
Where the beta head finds its quantiles by Halley's method, this head needs no root
finding, so its quantiles, samples and ``rsample`` cost a few operations and export to
small graphs. Raw outputs of 0 give the uniform distribution; there is no
standardisation, and targets equal to 0 or 1 have ``log_prob = -inf``, as for the beta
head.

It predicts shapes, not a mean and a precision: use :class:`~kleros.layers.IndependentBeta`
for beta regression of a mean proportion. The mean, standard deviation, entropy and tail
risk are closed form, in gamma and incomplete beta functions; from ``concentration0`` 10
on, the tails switch to the expansion in incomplete gamma functions of the Dagum head,
except far in a tail, where the beta series converges fast.
The Notes of the class give their accuracy, and the one corner where float32 loses
digits (the expected excess for ``concentration1`` above 100). The CRPS has a closed
form that is not written yet: train it with the NLL.

.. code-block:: python

    head = kleros.layers.IndependentKumaraswamy(event_shape=1)
    params = head(proj(features))
    head.quantiles(params, (0.05, 0.5, 0.95))  # closed form, no root finding


.. _heads-poisson:

Poisson
-------

:class:`~kleros.layers.IndependentPoisson` is Poisson regression: it predicts the mean count
``rate``, with variance equal to the mean. Targets are counts in any real or integer dtype;
other values have ``log_prob = -inf``. Standardisation is scale-only on ``rate``:
``estimate_target_stats_`` sets ``target_scale`` to the mean count and ``y`` is never transformed,
as in DeepAR's mean scaling. ``log_prob`` uses a centred form that stays accurate in float32
for counts in the millions. Quantiles are integers: a signed root of the divergence, which
proven bounds put within one count of the quantile, then two steps of integer bisection on
the ONNX-safe cdf pick it, at any rate (:ref:`quantiles`).


.. _heads-negative-binomial:

Negative binomial
-----------------

:class:`~kleros.layers.IndependentNegativeBinomial` adds a ``concentration`` ``r`` to the
Poisson head: its variance is ``rate + rate**2 / r``, so it models overdispersed counts such
as demand or clicks, where a Poisson head is overconfident. ``rate`` is the mean count (NB2),
standardised as for the Poisson head. Its cdf is the ONNX-safe incomplete beta function, and
``log_prob`` uses the centred beta prefactor.

.. figure:: /auto_examples/images/sphx_glr_plot_overdispersed_counts_001.png
   :target: ../auto_examples/plot_overdispersed_counts.html
   :align: center

   Hourly rentals of a bike-sharing system: the PIT of held-out hours is U-shaped under
   the Poisson head, whose nominal 90 % intervals cover little more than half of them,
   and flat under the negative
   binomial head (:ref:`sphx_glr_auto_examples_plot_overdispersed_counts.py`).

.. _heads-bernoulli:

Bernoulli
---------

:class:`~kleros.layers.IndependentBernoulli` predicts the logit of ``P(y = 1)`` for binary
targets; its NLL is the binary cross-entropy and its CRPS is the Brier score
:math:`(y - p)^2`. ``link`` selects how the raw network output maps to ``P(y = 1)``:
``"logit"`` (default), ``"probit"``, ``"cloglog"`` (complementary log-log, useful for
discrete-time hazards and asymmetric tails) or ``"cauchit"`` (heavy-tailed, less sensitive
to label noise). The distribution parameter is always ``logits``, so every method, summary
and export works the same way for every link. Targets may be float, integer or bool; values
other than 0 and 1 have ``log_prob = -inf``, and ``NLLLoss`` reports them. The head has no
standardisation. Start it at the base rate of the training data, which speeds up training
on imbalanced data:

.. code-block:: python

    head = kleros.layers.IndependentBernoulli(event_shape=1)
    head.init_bias_(proj, probs=y_train.float().mean())

The served summary is ``mean``, the probability. Probabilities are computed as
``exp(-softplus(-logits))``, which keeps relative accuracy for rare events in ONNX.
``temperature=`` divides the logits after the link; ``fit_calibration_`` fits it, or
with ``method="platt"`` a scale and an intercept, on held-out rows when the trained
network is overconfident (:ref:`calibration-after-training`).

.. figure:: /auto_examples/images/sphx_glr_plot_binary_calibration_001.png
   :target: ../auto_examples/plot_binary_calibration.html
   :align: center

   Starting at the base rate removes the slow first phase of training on imbalanced data
   (:ref:`sphx_glr_auto_examples_plot_binary_calibration.py`).


.. _heads-categorical:

Categorical
-----------

:class:`~kleros.layers.IndependentCategorical` is multiclass classification: it predicts
the logits of ``num_categories`` classes, and its NLL is the cross-entropy. Targets are class
indices in any dtype. Labels have no order, so it has no cdf and no quantiles; it serves
``probs`` (the class probabilities) and ``mode`` (the most probable class, ``int64``)
instead:

.. code-block:: python

    kleros.serving.export_onnx(model, x[:8], "classifier.onnx", summaries=("probs", "mode"))

:func:`kleros.metrics.reliability` checks that the predicted probabilities match the
observed frequencies, and ``fit_calibration_`` recalibrates an overconfident network on
held-out rows, by default with a temperature, which never changes ``mode``
(:ref:`calibration-after-training`). When the classes
have an order, the ordinal head below needs one output where this head needs one per
class; on few labels the difference is large
(:ref:`sphx_glr_auto_examples_plot_ordered_classes.py`).


.. _heads-any-order-categorical:

Labels that go together
-----------------------

An item carries several labels: the tags of an article, the diagnoses of a patient, the
defects found on a part. Labels with one cause go together, and the features rarely
settle the cause, so given the features the labels are still correlated. Independent
labels (:class:`~kleros.layers.IndependentCategorical` or
:class:`~kleros.layers.IndependentBernoulli` with ``event_shape=E``) multiply one
probability per label: their samples mix labels that never occur together, and a label
that is already known says nothing about the others.

:class:`~kleros.layers.AnyOrderCategorical` models the ``E`` labels jointly. It owns a
small network, the conditioner, that takes the network output and any subset of the
labels, with a "not observed" token for the others, and gives the class probabilities
of every label. Its distribution is the chain of these conditionals in the order of the
labels, :math:`p(y) = \prod_i p(y_i \mid y_1, \dots, y_{i-1})`, so ``log_prob`` is
exact.
Training visits the labels of each row in a random order instead (Uria et al., 2014;
Hoogeboom et al., 2022): every subset of labels is then observed at some step, and the
same conditioner predicts the missing labels from any observed ones. This is the
objective of masked (absorbing) discrete diffusion models, averaged over the orders
(Ou et al., 2025).

.. code-block:: python

    head = kleros.layers.AnyOrderCategorical(event_shape=6, num_categories=2)
    proj = nn.Linear(64, head.input_size)
    model = nn.Sequential(backbone, proj, head)    # the head's weights train too
    loss = kleros.losses.NLLLoss(head)(model(x), y, mask=~torch.isnan(y))
    model.eval()                                   # validation: the exact NLL
    head.conditional_probs(model(x), y, observed)  # the unknown labels, one pass
    head.sample(model(x))                          # whole label vectors

Partly labelled rows train with a ``mask``: the loss is the chain over the observed
labels. ``train_nll`` draws its order from torch's global generator while the head is
in training mode and uses the order of the labels in eval mode, so call
``model.eval()`` before a validation loss. ``probs``, the served summary, is one pass
with nothing observed: the conditioner's answer, which equals the marginal of the
chain for the first label and agrees with it for the others only as far as training
made the conditionals agree. The joint mode, the marginals of the chain and the
entropy have no closed form.

The cost is ``E``: ``log_prob`` and the training loss run the conditioner ``E`` times,
batched in one pass, and ``sample`` runs it ``E`` times in sequence, unrolled in an
exported graph. Each of the ``E`` passes takes every label one-hot, so the memory of
``log_prob`` and the loss grows as ``E**2 * (C + 1)`` per row, with ``C`` the classes of
a label: small for a few classes, and the constructor warns above 250,000 (about 1 MB
per row in float32). Use it for a few to a few dozen labels with a few classes each. For
long sequences of labels, one per time step, a model of the sequence fits better than
one network over all of them.

.. figure:: /auto_examples/images/sphx_glr_plot_joint_labels_001.png
   :target: ../auto_examples/plot_joint_labels.html
   :align: center

   Six tags from three hidden styles. Left: the joint head puts its mass on the three
   styles' tag vectors, as the true model does, the independent head on combinations
   that never occur. Right: each known tag lowers the joint head's loss on the unknown
   ones towards the true model's; the independent head cannot use them
   (:ref:`sphx_glr_auto_examples_plot_joint_labels.py`).

On real data the same holds without a true model to compare with. On the 14 functional
classes of yeast genes (:ref:`sphx_glr_auto_examples_plot_gene_functions.py`) the joint
head's test NLL is far below the independent head's, each known class lowers its loss
on the others, and most of its sampled label sets occur among the training genes, while
most of the independent head's do not.

.. _heads-ordinal:

Ordered classes
---------------

:class:`~kleros.layers.IndependentOrdinalLogistic` is for classes with an order: ratings,
severity grades, survey answers. The network predicts one location per element; a set of
increasing cutpoints, owned by the head and shared by all rows, cuts the logistic latent
scale into classes, :math:`P(y \le k) = \sigma(c_k - \text{loc})` (the proportional-odds
model of McCullagh, 1980). A higher location moves the mass to higher classes, so the
model needs one output per element where a categorical head needs one per class, and it
has a cdf and quantiles: the median class is served as ``p50``.

.. code-block:: python

    head = kleros.layers.IndependentOrdinalLogistic(num_categories=5)
    head.estimate_class_cutpoints_(y_train)    # start at the training class shares
    model = nn.Sequential(nn.Linear(4, 64), nn.SiLU(), nn.Linear(64, head.input_size), head)
    loss = kleros.losses.NLLLoss(head)(model(x), y)   # trains loc and the cutpoints

The class probabilities are computed in log space, never as a difference of two sigmoids,
which loses 5e-3 nats in float32 and reaches ``-inf`` in the tails (design 0003, P1). The
head has no ``mean`` or ``stddev``: ordered classes have no metric. Its CRPS is the ranked
probability score, which credits probability on the classes next to the observed one;
with a few hundred labels, :class:`~kleros.losses.CRPSLoss` overfits less than the
likelihood (:ref:`training-crps`).

.. figure:: /auto_examples/images/sphx_glr_plot_ordered_classes_001.png
   :target: ../auto_examples/plot_ordered_classes.html
   :align: center

   Wine quality grades: with all 4,872 labels the three heads are close; with 250, the
   ordinal head's test NLL is far below those of the categorical and normal heads. Per
   grade,
   at 500 labels, the gap is largest on the rare grades
   (:ref:`sphx_glr_auto_examples_plot_ordered_classes.py`).

.. _heads-binomial:

Successes out of known trials
-----------------------------

:class:`~kleros.layers.IndependentBinomial` counts successes out of a number of trials that
is known for each row: patients treated, shots taken, days observed. The number of trials,
``total_count``, is a **known** distribution parameter: it is passed to ``forward`` per row,
or to the constructor for every row, and the head checks that ``y <= total_count``.

.. code-block:: python

    head = kleros.layers.IndependentBinomial()
    proj = nn.Linear(64, head.input_size)

    class Model(nn.Module):
        def __init__(self):
            super().__init__()
            self.body = nn.Sequential(nn.Linear(4, 64), nn.SiLU())
            self.proj, self.head = proj, head

        def forward(self, x, trials):
            return self.head(self.proj(self.body(x)), total_count=trials)

    params = Model()(x, trials)                # logits and total_count, [B] each
    # export with both inputs: export_onnx(..., input_names=("x", "trials"))

:class:`~kleros.layers.IndependentBetaBinomial` adds overdispersion: the success
probability varies between rows of the same input, with mean ``proportion`` and precision
``concentration``, as :class:`~kleros.layers.IndependentBeta`. Its cdf and quantiles sum the
mass up to ``max_total_count`` (by default the ``total_count`` of the constructor, or 1000
without one), and are NaN above it; a larger per-row ``total_count`` warns.

Both log masses are written without large cancelling terms: the binomial as a centred
beta prefactor, the beta-binomial as two Bernoulli divergences. In float32 they stay within
6e-5 and 2e-5 relative up to ten million trials, where the usual sums of ``lgamma`` lose up
to 3 nats (design 0003, P2–P2d).

.. _heads-discretized-logistic:

Whole numbers in a fixed range
------------------------------

A score out of 100, a rating from 1 to 10, the reading of an 8-bit sensor: the target is
a whole number between two known ends, and the distance between values means something.
:class:`~kleros.layers.IndependentMixtureDiscretizedLogistic` models it as a continuous
mixture of logistic components, rounded: each component puts on an integer ``k`` the
mass of its cell ``[k - 1/2, k + 1/2]``, and the tails beyond the range pile up on the end
values, so a ceiling or a floor that many targets reach takes a mass of its own. Several
components give several modes. It is the likelihood of PixelCNN++ (Salimans et al., 2017)
for the 256 intensities of a pixel.

Use it when the values are many and ordered with a distance. A categorical head needs one
output per value and learns each from its own examples; an ordinal head keeps the order but
not the distance, and the same shape for every row; a normal head rounded by hand has no
mass at the ends. ``low`` and ``high`` are Python ints:

.. code-block:: python

    head = kleros.layers.IndependentMixtureDiscretizedLogistic(
        num_components=3, low=0, high=100
    ).estimate_target_stats_(y_train)
    proj = nn.Linear(64, head.input_size)  # 3 * 3 outputs per element
    params = model(x)
    head.log_prob(params, y)               # log P(Y = y): a log mass, -inf off the integers
    head.lower_cvar(params, 0.1)           # the mean of the lowest tenth of the scores

``loc`` and ``scale`` are in the units of ``y`` and standardised like those of any affine
head, so ``estimate_target_stats_`` helps the network as usual; the cells stay one unit
wide. The log mass of a cell is never a difference of two sigmoids: while the cell is
no wider than the component's scale (``s >= 1``) it is
``log sigmoid(a) + log sigmoid(-b) + log expm1(1/s)``, and a wider cell is taken from
its side away from the component's peak. Quantiles count the cut points
whose cdf lies below the level, so they are exact integers and need no bisection. The
mean, standard deviation, entropy, tail risk and ranked probability score are finite
sums over the range.

The cost is the range: the cdf, quantiles and moments evaluate every component at all
``high - low + 1`` values, and so does the exported graph. Hundreds or a few thousand
values are cheap; for unbounded counts use :class:`~kleros.layers.IndependentNegativeBinomial`.

.. figure:: /auto_examples/images/sphx_glr_plot_bounded_integers_001.png
   :target: ../auto_examples/plot_bounded_integers.html
   :align: center

   Exam scores with a ceiling and two kinds of students: the mixture follows both modes
   and the mass at 100, where categorical, ordinal and beta-binomial heads do not
   (:ref:`sphx_glr_auto_examples_plot_bounded_integers.py`).

.. _heads-truncated-normal:

Truncated normal
----------------

:class:`~kleros.layers.IndependentTruncatedNormal` restricts a normal distribution to
``[low, high]`` (either bound may be ``None``). Use it when the target cannot leave the
bounds but may approach them smoothly. The bounds are Python floats in original units.
The normalising mass ``Phi(beta) - Phi(alpha)`` is computed in a form that does not cancel
when both bounds lie in the same tail, and in log space, so that it cannot underflow when the
interval keeps a vanishing share of the normal (``Phi(-40)`` is below even float64).
Quantiles invert the cdf in closed form with an ONNX-safe ``ndtri`` that takes the log of
the level.


.. _heads-censored-normal:

Censored normal (Tobit)
-----------------------

:class:`~kleros.layers.IndependentCensoredNormal` models a latent normal variable observed
through ``clip(y, low, high)``: a saturated sensor, a score with a floor, demand capped by
stock. A reading at a bound counts as "at or beyond the bound" through the mass
``Phi(alpha)`` or ``Phi(-beta)``, while readings inside use the density. A normal head would
treat the clipped values as exact and bias its estimates near the bounds. Pass the clipped
readings as they are: the comparison with the bounds is exact.

.. figure:: /auto_examples/images/sphx_glr_plot_censored_targets_001.png
   :target: ../auto_examples/plot_censored_targets.html
   :align: center

   Readings clipped at 0 and 10: the censored head recovers the latent signal
   (:ref:`sphx_glr_auto_examples_plot_censored_targets.py`).

.. _heads-mixture-normal:

Mixture of normals
------------------

:class:`~kleros.layers.IndependentMixtureNormal` has ``K`` components per element with
weights, locations and scales of shape ``(*event_shape, K)``. It fits multimodal or skewed
conditional distributions; it is the mixture density network of [1]_ with one mixture per
element, not over the whole vector.

Quantiles have no closed form: they are found by bisection on the cdf, between the smallest
and the largest component quantile. Each of the ``bisection_steps`` (default 30) adds one
cdf evaluation to an exported graph, so the graph grows linearly with it. ``rsample`` does
not exist, because the choice of component is discrete.

The spline quantile example compares a three-component mixture with a normal head and
the spline quantile head on data with two branches
(:ref:`sphx_glr_auto_examples_plot_spline_quantile.py`).


.. _heads-mixtures:

Mixtures of other families
--------------------------

The same per-element mixture exists for other component families: Laplace
(:class:`~kleros.layers.IndependentMixtureLaplace`), logistic
(:class:`~kleros.layers.IndependentMixtureLogistic`), log-normal for positive targets
(:class:`~kleros.layers.IndependentMixtureLogNormal`) and Student's t with a fixed ``df``
(:class:`~kleros.layers.IndependentMixtureStudentT`). They share the layout, the exact
quantile bracket and the noise of the normal mixture. Heavy-tailed components keep one
outlier from creating a component of its own. The Student's t mixture bisects a Chebyshev
series of its component cdf, fitted once for ``df``, so its quantiles meet the "erf" tier;
where the series would need more than 41 terms (float64 above ``df`` of about 270) it
bisects the incomplete beta function instead, and its graphs are larger. The Laplace and
log-normal mixtures have a closed-form CRPS, a sum over pairs of components; the
logistic and Student's t mixtures have none.


.. _heads-spline-quantile:

Spline quantile function
------------------------

Every other head fixes a family, and a family fixes the shapes it can take. When the
conditional distribution is outside the family, the quantiles stay biased however long the
network trains. :class:`~kleros.layers.IndependentSplineQuantile` assumes no family: it
predicts the quantiles themselves at fixed levels, the *knots*, joins them with straight
lines, and adds an exponential tail beyond the first and the last level. This is the spline
quantile function of [2]_ with fixed levels, the incremental form of [3]_.

.. code-block:: python

    head = kleros.layers.IndependentSplineQuantile(event_shape=1)  # 19 knots
    head.estimate_target_stats_(y_train)
    proj = nn.Linear(64, head.input_size)                           # 21 raw values
    loss_fn = kleros.losses.CRPSLoss(head)                          # not NLLLoss

**When to use it.** The shape is unknown or changes with the input: skewed here and
symmetric there, or one mode that splits into two. Quantiles are what is served, and they
must be closed form and must not cross. Prefer a family when one fits: it is at least as
accurate with fewer raw values. Prefer a mixture when a smooth density matters more than
the cost of its quantiles.

**The distribution parameters.** With ``K`` knots at the levels ``head.levels``, by
default ``i / (K + 1)``: 0.05, 0.10, ..., 0.95 for the 19 knots. ``loc`` is the knot at
the level nearest to 0.5 (``head.loc_level``), the median by default. ``gaps``, of shape
``(*event_shape, K - 1)``, are the positive distances between consecutive knots, so the
quantiles cannot cross. ``left_scale`` and ``right_scale`` are the scales of the two
tails. The knots themselves are ``head.quantiles(params, head.levels)``. Pass ``levels=``
for other levels, for example closer together where the shape matters most.

**Training.** The density of this distribution is a step function, and maximum likelihood
does not train it: the gradient of one target only narrows the piece that holds it.
:class:`~kleros.losses.NLLLoss` therefore raises ``TypeError``, and the head trains with
:class:`~kleros.losses.CRPSLoss` (:ref:`training-crps`), whose score has a closed form
here. ``log_prob`` and ``nll`` remain, to compare models on held-out data.

**The math.** With levels :math:`a_1 < \dots < a_K`, knots :math:`k_i` and tail scales
:math:`s_l, s_r`,

.. math::

    Q(a) = \begin{cases}
        k_1 + s_l \log(a / a_1) & a < a_1 \\
        k_i + (k_{i+1} - k_i) \dfrac{a - a_i}{a_{i+1} - a_i} & a_i \le a \le a_{i+1} \\
        k_K - s_r \log\dfrac{1 - a}{1 - a_K} & a > a_K
    \end{cases}

The cdf, the mean, the standard deviation and the samples :math:`Q(u)` of a uniform
:math:`u` follow in closed form, so ``rsample`` is available.

**Costs and limits.**

* 21 raw values per target element by default, against 2 to 4 for a family. The exported
  graph has the same number of nodes for any ``K``; the mean and the standard deviation
  sum over the pieces, so a large batch costs in proportion to ``K``.
* A jump of the quantile function, such as the gap between two modes, is spread over one
  piece. More knots make the piece narrower.
* Beyond the outer levels the tails are exponential: a power-law tail is underestimated
  far out. Levels closer to 0 and 1 move the tails further out.
* The density is a step function. Use it to compare models, not to plot a smooth curve.
* In float32 every formula works on ``y - loc`` and on sums of the gaps, so a large
  location or a gap at ``min_positive`` costs no accuracy.

.. figure:: /auto_examples/images/sphx_glr_plot_spline_quantile_001.png
   :target: ../auto_examples/plot_spline_quantile.html
   :align: center

   Two modes whose distance changes with the input: the normal and Johnson SU heads put
   their median between the modes; the spline quantile head follows the true quantiles as
   closely as a mixture (:ref:`sphx_glr_auto_examples_plot_spline_quantile.py`).


.. _heads-rational-quadratic-spline:

Rational-quadratic spline
-------------------------

The spline quantile head joins its knots with straight lines, so its density is a step
function, which maximum likelihood cannot fit. :class:`~kleros.layers.IndependentRationalQuadraticSpline`
keeps its knots, levels and tails and joins the knots with smooth monotone pieces instead,
each the ratio of two quadratics, with a slope of its own at every knot. The density is
then continuous, the head trains with :class:`~kleros.losses.NLLLoss`, and ``log_prob`` is
a usable density. These pieces are the monotone rational-quadratic spline of [12]_, the
transform of the neural spline flows of [13]_, here applied to a uniform variable.

.. code-block:: python

    head = kleros.layers.IndependentRationalQuadraticSpline(event_shape=1)  # 19 knots
    head.estimate_target_stats_(y_train)
    proj = nn.Linear(64, head.input_size)                                    # 38 raw values
    loss_fn = kleros.losses.NLLLoss(head)                                    # or CRPSLoss

**When to use it.** As for the spline quantile head, the shape is unknown or changes with
the input, and quantiles must be closed form and must not cross; here the density matters
too: to compare models by their likelihood, to plot it, or to train by maximum
likelihood. Prefer a family when one fits, a mixture when a few smooth modes describe the
data with fewer raw values, and the spline quantile head when only the quantiles matter,
because it needs fewer raw values and a much smaller graph.

**The distribution parameters.** ``loc``, ``gaps``, ``left_scale`` and ``right_scale``
are those of the spline quantile head, with the same ``levels`` and ``loc_level``.
``derivative_ratios``, of shape ``(*event_shape, K - 2)``, set the slope of the quantile
function at every inner knot, relative to the geometric mean of the slopes of its two
pieces: 1 means no bend. At zero raw output every ratio is 1, the slopes are equal and the
head equals the spline quantile head.

**Training.** Maximum likelihood trains every distribution parameter. Where the target has
a gap between modes, it can settle from a zero start with the knots off their levels. In
the runs of design 0035, a few epochs of :class:`~kleros.losses.CRPSLoss` first, whose
score is closed form here too, placed the knots, and :class:`~kleros.losses.NLLLoss` then
reached a lower likelihood than either loss alone.

**The math.** On the piece between the levels :math:`a_i` and :math:`a_{i+1}`, of width
:math:`w_i`, gap :math:`g_i = k_{i+1} - k_i` and slope :math:`s_i = g_i / w_i`,

.. math::

    Q(a) = k_i + g_i \frac{\xi^2 + \delta_0 \xi (1 - \xi)}
                          {1 + (\delta_0 + \delta_1 - 2) \xi (1 - \xi)},
    \qquad \xi = \frac{a - a_i}{w_i},

with :math:`\delta_0 = d_i / s_i` and :math:`\delta_1 = d_{i+1} / s_i` the derivatives of
:math:`Q` at the two knots over the slope. The inner derivatives are
:math:`d_i = \rho_i \sqrt{s_{i-1} s_i}`, and the outer ones match the slopes of the tails,
so that the density :math:`1 / Q'(F(y))` is continuous everywhere. The cdf inverts a piece
as the root of a quadratic. Every integral over a piece reduces to
:math:`\operatorname{atanh}(\sqrt r) / \sqrt r` with :math:`r = 1 - 4 / (2 + \delta_0 + \delta_1)`,
or to a power series where that would cancel, which gives the mean, the standard
deviation, the entropy, the expected excess and the CRPS in closed form. Samples are
:math:`Q(u)` of a uniform :math:`u`, so ``rsample`` is available.

**Costs and limits.**

* :math:`2K` raw values per target element, 38 by default, about twice the spline
  quantile head; it needs more data and more training steps to estimate them (see
  :ref:`evaluation-results`).
* The exported graph has about four times the nodes of the spline quantile head, because
  the integrals of every piece are evaluated by three branches.
* Steep pieces, where a derivative ratio reaches thousands, make the density change fast
  within a piece: float32 then keeps few digits of ``log_prob`` there, as of any density
  so steep. ``log δ`` is clamped to :math:`[-40, 40]`, so the values stay finite.
* Beyond the outer levels the tails are exponential, as in the spline quantile head.


.. _heads-histogram:

Histogram
---------

Regression can be trained as classification. :class:`~kleros.layers.IndependentHistogram`
cuts a fixed range ``[low, high]`` into ``num_bins`` bins and predicts the
probability of each with a softmax. The prediction is a histogram, a density that is
constant within each bin. It takes any shape, including several modes and skew, and needs
no family. It trains with a cross-entropy, as a classifier does, so its gradients are
bounded whatever the target. This is the histogram loss of [4]_, which [5]_ found to scale
better than the squared error when the targets are noisy or move during training, for
example when they are computed from the model's own predictions.

.. code-block:: python

    head = kleros.layers.IndependentHistogram(bounds="auto")  # 64 bins
    head.estimate_target_stats_(y_train)                      # range of y_train + 5 %
    proj = nn.Linear(64, head.input_size)                     # 64 raw values
    loss_fn = kleros.losses.NLLLoss(head)

**When to use it.** Use it when the targets are noisy or move during training and the
range is known, or the shape is unknown and the range is known; with quantile edges and
tails, also when the range is not known. On targets computed from the model's own
predictions, the error of its mean was 20 to 30 % below that of
:class:`~kleros.layers.IndependentNormal` (design 0017, follow-up), and neither head
diverged. On clean supervised data it does not beat a family that fits, a mixture or the
spline quantile head (design 0017): its CRPS was within 1 % of theirs on
heteroscedastic, heavy-tailed, bimodal and skewed targets, and its NLL was higher than
the mixture's. Prefer :class:`~kleros.layers.IndependentSplineQuantile` or the tails
below when the range is not known.

**The bounds.** They are required, because the bins cover only ``[low, high]``. Pass
``bounds=(low, high)`` in original units, as scalars or tensors of shape ``event_shape``,
or ``bounds="auto"`` and call :meth:`~kleros.layers.IndependentHistogram.estimate_target_stats_`
on the training targets, which sets the range of the observed targets widened by 5 % on
each side. Until then the head raises. With heavy-tailed targets the extremes make that
range wide and most bins nearly empty: the head then learned 30 to 50 % less accurately
than a normal head in the same time, and bounds at the 0.5 % and 99.5 % quantiles of the
targets made it the most accurate. ``estimate_target_stats_(y_train, robust=True)`` sets
them so; the rarest 1 % of the training targets then lies outside and is clamped. The bounds are buffers, saved with the ``state_dict`` and exported. A target
outside the range gets ``log_prob = -inf``; training clamps it to the nearest bound, and
the loss warns once with their number.

**Edges and tails.** Equal bins over the range of heavy-tailed targets spend most bins
on values that are almost never seen, and a bounded support gives a test target beyond
it no density. Two arguments answer both, after the output distribution of TabPFN [9]_:

.. code-block:: python

    head = kleros.layers.IndependentHistogram(
        bounds="auto", spacing="quantile", tails="gpd"
    )
    head.estimate_target_stats_(y_train)  # edges, then the shape of each tail

* ``spacing="quantile"`` puts the inner edges at the :math:`j / K` quantiles of the
  training targets: every bin holds the same share of them, so the bins are narrow where
  the targets are dense. It needs ``bounds="auto"``. Targets that repeat values (counts,
  a censoring point) would give bins of zero width; the estimate then raises.
* ``tails="gpd"`` turns the first and the last bin into tails beyond the inner edges.
  Each is a generalised Pareto distribution of the distance beyond its edge, which
  ``estimate_target_stats_`` fits to the training targets there by the estimator of
  Zhang and Stephens [10]_: its shape :math:`\xi` lies in ``[0, 0.75]``, 0 being the
  exponential. The support is the whole real line: ``log_prob`` is finite everywhere and
  training clamps nothing.

Only the mass of each tail depends on the input; its shape is fixed after the fit. The
loss therefore stays a cross-entropy of the logits, with bounded gradients. On targets
with a Student's t (2 degrees of freedom) or a Pareto tail, quantile edges with tails
had a CRPS at the level of the spline quantile head, where equal bins were far behind
(design 0032). On light-tailed or bimodal targets, equal bins had a test NLL lower
by 0.01 to 0.02 nats, since quantile bins are wide where the targets are sparse, for
example between two modes; tails then still give a finite density beyond the range.

**The training target.** :class:`~kleros.losses.NLLLoss` minimises
:meth:`~kleros.layers.IndependentHistogram.train_nll`, the cross-entropy between the
predicted probabilities and a target over the bins, chosen with ``target_smoothing``:

* ``"gaussian"`` (default), HL-Gauss: each bin gets the mass that :math:`N(y, \sigma^2)`
  puts in it, with :math:`\sigma` = ``smoothing_width`` (0.75) bin widths [5]_. With
  quantile edges the width is that of the bins around :math:`y`; with tails, the mass
  beyond the inner edges goes to the tails.
* ``"two_hot"``: the mass is split between the two bins whose centres surround
  :math:`y`, so that the mean of the target is :math:`y` [5]_.
* ``"none"``: all the mass in the bin of :math:`y`. The loss is then the negative log
  likelihood, a proper score.

Smoothing shares the evidence of a target with the neighbouring bins, which regularises:
on four of six supervised tasks the Gaussian target lowered the test NLL against
``"none"``. The fit is then wider than the data by about the smoothing: on sharp data and
on targets with outliers the 90 % intervals covered 99.7 to 100 % of the test rows. Use
``"none"`` when calibrated intervals matter more than stable training. ``log_prob``,
the quantiles and the summaries are those of the predicted histogram, whatever the
target.

**The math.** With edges :math:`b_0 < \dots < b_K`, widths :math:`w_k` and
:math:`\pi = \operatorname{softmax}(\ell)`,

.. math::

    p(y) = \frac{\pi_k}{w_k} \quad \text{for } b_k \le y < b_{k+1},
    \qquad
    \text{train\_nll}(y) = -\sum_k t_k(y) \log \pi_k + \log w_{k(y)} .

With tails, below :math:`b_1` and above :math:`b_{K-1}` the density is
:math:`\pi_0 \, g(b_1 - y)` and :math:`\pi_{K-1} \, g(y - b_{K-1})`, with
:math:`g(d) = \sigma^{-1} (1 + \xi d / \sigma)^{-1 - 1/\xi}` [11]_, and the
training loss adds :math:`-\log g` instead of :math:`\log w`. The cdf is linear within
each bin and a generalised Pareto survival function in a tail, so the quantiles, the
mean, the standard deviation, the CRPS, the entropy, the tail risk and the KL divergence
between two predictions are closed form. The standard deviation is infinite for
:math:`\xi \ge 1/2`. Samples take the quantile of a uniform; there is no
``rsample``.

.. figure:: /auto_examples/images/sphx_glr_plot_histogram_001.png
   :target: ../auto_examples/plot_histogram.html
   :align: center

   On targets computed from the model's own predictions, the histogram head learns the
   solution more accurately than a normal head; with heavy-tailed noise it needs bounds
   at quantiles of the targets (:ref:`sphx_glr_auto_examples_plot_histogram.py`).

.. figure:: /auto_examples/images/sphx_glr_plot_histogram_tails_001.png
   :target: ../auto_examples/plot_histogram_tails.html
   :align: center

   On noise with infinite variance, quantile edges with GPD tails give every test target
   a density and follow the polynomial decay of the true one, where equal bins are too
   coarse or end the support. The spline quantile head scores about the same, with more
   accurate far tails (:ref:`sphx_glr_auto_examples_plot_histogram_tails.py`).

**Costs and limits.**

* ``K`` raw values per element: 64 by default, against 2 to 4 for a family.
* The density cannot be narrower than one bin. With noise far below the bin width, a
  family is more accurate; more bins help, but with a few thousand samples 128 bins
  trained with ``"none"`` overfit fastest.
* Without tails the support is ``[low, high]``: a target beyond it has no density.
  Leave a margin, or use ``tails="gpd"``.
* The shape of a tail describes all training targets, not the targets given the input:
  where each input has a bound (a positive noise), the tail on that side is too wide.
  It is fitted from about :math:`N / K` targets per side, with an error in :math:`\xi`
  of about 0.15 at 62 targets (design 0032). The far quantiles hold somewhat more than
  their share of the targets: about 1.2 % to 1.35 % lie above the 99 % quantile in the
  measurements of design 0032.
* In the head evaluation (:ref:`evaluation`), one of three teachers is learned within
  250 steps and the other two come close; about 0.05 nats remain, the error of
  estimating 32 probabilities per input.


.. _heads-zeros:

Zeros: hurdle and zero-inflated heads
-------------------------------------

Many targets are exactly 0 far more often than any continuous or count family predicts:
rainfall, claims, spend, intermittent demand. These heads add a gate,
``gate_logits``, with ``pi = sigmoid(gate_logits)``:

* **Hurdle heads**, :class:`~kleros.layers.IndependentHurdleLogNormal` and
  :class:`~kleros.layers.IndependentHurdleGamma`, give zeros the mass ``pi`` and positive
  values the density ``(1 - pi) f(y)``. Their standardisation uses the positive targets
  only.
* **Zero-inflated heads**, :class:`~kleros.layers.IndependentZeroInflatedPoisson` and
  :class:`~kleros.layers.IndependentZeroInflatedNegativeBinomial`, add structural zeros to
  a count family, whose own zeros remain: ``P(0) = pi + (1 - pi) P_c(0)``.

Quantiles are 0 up to ``P(y = 0)``. ``init_bias_(proj, gate_probs=...)`` starts the gate at the
share of zeros in the training data. The moments use the centred form
``(1 - pi) Var + pi (1 - pi) E**2``.

.. figure:: /auto_examples/images/sphx_glr_plot_zero_inflated_001.png
   :target: ../auto_examples/plot_zero_inflated.html
   :align: center

   Intermittent demand: the zero-inflated head predicts the share of zero days
   (:ref:`sphx_glr_auto_examples_plot_zero_inflated.py`).

With a linear projection, a zero-inflated head is the zero-inflated regression of
statistics packages: on the doctor visits of the NMES 1988 survey, the heads reproduce
the published log-likelihoods and coefficients of the Poisson, negative binomial and
zero-inflated negative binomial regressions
(:ref:`sphx_glr_auto_examples_plot_doctor_visits.py`).


.. _heads-tweedie:

Tweedie
-------

:class:`~kleros.layers.IndependentTweedie` models a total that is a sum of a random number
of positive amounts: claims in a year, rain in a day. With no event the total is exactly
0, so zeros and positive values come from one mechanism, not from a separate gate as in
the hurdle heads. The number of events is Poisson with mean :math:`\lambda` =
``event_rate`` and each amount is gamma, so the total has mean :math:`\mu` = ``rate``
and a variance proportional to :math:`\mu^p`, with the fixed ``power`` :math:`p` between
1 (Poisson-like) and 2 (gamma-like). It is the family of Tweedie regression in
generalised linear models and gradient boosting, with :math:`\lambda` in place of the
dispersion, so that standardisation stays scale-only: ``estimate_target_stats_`` sets
``target_scale`` to the mean of ``y``, zeros included.

When to use it: the zeros and the amounts share their causes (no claim and a small
claim come from the same risk), or one ``power`` fits the data. A hurdle head separates
the two and fits any share of zeros with any shape of the amounts.

The density has no closed form. ``log_prob`` sums 128 terms of its series over the
number of events around the largest one [8]_, and the cdf sums 128
incomplete gamma functions, after a first pass of 128 that finds where they matter, so
it costs hundreds of times a gamma head's. The Notes of the class give the accuracy:
about 1e-12 in float64 and 1e-4 in float32, from 0.05 expected events to a million for
the density and to ten thousand for the cdf.

The head has **no quantiles**: inverting the series would repeat it at every step of a
root finder. ``quantile``, ``base_noise`` and ``transform_noise`` raise
``NotImplementedError``; ``sample`` draws the number of events and the gamma total
directly. So it serves ``mean``, ``stddev`` and its distribution parameters, and
intervals come from samples:

.. code-block:: python

    head = kleros.layers.IndependentTweedie(event_shape=1, power=1.5)
    params = head(proj(features))
    head.cdf(params, torch.zeros_like(y))  # P(y = 0) = exp(-event_rate)
    draws = head.sample(params, (1000,))
    draws.quantile(0.9, dim=0)  # an interval from samples

No entropy, CRPS or tail risk is written (``SPEC.md`` §9.17).


.. _heads-multivariate:

Multivariate normal
-------------------

The ``Independent`` heads treat the elements of a target vector as independent given the
input. That is enough for the marginal of each element, but not for quantities that combine
elements, such as a sum, a difference or a joint event, whose uncertainty depends on the
correlation. :class:`~kleros.layers.MultivariateNormalTriL` learns the mean vector and the
Cholesky factor ``scale_tril`` of the covariance, ``Sigma = L L^T``.

It is a **joint** head (``joint_ndims = 1``): ``log_prob`` is the joint density, of shape
``batch_shape``, while ``cdf``, ``mean``, ``stddev`` and quantiles are marginal, per element.
Samples are joint, so the distribution of any function of the vector follows from
:meth:`~kleros.layers.DistributionHead.sample`. With a per-element ``mask`` the loss uses
the exact marginal density of the observed elements; ``weight`` must be the same for all
elements of a vector.

The raw layout holds ``loc`` and then the lower triangle of ``scale_tril`` row by row, so
``input_size = E + E (E + 1) / 2``. The diagonal goes through ``softplus`` plus
``min_positive``. The raw size grows as ``E**2`` and the log density solves a triangular
system, ``O(E**2)`` per sample after the factor; it suits vectors up to a few dozen elements.

For longer vectors, :class:`~kleros.layers.MultivariateNormalLowRank` models the covariance
as ``W W^T + diag(scale_diag**2)`` with a factor ``W`` of shape ``(E, R)``. A few shared
factors, such as a level shift of a whole daily profile, often explain most of the
correlation. Its raw size is ``E (R + 2)`` and ``log_prob`` costs ``O(E R**2)`` through the
Woodbury identity. It draws two noise parts, ``"factor"`` of shape ``(R,)`` and ``"diag"``
of shape ``(E,)``; an exported graph with ``noise_input=True`` takes both.

.. code-block:: python

    head = kleros.layers.MultivariateNormalTriL(event_shape=2)
    head.estimate_target_stats_(y_train)
    proj = torch.nn.Linear(64, head.input_size)

.. figure:: /auto_examples/images/sphx_glr_plot_multivariate_001.png
   :target: ../auto_examples/plot_multivariate.html
   :align: center

   Two correlated readings: only the multivariate head gets the interval of their
   difference right (:ref:`sphx_glr_auto_examples_plot_multivariate.py`).

.. figure:: /auto_examples/images/sphx_glr_plot_multivariate_002.png
   :target: ../auto_examples/plot_multivariate.html
   :align: center

   A rank-2 head recovers the correlation between the hours of a daily profile.

.. _heads-multivariate-student-t:

Multivariate Student's t
------------------------

:class:`~kleros.layers.MultivariateStudentTTriL` and
:class:`~kleros.layers.MultivariateStudentTLowRank` are the heavy-tailed counterparts of
the two normal heads, with the same distribution parameters, raw layout and
standardisation, and a fixed number of degrees of freedom ``df``. One outlying vector
costs a logarithm of its Mahalanobis distance instead of its square, so it no longer
inflates the whole covariance; the tails are shared by the elements of a vector, which
suits outliers that hit a whole reading at once, such as a sensor fault or a market
shock.

.. code-block:: python

    head = kleros.layers.MultivariateStudentTLowRank(event_shape=24, df=4.0, rank=3)
    head.estimate_target_stats_(y_train)

Each element alone is a Student's t with the same ``df``, so ``cdf``, quantiles and the
summaries are closed form, as for :class:`~kleros.layers.IndependentStudentT`: the mean
exists for ``df > 1`` and the standard deviation for ``df > 2``. A sub-vector is again
a multivariate Student's t, so a ``mask`` gives the exact density of the observed
elements. Samples draw one gamma variable per vector, an extra noise part ``"w"``,
and are reparameterised. ``torch.distributions`` has no multivariate Student's t, so
``to_torch`` raises. The scale matrix is not the covariance: the covariance is
``df / (df - 2)`` times it.

.. _heads-copula:

Copulas
-------

The multivariate normal and Student's t heads fix the family of every element. Sales
of related products, demand at neighbouring sites or rainfall at nearby stations are
skewed and positive, yet correlated. :class:`~kleros.layers.GaussianCopulaLowRank`
takes any of nine continuous marginal heads (normal, log-normal, logistic, Laplace,
Gumbel, Weibull, Cauchy, Student's t, gamma) and couples their elements: each element
keeps its marginal distribution, and the dependence comes from a normal with a
low-rank correlation matrix applied to the normal scores ``z_i = Phi^-1(F_i(y_i))``
(Salinas et al., 2019).

.. code-block:: python

    marginal = kleros.layers.IndependentGamma(event_shape=24)
    head = kleros.layers.GaussianCopulaLowRank(marginal=marginal, rank=3)
    head.estimate_target_stats_(y_train)   # the copula head standardises the marginal

``cdf``, quantiles and the summaries are the marginal's, unchanged; ``log_prob`` and
samples are joint. With normal marginals the head is a multivariate normal.

The scores need the tails of the marginal. From the cdf alone, as other libraries
compute them, every observation beyond about 5 standard deviations gets the score of
5 in float32, and ``1 - F`` loses the upper tail: an outlier is then treated as an
ordinary large value of its neighbours. Each marginal family computes ``log F`` and
``log(1 - F)`` with relative accuracy in its own tail, so the scores stay within 1e-4
out to 30 standard deviations. Samples invert the scores with closed forms, and by
Newton steps on the log tail for the gamma marginal (eight) and the Student's t marginal
(four on its Chebyshev form, eight without it), whose exported sampling graphs are
therefore larger; ``rsample`` is not available.

A Gaussian copula makes joint extremes rare: for any correlation below 1, the chance
that two elements are both beyond their :math:`q` quantile, relative to the chance that
one is, goes to 0 as :math:`q` goes to 1 (it has no tail dependence). When extremes come together, as when one shock moves every element,
:class:`~kleros.layers.StudentTCopulaLowRank` replaces the normal by a Student's t with
fixed ``df`` and the same low-rank correlation (Demarta and McNeil, 2005): the scores are
``t_i = T_df^-1(F_i(y_i))``, and a shared scale draw links the tails of all elements.
A smaller ``df`` gives stronger tail dependence; as ``df`` grows the head approaches the
Gaussian copula, their log densities differing by about ``1 / df``.

.. code-block:: python

    marginal = kleros.layers.IndependentGamma(event_shape=24)
    head = kleros.layers.StudentTCopulaLowRank(marginal=marginal, df=5.0, rank=3)

It takes the same nine marginals. Its scores need the log tail of the Student's t with
relative accuracy for every ``df``. It comes from the Chebyshev form of the Student's t
cdf fitted once for ``df`` (float32 up to ``df`` of about 1900, float64 up to about 270), which
keeps that accuracy below the smallest float. Beyond, the incomplete beta series cancels
once ``df`` is large, so from ``df = 10`` on the tail inside ``|t| < sqrt(df)`` comes
from Hill's transform to a normal score (Hill, 1970), accurate to about ``1e-8`` in
float64. Each score costs four Newton steps in training on the Chebyshev form (eight
without it), and each sample as many again per element.

When the target vector has several distinct solutions for the same input,
:class:`~kleros.layers.MixtureMultivariateNormalDiag` is a mixture density network over the
whole vector: ``K`` weights shared by the elements, and a diagonal normal per component.
Each sample draws one component for the whole vector, so its elements come from the same
solution. A per-element mixture such as :class:`~kleros.layers.IndependentMixtureNormal`
has the right marginals but pairs the elements of different solutions. Its marginal
quantiles use bisection, with the costs of the per-element mixtures.

.. figure:: /auto_examples/images/sphx_glr_plot_mixture_density_network_001.png
   :target: ../auto_examples/plot_mixture_density_network.html
   :align: center

   Inverse kinematics of a two-link arm: only the joint mixture samples both solutions
   with paired angles (:ref:`sphx_glr_auto_examples_plot_mixture_density_network.py`).


.. _heads-dirichlet:

Dirichlet
---------

Compositions are vectors of positive shares that sum to 1: land use, a budget split, vote
shares, the mix of an energy supply. The shares compete, so they are negatively
correlated, and independent heads per share miss that: their samples do not sum to 1, and
intervals of a difference or a sum of shares are too narrow.
:class:`~kleros.layers.Dirichlet` maps the network output to one concentration per share;
their sum sets how tightly the compositions cluster around the mean
``concentration / sum(concentration)``.

It is a joint head: ``log_prob`` is the density on the simplex, of shape ``batch_shape``.
Targets must have positive shares that sum to 1 within ``1e-6 * E``; normalise them before
training. Each share alone follows a beta distribution, which gives the marginal ``cdf``,
moments and quantiles. With a per-element ``mask`` the loss uses the aggregation property:
the observed shares and their remainder follow a Dirichlet distribution, so a vector with
a missing share still counts exactly. No standardisation applies.

The log density uses a centred form, so concentrations of ``1e5`` and more keep float32
accuracy. ``transform_noise`` breaks the stick with ``E - 1`` beta quantiles, each seven
Halley steps: an exported graph grows with ``E``. ``sample`` and ``rsample``
draw gamma variables in log space, so small concentrations do not underflow before the
float format itself does.

.. code-block:: python

    head = kleros.layers.Dirichlet(event_shape=3)
    proj = torch.nn.Linear(32, head.input_size)

.. figure:: /auto_examples/images/sphx_glr_plot_compositions_001.png
   :target: ../auto_examples/plot_compositions.html
   :align: center

   Land-use shares: independent beta heads put samples outside the simplex
   (:ref:`sphx_glr_auto_examples_plot_compositions.py`).


.. _heads-vonmises:

Von Mises
---------

Angles such as wind or wave directions, times of day or compass bearings wrap around:
the end of the range meets its start. A normal head on the raw angle puts directions on
either side of the cut far apart, so near the cut it predicts a mean in the opposite
direction and an interval over almost the whole circle.
:class:`~kleros.layers.IndependentVonMises` is the circular analogue of the normal, with
a mean direction ``loc`` and a concentration, about ``1 / circular_stddev**2`` for large
concentrations.

Angles are in radians. ``log_prob`` is periodic, so targets may be given in any range,
such as ``[-pi, pi)`` or ``[0, 2 pi)``. The summaries are circular: ``mean`` is the mean
direction in ``[-pi, pi)`` and ``circular_stddev`` replaces ``stddev``, which does not
exist for angles. The cdf, quantiles and samples cut the circle opposite the mean
direction, as ``scipy.stats.vonmises`` does, so a central interval never wraps; its ends
can lie beyond ``pi`` or below ``-pi``. ``crps`` is the circular score, with the arc
distance in place of the absolute difference, so :class:`~kleros.losses.CRPSLoss` trains
the head across the cut as well (:ref:`training-crps`).

The cdf follows Hill's algorithm, ONNX-safe and accurate to ``3e-6``: a 52-term series for
concentrations below 50 and a normal approximation above. Above 50 the quantile inverts
that approximation in closed form; below, six Newton steps on the series reach its
rounding, about ``1e-15`` in float64 and ``2e-7`` in float32. An exported graph serving
the mean and two quantiles has about 750 nodes.

.. code-block:: python

    head = kleros.layers.IndependentVonMises(event_shape=1)
    proj = torch.nn.Linear(32, head.input_size)

.. figure:: /auto_examples/images/sphx_glr_plot_angles_001.png
   :target: ../auto_examples/plot_angles.html
   :align: center

   Hourly wind directions one hour ahead: the normal head on the raw angle loses most
   where the direction now lies near the cut; the PIT shows the shape the von Mises
   head still misses (:ref:`sphx_glr_auto_examples_plot_angles.py`).

.. _heads-directions:

Directions on the sphere
------------------------

Surface normals, 3-D wind, the orientation of a camera or a normalised embedding are unit
vectors: points on the sphere. A normal head on their coordinates ignores the constraint,
and its predictions leave the sphere. :class:`~kleros.layers.VonMisesFisher` and
:class:`~kleros.layers.PowerSpherical` are joint heads over the last dim of
``event_shape``, with a mean direction ``loc`` (a unit vector) and one ``concentration``
per direction; for large concentrations the typical angle from ``loc`` is about
``sqrt((E - 1) / kappa)`` for von Mises-Fisher and ``sqrt(2 (E - 1) / kappa)`` for power
spherical. Leading dims of ``event_shape`` hold independent directions: ``(J, 3)`` for
``J`` joints of a skeleton.

.. code-block:: python

    head = kleros.layers.VonMisesFisher(event_shape=3)
    proj = torch.nn.Linear(32, head.input_size)  # 3 coordinates and 1 concentration

**Which one.** Both look alike near the mean direction; they differ opposite it. The von
Mises-Fisher density, :math:`\propto \exp(\kappa \mu^\top y)`, stays positive there,
so an observed direction that is flipped or far off costs a finite loss: use it as the
likelihood of observed directions, such as the normalised embeddings of a catalog,
where its concentration sizes the candidate set of each query
(:ref:`sphx_glr_auto_examples_plot_embedding_retrieval.py`). The power spherical
density (De Cao and Aziz, 2020), :math:`\propto (1 + \mu^\top y)^\kappa`, falls to 0
opposite the mean, so a few such targets dominate its loss. It needs no Bessel
functions and has ``rsample``: use it for latent directions, such as the encoder of a
hyperspherical variational autoencoder, with
:meth:`~kleros.layers.PowerSpherical.kl_divergence_uniform` against the uniform prior
(:ref:`sphx_glr_auto_examples_plot_hyperspherical_vae.py`).

**What the heads compute.** ``mean`` is :math:`\mathrm{E}[y]`, a vector inside the ball
whose length, the mean resultant length, grows from 0 to 1 with the concentration; its
direction is ``loc``. ``stddev`` is the standard deviation of each coordinate. There is
no cdf and there are no quantiles: points on the sphere have no order, as categories
have none. Serve ``loc`` and ``concentration`` with ``include_params=True``. A direction
is observed whole: a mask may drop whole vectors but not some of their coordinates.

**Numerics.** The von Mises-Fisher normaliser needs :math:`\log I_\nu(\kappa)` for
:math:`\nu = E/2 - 1`, which torch lacks beyond orders 0 and 1: kleros computes it from
a power series and Debye's uniform expansion, to a relative 1e-7 in float32 for every
``E`` and concentrations up to 1e6. Both densities are written around the mean direction
(:math:`\lVert y - \mu \rVert^2` rather than :math:`1 - \mu^\top y`), so large
concentrations keep their accuracy in float32, where the usual power spherical form
is off by 0.05 nats at :math:`\kappa = 10^5` and returns ``-inf`` near the opposite point.

**Sampling and serving.** ``transform_noise`` is an exact map of noise for both heads.
The power spherical head inverts the beta distribution of :math:`(1 + \mu^\top y)/2` by
seven steps of safeguarded Halley, so its exported sampling graph holds about 3600 ONNX
nodes. The von Mises-Fisher head runs Wood's rejection sampler on 16 candidates at
once and keeps the first accepted one: about 880 nodes, and all 16 fail with probability
below 1.2e-8. Neither needs a loop; ``rsample`` exists for the power spherical head only.

.. figure:: /auto_examples/images/sphx_glr_plot_directions_001.png
   :target: ../auto_examples/plot_directions.html
   :align: center

   Directions with 3 % flipped targets: the power spherical mean direction moves far from
   the data, the von Mises-Fisher one stays within a degree
   (:ref:`sphx_glr_auto_examples_plot_directions.py`).

.. _heads-skew-student-t:

Skew-Student's t
----------------

A Student's t head has heavy tails, but the same tail on both sides. When large errors
come mostly from one side, for example a quantity that overshoots far more often than
it undershoots, the symmetric fit widens both tails and puts its centre between the
two. :class:`~kleros.layers.IndependentSkewStudentT` adds a learned ``asymmetry``
:math:`\gamma > 0` to :class:`~kleros.layers.IndependentStudentT` (Fernandez and Steel,
1998): the right half of the density is stretched by :math:`\gamma` and the left half
by :math:`1 / \gamma`,

.. math::

    p(y) = \frac{2 \gamma}{(1 + \gamma^2) \sigma}
    \begin{cases}
        t_\nu(z / \gamma) & z \ge 0 \\
        t_\nu(\gamma z) & z < 0
    \end{cases}, \qquad z = \frac{y - \mu}{\sigma}.

Values above 1 give a heavier right tail, values below 1 a heavier left tail, and
:math:`\gamma = 1` is the Student's t. ``loc`` is the mode, not the median or the mean;
:math:`P(y < \mu) = 1 / (1 + \gamma^2)`. Use it when the residuals of a Student's t fit
are clearly skewed; :class:`~kleros.layers.IndependentJohnsonSU` learns the tail weight
too, :class:`~kleros.layers.IndependentAsymmetricLaplace` has exponential tails and
closed-form quantiles.

.. code-block:: python

    head = kleros.layers.IndependentSkewStudentT(event_shape=1, df=4.0)
    head.estimate_target_stats_(y_train)

``df`` is fixed: ``mean`` exists for ``df > 1`` and ``stddev`` for ``df > 2``. To choose
it, fit the head for a grid of ``df`` and keep the largest log-likelihood
(:ref:`sphx_glr_auto_examples_plot_stack_loss.py`). The likelihood can also have a mode
on its boundary, :math:`\gamma \to 0` or :math:`\infty`, where ``loc`` lies above or
below every target and ``scale`` goes to 0; start from several asymmetries and drop
such fits. The
quantiles cost more than those of the Student's t: the level of the active half
depends on :math:`\gamma`, so it cannot be computed once at export. Four safeguarded
Newton steps invert the tail of the half-t on its Chebyshev form (eight where ``df`` has
none: float64 above about 270), about 1000 ONNX nodes and 3 ms for three levels on a
CPU, against 19 nodes for the Student's t. The tail keeps its relative accuracy for
every ``df``, so the quantiles do too.

.. _heads-wishart:

Wishart and inverse-Wishart
---------------------------

Some targets are whole covariance matrices: the covariance of a window of
observations, or a scatter matrix. Predicting each entry with its own head breaks
symmetry and positive definiteness. :class:`~kleros.layers.Wishart` and
:class:`~kleros.layers.InverseWishart` are joint heads (``joint_ndims = 2``) over
symmetric positive-definite matrices of shape ``(..., p, p)``, ``p >= 2``, with fixed
degrees of freedom ``df > p - 1``. Both predict the Cholesky factor ``scale_tril`` of
the scale matrix :math:`V = L L^\top`. Under the Wishart head the mean is
:math:`\nu V`; under the inverse-Wishart head it is
:math:`V / (\nu - p - 1)`, which exists for :math:`\nu > p + 1`, and the variances have
heavier upper tails. A larger ``df`` concentrates the matrices around their mean.

There is no standardisation: the head works in the units of the target, and
``min_positive`` is an absolute floor on the diagonal of ``scale_tril``. Start it at
the scale of the data, or training begins orders of magnitude away:

.. code-block:: python

    head = kleros.layers.Wishart(event_shape=(3, 3), df=10.0)
    proj = torch.nn.Linear(64, head.input_size)
    start = torch.linalg.cholesky(y_train.mean(0) / head.df)  # mean = df * V
    head.init_bias_(proj, zero_weight=True, scale_tril=start)

``log_prob`` factorises the target with ``cholesky_ex`` and uses triangular solves
only, so it never inverts a matrix or squares its condition number; a target that is
not symmetric (within ``1e-5`` relative) or not positive definite gets ``-inf``. A
mask must cover a matrix whole. Matrices have no order, so ``cdf`` and quantiles
raise ``NotImplementedError``. Samples use the Bartlett factor of the noise, which
depends only on ``df`` and ``p``, and are reparameterised; the KL divergence between
two scale matrices with the same ``df`` is closed form. The served mean and standard
deviation are matrix products, about 20 ONNX nodes.

.. _heads-right-censored:

Right-censored survival times
-----------------------------

A time until something happens is often known only partly: when observation stops
first, the target is only known to exceed the time ``y`` reached so far. Dropping
those targets, or treating them as observed times, biases every prediction towards
short times. :class:`~kleros.layers.IndependentRightCensoredWeibull` and
:class:`~kleros.layers.IndependentRightCensoredLogNormal` use the right-censored
likelihood (Kalbfleisch and Prentice, 2002): an observed time contributes its log
density, a censored one the log probability of exceeding ``y``,

.. math::

    \log p(y, e) = e \log f(y) + (1 - e) \log S(y), \qquad S(y) = P(T > y),

with :math:`e` the known ``uncensored`` indicator. The Weibull hazard is monotone (it
rises for ``concentration > 1`` and falls below); the log-normal hazard rises and then
falls.

.. code-block:: python

    head = kleros.layers.IndependentRightCensoredWeibull(event_shape=1)
    params = head(proj(x), uncensored=uncensored)  # 1 = observed, 0 = censored
    loss = kleros.losses.NLLLoss(head)(params, y)

The indicator matters only for the loss: ``mean``, ``stddev``, ``cdf``, quantiles and
samples are those of the uncensored time :math:`T`, so inference and export need no
indicator, and the constructor default ``uncensored=1.0`` stands in for it. The same
default means that a training call that forgets ``uncensored=`` treats every censored
target as observed, without an error; the loss warns once when no target of a batch
is censored. Only right-censoring is supported: a time known to lie in an interval, or
below a bound, needs a likelihood these heads do not have.

.. figure:: /auto_examples/images/sphx_glr_plot_survival_times_001.png
   :target: ../auto_examples/plot_survival_times.html
   :align: center

   Times until an event, 72 % of them censored: the censored likelihood follows the
   Kaplan-Meier curve of held-out targets; treating censoring times as events, or
   dropping them, predicts events far too early
   (:ref:`sphx_glr_auto_examples_plot_survival_times.py`).

.. _heads-discrete-laplace:

Discrete Laplace
----------------

Signed integers, such as the change of a count between two periods or the difference
of two scores, take negative values, so a count head does not fit them.
:class:`~kleros.layers.IndependentDiscreteLaplace` models them as the difference
:math:`G_+ - G_-` of two independent geometric counts with means ``rate_pos`` and
``rate_neg`` (Kozubowski and Inusah, 2006). The two rates set the spread on each side
of 0 separately, so the distribution can be skewed. Its mass function, cdf, integer
quantiles, moments and sampling are closed form and ONNX-safe, about 60 nodes for
three quantile levels.

.. code-block:: python

    head = kleros.layers.IndependentDiscreteLaplace(event_shape=1)
    head.log_prob(head(raw), torch.tensor([[-3.0], [0.0], [2.0]]))

The distribution has no location: its mode is always 0, and the mean
``rate_pos - rate_neg`` moves only by widening the distribution, whose standard
deviation is at least ``|rate_pos - rate_neg|``. It suits targets centred near 0; a
target concentrated away from 0, such as ``30 ± 3``, needs a known offset subtracted
first, or another head.

.. _heads-zoib:

Zero-one-inflated beta
----------------------

Proportions often hit their bounds exactly: no time spent, or the whole budget used.
:class:`~kleros.layers.IndependentBeta` gives such targets ``log_prob = -inf``, and
clipping them to ``1e-6`` makes the loss depend on the arbitrary clip.
:class:`~kleros.layers.IndependentZeroOneInflatedBeta` (Ospina and Ferrari, 2010) adds
point masses at 0 and 1: a three-way gate ``gate_logits`` gives the probabilities
:math:`(p_0, p_{\mathrm{mid}}, p_1)` of :math:`y = 0`, :math:`0 < y < 1` and
:math:`y = 1`, and a mean-precision beta (``proportion``, ``concentration``) describes
the interior.

.. code-block:: python

    head = kleros.layers.IndependentZeroOneInflatedBeta(event_shape=1)
    shares = [float((y_train == 0).mean()), 0.0, float((y_train == 1).mean())]
    shares[1] = 1 - shares[0] - shares[2]
    head.init_bias_(proj, gate_probs=shares)

``log_prob`` mixes masses at the bounds with a density inside, as the zero-inflated
heads do. The quantiles are 0 up to :math:`p_0`, 1 from :math:`p_0 + p_{\mathrm{mid}}`
on, and the beta quantile in between, by safeguarded Halley steps with the costs of
:class:`~kleros.layers.IndependentBeta` (about 3500 ONNX nodes).

References
----------

.. [1] Bishop, C. M. (1994). Mixture density networks. Technical report NCRG/94/004,
   Aston University.
.. [2] Gasthaus, J., Benidis, K., Wang, Y., Rangapuram, S. S., Salinas, D., Flunkert, V.
   and Januschowski, T. (2019). Probabilistic forecasting with spline quantile function
   RNNs. AISTATS 2019, PMLR 89, 1901-1910.
.. [3] Park, Y., Maddix, D., Aubet, F.-X., Kan, K., Gasthaus, J. and Wang, Y. (2022).
   Learning quantile functions without quantile crossing for distribution-free time
   series forecasting. AISTATS 2022. :arxiv:`2111.06581`
.. [4] Imani, E. and White, M. (2018). Improving regression performance with
   distributional losses. ICML 2018. :arxiv:`1806.04613`
.. [5] Farebrother, J. et al. (2024). Stop regressing: training value functions via
   classification for scalable deep RL. ICML 2024. :arxiv:`2403.03950`
.. [6] Nolan, J. P. (2020). Univariate stable distributions: models for heavy tailed
   data. Springer. :doi:`10.1007/978-3-030-52915-4`
.. [7] McCulloch, J. H. (1986). Simple consistent estimators of stable distribution
   parameters. Communications in Statistics. Simulation and Computation, 15(4),
   1109-1136. :doi:`10.1080/03610918608812563`
.. [8] Dunn, P. K. and Smyth, G. K. (2005). Series evaluation of Tweedie exponential
   dispersion model densities. Statistics and Computing, 15(4), 267-280.
   :doi:`10.1007/s11222-005-4070-y`
.. [9] Hollmann, N. et al. (2025). Accurate predictions on small data with a tabular
   foundation model. Nature, 637, 319-326. :doi:`10.1038/s41586-024-08328-6`
.. [10] Zhang, J. and Stephens, M. A. (2009). A new and efficient estimation method for
   the generalized Pareto distribution. Technometrics, 51(3), 316-325.
   :doi:`10.1198/tech.2009.08017`
.. [11] Pickands, J. (1975). Statistical inference using extreme order statistics. The
   Annals of Statistics, 3(1), 119-131. :doi:`10.1214/aos/1176343003`
.. [12] Gregory, J. A. and Delbourgo, R. (1982). Piecewise rational quadratic
   interpolation to monotonic data. IMA Journal of Numerical Analysis, 2(2), 123-130.
   :doi:`10.1093/imanum/2.2.123`
.. [13] Durkan, C., Bekasov, A., Murray, I. and Papamakarios, G. (2019). Neural spline
   flows. NeurIPS 2019. :arxiv:`1906.04032`
