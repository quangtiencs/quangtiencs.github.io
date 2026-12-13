.. _quantiles:

Quantiles
=========

:meth:`~kleros.layers.DistributionHead.quantiles` returns one quantile per level, in a new
last dim: ``[B..., *event_shape, S]``. Levels are Python floats in ``(0, 1)``; they become
constants in exported graphs. A continuous head uses one of three strategies:

Closed form
   ``loc + scale * z``, or a monotone transform of it, with ``z`` computed once in Python.
   The graph contains a multiply and an add per level.

Safeguarded Newton and Halley
   For the gamma and beta families, whose cdf is an incomplete gamma or beta function
   (the skew Student's t takes Newton steps in ``asinh(t)`` on its half-t tail):
   solve :math:`F(y) = q` by Newton's method in ``log y`` (gamma) or by Halley's method
   in ``logit y`` (beta), inside an exact bracket. Each step shrinks the bracket by the
   sign of :math:`F(y) - q` and takes the Newton or Halley step when it stays inside,
   the midpoint otherwise, so it never leaves the bracket and converges quadratically
   (Newton) or cubically (Halley) near the root. Halley's step also needs the second
   derivative of the cdf, which for the beta distribution follows from its density in
   closed form, so a step costs one cdf evaluation either way. The steps start from
   Wilson-Hilferty (gamma) or the start of Numerical Recipes' ``invbetai`` (beta), and
   their number is fixed, 6 and 7, enough to reach the accuracy of the cdf. Each step
   adds one cdf evaluation to an exported graph.

Bisection
   For mixtures and the von Mises head, whose cdf may be multimodal in density: bisect
   the ONNX-safe cdf between an exact bracket for ``bisection_steps`` iterations
   (default 30). Each step halves the bracket and adds one cdf evaluation to an exported
   graph, so the graph grows linearly with ``bisection_steps``.

Count heads bisect on the integers for :math:`\min\{k : F(k) \ge q\}`, except
the discrete Laplace head, whose quantile is closed form, and the beta-binomial head,
which counts a table of its cdf. The copulas return the quantiles of their marginal
head. Labels, directions and SPD matrices have no order, so their ``quantiles`` raises
``NotImplementedError``. The table lists the strategy of every head.

Both root finders unroll their steps, so exported graphs have a fixed size. Gradients
do not pass through the loop, whose comparisons have no derivative. They follow the
implicit function theorem instead: :math:`F(Q(\theta); \theta) = q` gives

.. math::

    \frac{\partial Q}{\partial \theta}
    = -\frac{\partial F / \partial \theta}{f(Q)},

with :math:`f` the density, evaluated once at the result. So a loss on these quantiles,
such as a pinball loss or an interval width, trains as one on closed-form quantiles
does. The extra cdf evaluation runs only while gradients are recorded; exported graphs
do not contain it.

==========================================================================  =================  ========================================================================================
Head                                                                        Strategy           Notes
==========================================================================  =================  ========================================================================================
:class:`~kleros.layers.IndependentNormal`                                   closed form        ``z`` from :class:`statistics.NormalDist`
:class:`~kleros.layers.IndependentLaplace`                                  closed form        ``z = -sign(q - 1/2) log(1 - 2 |q - 1/2|)``
:class:`~kleros.layers.IndependentLogNormal`                                closed form        ``exp(loc + scale * z)``
:class:`~kleros.layers.IndependentStudentT`                                 closed form        ``z`` from a float64 bisection in Python; no extra
:class:`~kleros.layers.IndependentMixtureNormal`                            bisection          bracket: smallest and largest component quantile
:class:`~kleros.layers.IndependentLogistic`                                 closed form        ``loc + scale * log(q / (1 - q))``
:class:`~kleros.layers.IndependentGumbel`                                   closed form        ``loc - scale * log(-log(q))``
:class:`~kleros.layers.IndependentCauchy`                                   closed form        ``loc + scale * tan(pi * (q - 1/2))``
:class:`~kleros.layers.IndependentAsymmetricLaplace`                        closed form        piecewise in ``q`` around ``p0 = k**2 / (1 + k**2)``
:class:`~kleros.layers.IndependentJohnsonSU`                                closed form        ``loc + scale * sinh((z - skewness) / tailweight)``
:class:`~kleros.layers.IndependentSplineQuantile`                           closed form        linear between the knots, a logarithm in the tails; the piece is found in Python
:class:`~kleros.layers.IndependentHistogram`                                closed form        the first bin whose cumulative mass reaches ``q``, then linear within it
:class:`~kleros.layers.IndependentBernoulli`                                closed form        ``1`` if ``q > 1 - p`` else ``0``; no default levels
:class:`~kleros.layers.IndependentWeibull`                                  closed form        ``scale * (-log(1 - q))**(1 / concentration)``
:class:`~kleros.layers.IndependentGamma`                                    Newton             in ``log y``; bracket from ``P(k, x) <= x**k / Gamma(k + 1)`` and Cantelli; special tier
:class:`~kleros.layers.IndependentBeta`                                     Halley             in ``logit y`` down to the smallest subnormal; special tier
:class:`~kleros.layers.IndependentPoisson`                                  integer bisection  ``min{k : F(k) >= q}`` between Cantelli brackets
:class:`~kleros.layers.IndependentNegativeBinomial`                         integer bisection  on ``betainc(r, k + 1, p, 1 - p)``, Cantelli brackets
:class:`~kleros.layers.IndependentCategorical`                              none               labels have no order: ``NotImplementedError``
:class:`~kleros.layers.IndependentTruncatedNormal`                          closed form        ``loc + scale * ndtri(Phi(alpha) + q Z)``, ONNX-safe ``ndtri``; four Newton steps on a quadrature cdf for narrow intervals
:class:`~kleros.layers.IndependentCensoredNormal`                           closed form        ``clip(loc + scale * z, low, high)``
:class:`~kleros.layers.IndependentMixtureLaplace`                           bisection          bracket: smallest and largest component quantile
:class:`~kleros.layers.IndependentMixtureLogistic`                          bisection          bracket: smallest and largest component quantile
:class:`~kleros.layers.IndependentMixtureLogNormal`                         bisection          in ``log y``; bracket from the component quantiles
:class:`~kleros.layers.IndependentMixtureStudentT`                          bisection          on ``betainc``; special tier
:class:`~kleros.layers.IndependentHurdleLogNormal`                          closed form        0 below ``P(y = 0)``, else the log-normal ``ndtri`` form
:class:`~kleros.layers.IndependentHurdleGamma`                              Newton             0 below ``P(y = 0)``, else the gamma quantile; special tier
:class:`~kleros.layers.IndependentZeroInflatedPoisson`                      integer bisection  on ``pi + (1 - pi) F_c(k)``
:class:`~kleros.layers.IndependentZeroInflatedNegativeBinomial`             integer bisection  on ``pi + (1 - pi) F_c(k)``
:class:`~kleros.layers.MultivariateNormalTriL`                              closed form        marginal, ``loc + norm(L_i) * ndtri(q)``
:class:`~kleros.layers.MultivariateNormalLowRank`                           closed form        marginal, ``loc + sqrt(norm(W_i)**2 + d_i**2) * ndtri(q)``
:class:`~kleros.layers.MixtureMultivariateNormalDiag`                       bisection          marginal, as :class:`~kleros.layers.IndependentMixtureNormal`
:class:`~kleros.layers.EnsembleAverageDistribution`                         bisection          of the members' average; the view's tier (:ref:`ensemble-average`)
:class:`~kleros.layers.Dirichlet`                                           Halley             marginal ``Beta(a_i, a_0 - a_i)``; special tier
:class:`~kleros.layers.IndependentVonMises`                                 bisection          centred on the mean direction, in ``(m - pi, m + pi]``; erf tier
:class:`~kleros.layers.VariationalRegressionNormal`                         closed form        ``loc + sqrt(noise_scale**2 + epistemic_scale**2) * z``
:class:`~kleros.layers.VariationalRegressionStudentT`                       closed form        ``loc + sqrt(noise_scale**2 + epistemic_scale**2) * t_q``, ``t_q`` for the fixed ``df``
:class:`~kleros.layers.VariationalDiscriminativeClassificationCategorical`  none               labels have no order: ``NotImplementedError``
:class:`~kleros.layers.VariationalGenerativeClassificationCategorical`      none               labels have no order: ``NotImplementedError``
:class:`~kleros.layers.IndependentOrdinalLogistic`                          closed form        counts the cutpoints with ``c_k - eta < logit(q)``
:class:`~kleros.layers.IndependentBinomial`                                 integer bisection  on ``betainc``, Cantelli brackets
:class:`~kleros.layers.IndependentBetaBinomial`                             enumeration        counts a table of the cdf at ``0, ..., max_total_count``; NaN above it
:class:`~kleros.layers.MultivariateStudentTTriL`                            closed form        marginal, ``loc + norm(L_i) * t_q``
:class:`~kleros.layers.MultivariateStudentTLowRank`                         closed form        marginal, ``loc + sqrt(norm(W_i)**2 + d_i**2) * t_q``
:class:`~kleros.layers.GaussianCopulaLowRank`                               of the marginal    those of its ``marginal`` head, unchanged
:class:`~kleros.layers.VonMisesFisher`                                      none               directions have no order: ``NotImplementedError``
:class:`~kleros.layers.PowerSpherical`                                      none               directions have no order: ``NotImplementedError``
:class:`~kleros.layers.SparseGPRegressionNormal`                            closed form        ``loc + sqrt(noise_scale**2 + epistemic_scale**2) * z``
:class:`~kleros.layers.SparseGPClassificationCategorical`                   none               labels have no order: ``NotImplementedError``
:class:`~kleros.layers.Wishart`                                             none               SPD matrices have no total order: ``NotImplementedError``
:class:`~kleros.layers.InverseWishart`                                      none               SPD matrices have no total order: ``NotImplementedError``
:class:`~kleros.layers.IndependentSkewStudentT`                             Newton             eight steps in ``asinh(t)`` on the active half-t tail; special tier
:class:`~kleros.layers.IndependentRightCensoredWeibull`                     closed form        of the uncensored time, ``scale * (-log(1 - q))**(1 / concentration)``
:class:`~kleros.layers.IndependentRightCensoredLogNormal`                   closed form        of the uncensored time, ``exp(loc + scale * z)``
:class:`~kleros.layers.IndependentDiscreteLaplace`                          closed form        integer ``min{k : F(k) >= q}`` from the two geometric tails
:class:`~kleros.layers.IndependentZeroOneInflatedBeta`                      Halley             0 below ``p_0``, 1 above ``p_0 + p_mid``, else the beta quantile; special tier
:class:`~kleros.layers.StudentTCopulaLowRank`                               of the marginal    those of its ``marginal`` head, unchanged
:class:`~kleros.layers.IndependentStudentTLearnedDf`                        closed form        ``t_q`` from a float64 bisection in Python for each element's ``df``; frozen in exports
==========================================================================  =================  ========================================================================================

Accuracy
--------

Quantiles come in three accuracy tiers, for ``q`` in ``[1e-4, 1 - 1e-4]`` in float32 and
float64:

=========  ===========================  ================================================
Tier       ``|F(Q(q)) - q|``            Heads
=========  ===========================  ================================================
exact      rounding only                closed forms: most location-scale heads, Weibull
erf        ``<= 1e-5``                  normal mixtures, truncated normal (``ndtri``)
special    ``<= 1e-4``                  gamma and beta (root finding on ``gammainc`` and
                                        ``betainc``)
=========  ===========================  ================================================

Count heads return integers, ``min{k : F(k) >= q}``; they may be off by one when ``q``
sits on a jump of the cdf. When a scale is near ``min_positive``, only the error in
``y`` of a bisection is bounded, by the bracket width times ``2**-bisection_steps``.
Where the exact quantile is not representable in the dtype (a beta quantile within
``6e-8`` of 1 in float32, say), the result is the nearest representable value. Levels
outside ``[1e-4, 1 - 1e-4]`` are allowed but approximate: inside the mixture bisection
the float32 normal cdf comes from ``erf``, which saturates about 5.3 standard
deviations from the location. The ``cdf`` methods keep relative accuracy in the lower
tail.

Every root-finding step adds one cdf evaluation to an exported graph. ``gammainc`` and
``betainc`` sum series of 256 and 512 terms, ``betainc`` in blocks of 128 so that only 128
terms per element exist at a time: the graphs of the gamma, beta and count heads are
large, but their memory stays moderate. Their ``sample`` draws directly and is faster than
``transform_noise``.

The count heads bisect between Cantelli brackets about :math:`32\sigma` apart for levels in
:math:`[10^{-3}, 1 - 10^{-3}]`, so their quantiles are exact with
:math:`\lceil \log_2(32\sigma + 2) \rceil` steps, :math:`\sigma` the largest standard
deviation served: 8 steps at :math:`\sigma = 5`, 15 at :math:`10^3`, 24 at
:math:`3 \cdot 10^5` (a negative binomial with mean :math:`10^5` and ``concentration``
0.1). The default of 30 covers :math:`\sigma` up to about :math:`3 \cdot 10^7`. When the
counts of a model are known to be smaller, a lower ``bisection_steps`` shrinks the graph
and the latency in proportion, with the same results. ``transform_noise`` reaches levels
within ``eps`` of 1, whose bracket is about :math:`3000\sigma` wide: keep about seven
more steps for it. The Poisson, negative binomial and zero-inflated count heads do this
for you with ``max_stddev``: given the largest standard deviation served, each call
bisects in just enough steps for its own levels, and ``transform_noise`` for the widest
levels of its dtype (at ``max_stddev=10``: 7 steps for the levels 0.05 to 0.95, 16 for
float32 noise). Params whose standard deviation exceeds it warn in the losses and on
export (design 0021).
