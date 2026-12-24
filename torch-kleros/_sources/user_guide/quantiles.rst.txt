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
   Wilson-Hilferty (gamma; far in the right tail, which Wilson-Hilferty misses by units
   of :math:`x`, from the root of the asymptote
   :math:`Q(k, x) \approx x^{k-1} e^{-x} (1 + (k - 1)/x + (k - 1)(k - 2)/x^2) / \Gamma(k)`
   where that root lies beyond :math:`2(k + 1)`) or the start of Numerical Recipes'
   ``invbetai`` (beta), and their number is fixed, 6 and 7, enough to reach the accuracy of the cdf.
   Each step adds one cdf evaluation to an exported graph.

Bisection
   For mixtures, whose cdf may be multimodal in density: bisect
   the ONNX-safe cdf between an exact bracket for ``bisection_steps`` iterations
   (default 30). Each step halves the bracket and adds one cdf evaluation to an exported
   graph, so the graph grows linearly with ``bisection_steps``.

Count heads return :math:`\min\{k : F(k) \ge q\}`. The Poisson, binomial and negative
binomial heads find it from a signed root (below), the discrete Laplace head in closed
form, and the beta-binomial head by counting a table of its cdf. The copulas return the
quantiles of their marginal head. Labels, directions and SPD matrices have no order, so
their ``quantiles`` raises
``NotImplementedError``; so does the Tweedie head's, whose cdf is a series that a root
finder would repeat at every step (:ref:`heads-tweedie`). The table lists the strategy of
every head.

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
:class:`~kleros.layers.IndependentHistogram`                                closed form        the first bin whose cumulative mass reaches ``q``, then linear within it; a tail inverts its survival function
:class:`~kleros.layers.IndependentBernoulli`                                closed form        ``1`` if ``q > 1 - p`` else ``0``; no default levels
:class:`~kleros.layers.IndependentWeibull`                                  closed form        ``scale * (-log(1 - q))**(1 / concentration)``
:class:`~kleros.layers.IndependentLogLogistic`                              closed form        ``scale * (q / (1 - q))**(1 / concentration)``, the log-odds from Python
:class:`~kleros.layers.IndependentDagum`                                    closed form        ``scale * exp(t / concentration)``, ``t = log(s / (1 - s))``, ``s = q**(1 / shape)``
:class:`~kleros.layers.IndependentLevy`                                     closed form        ``scale / a**2``, ``a = -Phi^-1(q / 2)`` from :class:`statistics.NormalDist`
:class:`~kleros.layers.IndependentGamma`                                    Newton             in ``log y``; bracket from ``P(k, x) <= x**k / Gamma(k + 1)`` and Cantelli; special tier
:class:`~kleros.layers.IndependentBeta`                                     Halley             in ``logit y`` down to the smallest subnormal; special tier
:class:`~kleros.layers.IndependentKumaraswamy`                              closed form        ``(1 - (1 - q)**(1 / concentration0))**(1 / concentration1)``, ``log(1 - q)`` from Python
:class:`~kleros.layers.IndependentPoisson`                                  signed root        Newton on ``G(x) = ndtri(q)``, then two integer bisection steps
:class:`~kleros.layers.IndependentNegativeBinomial`                         signed root        from the gamma quantile, Newton on ``G(m) = G_gamma(x_q)``, then two integer bisection steps
:class:`~kleros.layers.IndependentCategorical`                              none               labels have no order: ``NotImplementedError``
:class:`~kleros.layers.IndependentTruncatedNormal`                          closed form        ``loc + scale * ndtri(Phi(alpha) + q Z)``, ONNX-safe ``ndtri``; four Newton steps on a quadrature cdf for narrow intervals
:class:`~kleros.layers.IndependentCensoredNormal`                           closed form        ``clip(loc + scale * z, low, high)``
:class:`~kleros.layers.IndependentMixtureLaplace`                           bisection          bracket: smallest and largest component quantile
:class:`~kleros.layers.IndependentMixtureLogistic`                          bisection          bracket: smallest and largest component quantile
:class:`~kleros.layers.IndependentMixtureLogNormal`                         bisection          in ``log y``; bracket from the component quantiles
:class:`~kleros.layers.IndependentMixtureStudentT`                          bisection          on ``betainc``; special tier
:class:`~kleros.layers.IndependentHurdleLogNormal`                          closed form        0 below ``P(y = 0)``, else the log-normal ``ndtri`` form
:class:`~kleros.layers.IndependentHurdleGamma`                              Newton             0 below ``P(y = 0)``, else the gamma quantile; special tier
:class:`~kleros.layers.IndependentTweedie`                                  none               a series of incomplete gamma functions to invert: ``NotImplementedError``
:class:`~kleros.layers.IndependentZeroInflatedPoisson`                      signed root        0 below ``pi``, else the Poisson quantile at ``(q - pi) / (1 - pi)``
:class:`~kleros.layers.IndependentZeroInflatedNegativeBinomial`             signed root        0 below ``pi``, else the negative binomial quantile at ``(q - pi) / (1 - pi)``
:class:`~kleros.layers.MultivariateNormalTriL`                              closed form        marginal, ``loc + norm(L_i) * ndtri(q)``
:class:`~kleros.layers.MultivariateNormalLowRank`                           closed form        marginal, ``loc + sqrt(norm(W_i)**2 + d_i**2) * ndtri(q)``
:class:`~kleros.layers.MixtureMultivariateNormalDiag`                       bisection          marginal, as :class:`~kleros.layers.IndependentMixtureNormal`
:class:`~kleros.layers.EnsembleAverageDistribution`                         bisection          of the members' average; the view's tier (:ref:`ensemble-average`)
:class:`~kleros.layers.Dirichlet`                                           Halley             marginal ``Beta(a_i, a_0 - a_i)``; special tier
:class:`~kleros.layers.IndependentVonMises`                                 Newton             centred on the mean direction, in ``(m - pi, m + pi]``; closed form above a concentration of 50; erf tier
:class:`~kleros.layers.VariationalRegressionNormal`                         closed form        ``loc + sqrt(noise_scale**2 + epistemic_scale**2) * z``
:class:`~kleros.layers.VariationalRegressionStudentT`                       closed form        ``loc + sqrt(noise_scale**2 + epistemic_scale**2) * t_q``, ``t_q`` for the fixed ``df``
:class:`~kleros.layers.VariationalDiscriminativeClassificationCategorical`  none               labels have no order: ``NotImplementedError``
:class:`~kleros.layers.VariationalGenerativeClassificationCategorical`      none               labels have no order: ``NotImplementedError``
:class:`~kleros.layers.IndependentOrdinalLogistic`                          closed form        counts the cutpoints with ``c_k - eta < logit(q)``
:class:`~kleros.layers.IndependentBinomial`                                 signed root        Newton on ``G(x) = ndtri(q)`` below the mean (mirrored), then two integer bisection steps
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
:class:`~kleros.layers.IndependentSkewStudentT`                             Newton             four steps in ``asinh(t)`` on the active half-t tail (eight without its Chebyshev form); special tier
:class:`~kleros.layers.IndependentRightCensoredWeibull`                     closed form        of the uncensored time, ``scale * (-log(1 - q))**(1 / concentration)``
:class:`~kleros.layers.IndependentRightCensoredLogNormal`                   closed form        of the uncensored time, ``exp(loc + scale * z)``
:class:`~kleros.layers.IndependentDiscreteLaplace`                          closed form        integer ``min{k : F(k) >= q}`` from the two geometric tails
:class:`~kleros.layers.IndependentZeroOneInflatedBeta`                      Halley             0 below ``p_0``, 1 above ``p_0 + p_mid``, else the beta quantile; special tier
:class:`~kleros.layers.StudentTCopulaLowRank`                               of the marginal    those of its ``marginal`` head, unchanged
:class:`~kleros.layers.IndependentStudentTLearnedDf`                        closed form        ``t_q`` from a float64 bisection in Python for each element's ``df``; frozen in exports
:class:`~kleros.layers.IndependentStable`                                   closed form        ``loc + scale * z_q``, ``z_q`` from a float64 bisection in Python for ``alpha``, ``beta``; cached, frozen in exports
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

Count heads return integers, ``min{k : F(k) >= q}``; where ``q`` lies within the accuracy
of the cdf of a jump, the neighbouring count can come out. When a scale is near ``min_positive``, only the error in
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

The Poisson and zero-inflated Poisson heads need no steps argument. Their quantile is
:math:`\lceil x \rceil - 1` or :math:`\lceil x \rceil`, where :math:`x` solves
:math:`G(x) = \Phi^{-1}(q)` for the signed root
:math:`G(x) = \operatorname{sgn}(x - \lambda) \sqrt{2 (x \log(x / \lambda) - x + \lambda)}`
of twice the divergence: :math:`F(k - 1) \le \Phi(G(k)) \le F(k)` for every integer
:math:`k` (Harremoës, 2016). Four safeguarded Newton steps in :math:`\sqrt{x}`, where
:math:`G` is nearly linear, and one in :math:`x - \lambda` find :math:`x`; two steps of
integer bisection with the cdf then pick the quantile among three integers, so the graph
holds two cdf evaluations per level at any rate, and ``transform_noise`` stays within two
counts of the quantile even at levels the cdf cannot resolve (design 0024). The binomial
head does the same with :math:`G(x) = \operatorname{sgn}(x - np) \sqrt{2 n
\operatorname{KL}(x / n \,\|\, p)}`, for which Zubkov and Serov (2013) prove the same
bound: six Newton steps, solved below the mean and mirrored above it, and two bisection
steps capped at ``total_count``, for any number of trials.

The negative binomial and zero-inflated negative binomial heads start from the quantile
:math:`x_q` of the gamma distribution with shape :math:`r` and mean :math:`\mu`, the
mixing distribution of the counts, and carry it over with the signed roots of both
families. For every integer :math:`k`, :math:`F(k - 1) \le F_\Gamma(x_k) \le F(k)`
where :math:`G_\Gamma(x_k) = G(k)` (Harremoës, 2016, Theorem 7.1); both signed roots
increase, so the root :math:`m` of :math:`G(m) = G_\Gamma(x_q)` satisfies
:math:`F(\lceil m \rceil) \ge q > F(\lceil m \rceil - 2)`. Six Newton steps
give :math:`x_q`, four give :math:`m`, and two bisection steps pick the quantile, at any
mean and concentration. The bound fails by less than ``1e-7`` in level for concentrations
below 0.02 with means above :math:`10^6`, within the accuracy of the cdf. No count head
takes a number of steps.
